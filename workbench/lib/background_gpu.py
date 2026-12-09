"""Background templates and the template test of step 5 on the GPU, batched over a window's shots.

- Template of a pool: each pool shot's scale ``s_i`` = its photons / the pool's plain mean (over
  the bins valid in at least 25 % of the pool); single values above
  ``lambda + 5 sqrt(lambda) + 3`` photons are rejected; per bin the sum of the kept values over
  the sum of their scales; bins kept in less than 25 % of the pool are masked.
- Regularization: ``w * (the bin's own value) + (1 - w) * (its mask-aware Gaussian smoothing,
  sigma 2 bins)``, ``w = C / (C + c0)`` with ``C`` the pool's photons in the bin; ``c0`` fixed or
  estimated from the data (`c0_from_data`).
- Statistic: the shell-averaged Poisson deviance (<D>q over 8-bin rings with at least 20 valid
  bins) of every shot against ``s * template``; pool shots against their leave-one-out template.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def gauss_kernel(sigma: float = 2.0, device="cuda") -> torch.Tensor:
    """Normalized 1-D Gaussian kernel of radius ``4 sigma``."""
    r = int(4 * sigma)
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def smooth(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Separable Gaussian smoothing of ``(N, H, W)``, zero outside (as scipy's ``mode='constant'``)."""
    r = (len(k) - 1) // 2
    y = F.conv2d(x[:, None], k.view(1, 1, 1, -1), padding=(0, r))
    return F.conv2d(y, k.view(1, 1, -1, 1), padding=(r, 0))[:, 0]


def smoothed(t: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Mask-aware smoothing of templates ``(N, H, W)`` (NaN = masked)."""
    ok = torch.isfinite(t)
    tz = torch.where(ok, t, torch.zeros_like(t))
    num, den = smooth(tz, k), smooth(ok.float(), k)
    return torch.where(den > 1e-6, num / den.clamp(min=1e-6), torch.zeros_like(num))


def regularize(t: torch.Tensor, n: torch.Tensor, k: torch.Tensor, c0: float) -> torch.Tensor:
    """Regularize templates ``(N, H, W)`` (NaN = masked), each the mean over ``n`` shots."""
    ok = torch.isfinite(t)
    tz = torch.where(ok, t, torch.zeros_like(t))
    ts = smoothed(t, k)
    c = (n.view(-1, 1, 1) * tz).clamp(min=0)
    w = c / (c + c0)
    return torch.where(ok, w * tz + (1 - w) * ts, torch.full_like(t, float("nan")))


def c0_from_data(
    t: torch.Tensor, n: int, k: torch.Tensor, c_min: float = 1000.0, lo=10.0, hi=1000.0
) -> float:
    """The regularization constant ``c0`` from the data.

    ``c0 = 1 / beta^2`` with ``beta^2`` the relative bias of the smoothed template in the bright
    bins (``C >= c_min``): the median of ``(t - t_s)^2 / t_s^2 - 1 / C`` (the Poisson part
    removed), clamped to ``[lo, hi]``.
    """
    ok = torch.isfinite(t)
    tz = torch.where(ok, t, torch.zeros_like(t))
    ts = smoothed(t[None], k)[0]
    c = n * tz
    sel = ok & (c >= c_min) & (ts > 0)
    if sel.sum() < 100:
        return hi
    b2 = float(torch.median(((tz[sel] - ts[sel]) / ts[sel]) ** 2 - 1 / c[sel]))
    return float(np.clip(1 / max(b2, 1e-12), lo, hi))


def ring_onehot(ring: np.ndarray, device="cuda") -> torch.Tensor:
    """One-hot ring membership ``(H W, 32)`` of a ring map (-1: outside every ring)."""
    rr = torch.from_numpy(ring).to(device).flatten()
    return F.one_hot(rr.clamp(min=0), 32).float() * (rr >= 0).float()[:, None]


def dq_batch(
    x: torch.Tensor, ok: torch.Tensor, lam: torch.Tensor, onehot: torch.Tensor
) -> torch.Tensor:
    """<D>q of counts ``x`` against model intensities ``lam`` over the rings of ``onehot``."""
    lam = lam.clamp(min=1e-3)
    k = x.clamp(min=0)
    logt = torch.log(torch.where(k > 0, k, torch.ones_like(k)) / lam)
    dev = 2 * (torch.where(k > 0, k * logt, torch.zeros_like(k)) - (k - lam))
    dev = torch.where(ok, dev, torch.zeros_like(dev)).flatten(1)
    num, cnt = dev @ onehot, ok.flatten(1).float() @ onehot
    per = torch.where(cnt >= 20, num / cnt.clamp(min=1), torch.full_like(num, float("nan")))
    return torch.nanmean(per, dim=1)


def speckle_corr(
    x: torch.Tensor,
    ok: torch.Tensor,
    lam: torch.Tensor,
    ann: torch.Tensor,
    k: torch.Tensor,
) -> torch.Tensor:
    """Speckle correlation of counts ``x`` against model intensities ``lam``: the Pearson residuals
    ``(x - lam) / sqrt(lam + 1)``, high-passed by subtracting their mask-aware Gaussian smoothing (kernel ``k``), and
    the mean correlation of neighbouring bins (lags (0, 1), (1, 0), (1, +-1), (0, 2), (2, 0)) over the bins of
    ``ann``, normalized by the residual variance there. Poisson noise gives about 0; fringes and speckles, which span
    several bins of an oversampled pattern, give a positive value whatever the photon count; NaN without valid bins."""
    z = torch.where(ok, (x - lam) / torch.sqrt(lam.clamp(min=0) + 1), torch.zeros_like(x))
    z_s = smooth(z, k) / smooth(ok.float(), k).clamp(min=1e-3)
    zh = torch.where(ok, z - z_s, torch.zeros_like(z))
    a = ok & ann
    den = (zh**2 * a).flatten(1).sum(1)
    num = torch.zeros_like(den)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0)):
        sh = torch.roll(zh, (dy, dx), (1, 2))
        both = a & torch.roll(a, (dy, dx), (1, 2))
        num += (zh * sh * both).flatten(1).sum(1)
    return torch.where(den > 0, num / 6 / den.clamp(min=1e-12), torch.full_like(den, float("nan")))


def shell_onehot(rbin: torch.Tensor, q0: int = 8, q1: int = 100) -> tuple:
    """(the flat indices of the bins q0 <= rbin < q1, their one-hot shell map ``(n, q1 - q0)``) for `profile_bump`."""
    sel = torch.nonzero(((rbin >= q0) & (rbin < q1)).flatten()).flatten()
    return sel, F.one_hot(rbin.flatten()[sel] - q0, q1 - q0).float()


def direction_onehot(abin: torch.Tensor, ann: torch.Tensor, na: int = 90) -> tuple:
    """(the flat indices of the bins of ``ann``, their one-hot direction map ``(n, na)``) for `angular_streak`."""
    sel = torch.nonzero(ann.flatten()).flatten()
    return sel, F.one_hot(abin.flatten()[sel], na).float()


def profile_bump(
    x: torch.Tensor,
    ok: torch.Tensor,
    lam: torch.Tensor,
    rbin: torch.Tensor,
    q0: int = 8,
    q1: int = 100,
    half: int = 12,
    onehot: tuple | None = None,
) -> torch.Tensor:
    """Radial-profile bump of counts ``x`` against model intensities ``lam``: per 1-bin shell q0 <= q < q1 (shells with
    >= 20 valid bins) the ratio of the summed counts to the summed model; its baseline = the running mean of the ratio
    over +-``half`` shells (weights: the model photons); the largest one-sided significance of the excess over 5
    neighbouring shells. Fringes of a particle make a bump (spheres: rings; rods: lobes); a background stays flat,
    and a smooth change of its shape (halo, level, tilt), which varies from shot to shot, goes into the baseline (a
    straight a + b log q baseline left it in: nanorod backgrounds reached the bump of weak sphere rings); NaN with
    fewer than 12 shells. ``onehot``: `shell_onehot` (rbin, q0, q1), precomputed."""
    sel, oh = onehot if onehot is not None else shell_onehot(rbin, q0, q1)
    w = ok.flatten(1)[:, sel].float()
    # sums per shell as products with the one-hot map (no atomic adds)
    X = (x.flatten(1)[:, sel] * w) @ oh
    L = (lam.flatten(1)[:, sel].clamp(min=0) * w) @ oh
    n = w @ oh
    g = (n >= 20) & (L > 0)
    gq = g.float()
    r = torch.where(g, X / L.clamp(min=1e-9), torch.zeros_like(X))
    Lw = L * gq
    kb = torch.ones(1, 1, 2 * half + 1, device=x.device)
    pad = lambda v: F.pad(v[:, None], (half, half), mode="replicate")  # noqa: E731
    base = F.conv1d(pad(r * Lw), kb)[:, 0] / F.conv1d(pad(Lw), kb)[:, 0].clamp(min=1e-9)
    ex = (r - base) * Lw  # excess photons per shell
    k = torch.ones(1, 1, 5, device=x.device)
    num = F.conv1d(ex[:, None], k)[:, 0]
    den = F.conv1d(Lw[:, None], k)[:, 0]
    full = F.conv1d(gq[:, None], k)[:, 0] >= 5
    z = torch.where(
        full & (den > 0),
        num / den.clamp(min=1e-9).sqrt(),
        torch.full_like(num, -float("inf")),
    )
    zmax = z.max(1).values
    return torch.where(
        (gq.sum(1) >= 12) & torch.isfinite(zmax),
        zmax,
        torch.full_like(zmax, float("nan")),
    )


def angular_streak(
    x: torch.Tensor,
    ok: torch.Tensor,
    lam: torch.Tensor,
    abin: torch.Tensor,
    ann: torch.Tensor,
    na: int = 90,
    onehot: tuple | None = None,
) -> torch.Tensor:
    """Angular streak statistic of counts ``x`` against model intensities ``lam``: the excess photons per direction
    (``na`` angular bins of ``abin`` over the bins of ``ann``), Poisson-normalized, minus their circular running mean
    over +-5 directions; the largest value. A streak or a narrow lobe in a few directions gives a large value, a
    background a small one (a streak in every background shot is in the template and cancels); NaN with fewer than
    20 directions. ``onehot``: `direction_onehot` (abin, ann, na), precomputed."""
    sel, oh = onehot if onehot is not None else direction_onehot(abin, ann, na)
    w = ok.flatten(1)[:, sel].float()
    xs, ls = x.flatten(1)[:, sel], lam.flatten(1)[:, sel].clamp(min=0)
    E = ((xs - ls) * w) @ oh  # sums per direction as products with the one-hot map (no atomic adds)
    V = (ls * w) @ oh
    g = (V > 0).float()
    z = torch.where(V > 0, E / V.clamp(min=1e-9).sqrt(), torch.zeros_like(E))
    k = torch.ones(1, 1, 11, device=x.device)
    pad = lambda v: torch.cat([v[:, -5:], v, v[:, :5]], 1)[:, None]  # noqa: E731
    rm = F.conv1d(pad(z * g), k)[:, 0] / F.conv1d(pad(g), k)[:, 0].clamp(min=1)
    zs = torch.where(g > 0, z - rm, torch.full_like(z, -float("inf"))).max(1).values
    return torch.where((g.sum(1) >= 20) & torch.isfinite(zs), zs, torch.full_like(zs, float("nan")))


EDGE = 3  # speckle and streak: bins this close to an invalid bin (beamstop, gaps, masked template) are left out


def erode(ok: torch.Tensor, r: int = EDGE) -> torch.Tensor:
    """The valid bins of ``ok`` ``(N, H, W)`` at least ``r`` bins (Chebyshev) from any invalid one: the scatter at the
    beamstop and gap edges varies from shot to shot and would read as structure."""
    if r <= 0:
        return ok
    bad = (~ok).float()[:, None]
    return F.max_pool2d(bad, 2 * r + 1, stride=1, padding=r)[:, 0] < 0.5


def _scales(x, m, t):
    ok = m & torch.isfinite(t)
    tz = torch.nan_to_num(t)
    return torch.where(ok, x, torch.zeros_like(x)).flatten(1).sum(1) / torch.where(
        ok, tz.expand_as(x), torch.zeros_like(x)
    ).flatten(1).sum(1).clamp(min=1e-12)


def _to_device(a, device) -> torch.Tensor:
    """An array, or a list of arrays stacked along the first axis, on ``device`` (each part copied into its slice)."""
    if not isinstance(a, (list, tuple)):
        return torch.from_numpy(a).to(device)
    out = torch.empty(
        (sum(len(p) for p in a), *a[0].shape[1:]),
        dtype=torch.from_numpy(a[0][:0]).dtype,
        device=device,
    )
    i = 0
    for p in a:
        out[i : i + len(p)].copy_(torch.from_numpy(p))
        i += len(p)
    return out


class Window:
    """A window's shots on the GPU.

    Parameters
    ----------
    img : numpy.ndarray or list of numpy.ndarray
        Photons ``(N, H, W)``, or a list of such arrays (e.g. one per run) that are put together on the device (no
        concatenated copy in host memory: for a window of a few thousand shots that copy took longer than the
        statistics).
    mask : numpy.ndarray or list of numpy.ndarray
        Valid bins ``(N, H, W)``, as ``img``.
    ring : numpy.ndarray
        Ring map ``(H, W)`` (`workbench.steps.hits.ring_map`).
    device : str
        Torch device.
    c0 : str or float
        ``"data"`` (`c0_from_data`) or a fixed regularization constant.
    rbin : numpy.ndarray or None
        Integer distance from the beam centre in bins ``(H, W)``, for the radial-profile bump (`profile_bump`).
    abin : numpy.ndarray or None
        Direction bin (0-89, 4 degrees each) around the beam centre ``(H, W)``, for the angular streak statistic
        (`angular_streak`; with ``rbin``).
    """

    def __init__(
        self,
        img: np.ndarray,
        mask: np.ndarray,
        ring: np.ndarray,
        device="cuda",
        c0="data",
        rbin: np.ndarray | None = None,
        abin: np.ndarray | None = None,
    ):
        self.x, self.m = _to_device(img, device), _to_device(mask, device)
        self.k = gauss_kernel(device=device)
        self.onehot = ring_onehot(ring, device)
        rr = torch.from_numpy(ring).to(device)
        self.ann = (rr >= 1) & (rr < 20)  # 8-160 bins from the beam centre: where weak fringes lie
        self.k4 = gauss_kernel(4.0, device=device)
        self.c0_mode = c0
        self.device = device
        self.corr = None  # the speckle correlation of every shot of the last `stats` call (with ``corr=True``)
        self.rbin = (
            None if rbin is None else torch.from_numpy(rbin).to(device)
        )  # 1-bin radius (profile bump)
        self.bump = None  # the radial-profile bump of every shot of the last `stats` call (with ``corr=True``)
        self.abin = None  # direction bins (angular streak statistic)
        self.ann2 = None
        self.streak = None  # the angular streak statistic of every shot of the last `stats` call (``corr=True``)
        self.bump_oh = None if rbin is None else shell_onehot(self.rbin)
        self.streak_oh = None
        if rbin is not None and abin is not None:
            self.abin = torch.from_numpy(abin).to(device)
            self.ann2 = (self.rbin >= 12) & (self.rbin < 160)
            self.streak_oh = direction_onehot(self.abin, self.ann2)

    def _parts(self, pool: torch.Tensor):
        xp, mp = self.x[pool], self.m[pool]
        t0 = torch.where(mp, xp, torch.zeros_like(xp)).sum(0) / mp.sum(0).clamp(min=1)
        t0 = torch.where(mp.float().mean(0) >= 0.25, t0, torch.full_like(t0, float("nan")))
        s = _scales(xp, mp, t0[None])
        lam = s.view(-1, 1, 1) * torch.nan_to_num(t0)[None]
        ok = mp & (xp <= lam + 5 * lam.clamp(min=0).sqrt() + 3)
        num = torch.where(ok, xp, torch.zeros_like(xp)).sum(0)
        den = (ok * s.view(-1, 1, 1)).sum(0)
        return xp, ok, s, num, den, ok.sum(0)

    def _mean(self, num, den, cnt, n):
        return torch.where(
            (den > 0) & (cnt / n >= 0.25),
            num / den.clamp(min=1e-12),
            torch.full_like(num, float("nan")),
        )

    def stats(
        self,
        pool: np.ndarray,
        loo: bool = True,
        corr: bool = False,
        rows: np.ndarray | None = None,
        corr_max_d: float | None = None,
    ):
        """Template and statistic of a pool.

        Parameters
        ----------
        pool : numpy.ndarray
            Boolean ``(N,)``: the pool shots.
        loo : bool
            Test the pool shots against their leave-one-out templates.
        corr : bool
            Also the speckle correlation (`speckle_corr`) and, with ``rbin``, the radial-profile bump
            (`profile_bump`) and the angular streak statistic (`angular_streak`) of every shot against the same
            templates, kept in ``self.corr``, ``self.bump`` and ``self.streak`` (numpy, ``(N,)``).
        rows : numpy.ndarray or None
            Boolean ``(N,)``: the statistics of these shots only (the others NaN); None: every shot.
        corr_max_d : float or None
            With ``corr``: the structure statistics only of the shots with <D>q at most this (a shot above it fails
            the pool anyway); the others are NaN until `fill_corr` (``self.skipped``).

        Returns
        -------
        tuple
            ``(regularized template (H, W), <D>q of every shot (N,), c0)``.
        """
        p = torch.from_numpy(pool).to(self.device)
        xp, ok, s, num, den, cnt = self._parts(p)
        n = int(p.sum())
        t_raw = self._mean(num, den, cnt, n)
        c0 = c0_from_data(t_raw, n, self.k) if self.c0_mode == "data" else float(self.c0_mode)
        t = regularize(t_raw[None], torch.tensor([float(n)], device=self.device), self.k, c0)[0]
        # the leave-one-out templates of the pool shots (the others are tested against t), then every shot in chunks
        # (memory: a window may hold a few thousand shots)
        pos = torch.full((len(self.x),), -1, dtype=torch.long, device=self.device)
        tloo = None
        if loo and n > 1:
            idx = torch.nonzero(p).flatten()
            pos[idx] = torch.arange(n, device=self.device)
            tloo = torch.empty((n, *t.shape), dtype=t.dtype, device=self.device)
            for c in range(0, n, 64):
                j = torch.arange(c, min(c + 64, n), device=self.device)
                oj = ok[j]
                tl = self._mean(
                    num[None] - torch.where(oj, xp[j], torch.zeros_like(xp[j])),
                    den[None] - oj * s[j].view(-1, 1, 1),
                    cnt[None] - oj.int(),
                    n - 1,
                )
                tloo[j] = regularize(
                    tl,
                    torch.full((len(j),), float(n - 1), device=self.device),
                    self.k,
                    c0,
                )
        del xp, ok
        self._last = (t, pos, tloo)  # for `fill_corr`
        return t, self._shot_stats(t, pos, tloo, rows, corr, corr_max_d), c0

    def fill_corr(self) -> None:
        """The structure statistics of the shots skipped by the last `stats` call (``corr_max_d``), against the same
        templates: afterwards as if computed in full."""
        sk = getattr(self, "skipped", None)
        if sk is None or not sk.any():
            return
        t, pos, tloo = self._last
        sel = torch.from_numpy(np.flatnonzero(sk)).to(self.device)
        parts = [[], [], []]
        for c in range(0, len(sel), 64):
            j = sel[c : c + 64]
            for q, v in zip(parts, self._structure(*self._model(j, t, pos, tloo)), strict=True):
                q.append(v)
        idx = sel.cpu().numpy()
        for name, q in zip(("corr", "bump", "streak"), parts, strict=True):
            getattr(self, name)[idx] = torch.cat(q).cpu().numpy()
        self.skipped = np.zeros(len(self.x), bool)

    def _model(self, j, t, pos, tloo):
        """Counts, valid bins and model intensities of the shots ``j`` against ``t`` (or their leave-one-out
        template)."""
        xj = self.x[j]
        tj = t[None].expand(len(xj), -1, -1).clone()
        pj = pos[j]
        if tloo is not None and bool((pj >= 0).any()):
            tj[pj >= 0] = tloo[pj[pj >= 0]]
        okj = self.m[j] & torch.isfinite(tj)
        return xj, okj, _scales(xj, okj, tj).view(-1, 1, 1) * torch.nan_to_num(tj)

    def _structure(self, xj, okj, lam):
        """(speckle correlation, bump, streak) of a chunk of shots (NaN where not available)."""
        nan = torch.full((len(xj),), float("nan"), device=xj.device)
        oke = erode(okj)  # away from the mask edges (speckle, streak)
        c = speckle_corr(xj, oke, lam, self.ann, self.k4)
        z = (
            profile_bump(xj, okj, lam, self.rbin, onehot=self.bump_oh)
            if self.rbin is not None
            else nan
        )
        if self.abin is None:
            return c, z, nan
        return c, z, angular_streak(xj, oke, lam, self.abin, self.ann2, onehot=self.streak_oh)

    def against(self, t, corr: bool = True) -> np.ndarray:
        """<D>q of every shot against a given template ``t`` (H, W; NaN = masked) as it is (no leave-one-out); with
        ``corr`` also the structure statistics (``self.corr``, ``self.bump``, ``self.streak``)."""
        t = torch.as_tensor(np.asarray(t, np.float32), device=self.device)
        pos = torch.full((len(self.x),), -1, dtype=torch.long, device=self.device)
        return self._shot_stats(t, pos, None, None, corr)

    def _shot_stats(self, t, pos, tloo, rows, corr, corr_max_d=None):
        """The statistics of the shots of ``rows`` (all if None) against ``t``, or for the shots with ``pos`` >= 0
        against their leave-one-out template ``tloo[pos]``; in chunks (a window may hold a few thousand shots). With
        ``corr_max_d`` the structure statistics only where <D>q <= it (``self.skipped``: the others)."""
        d, out, bump, streak, skipped = [], [], [], [], []
        sel = (
            torch.arange(len(self.x), device=self.device)
            if rows is None
            else torch.from_numpy(np.flatnonzero(rows)).to(self.device)
        )
        for c in range(0, len(sel), 64):
            j = sel[c : c + 64]
            xj, okj, lam = self._model(j, t, pos, tloo)
            dj = dq_batch(xj, okj, lam, self.onehot)
            d.append(dj)
            if not corr:
                continue
            if corr_max_d is None:
                cz = self._structure(xj, okj, lam)
            else:  # only the shots that can still pass
                keep = torch.isfinite(dj) & (dj <= corr_max_d)
                skipped.append(~keep)
                cz = [torch.full((len(j),), float("nan"), device=self.device) for _ in range(3)]
                if bool(keep.any()):
                    for q, v in zip(
                        cz, self._structure(xj[keep], okj[keep], lam[keep]), strict=True
                    ):
                        q[keep] = v
            out.append(cz[0])
            bump.append(cz[1])
            streak.append(cz[2])
        idx = sel.cpu().numpy()

        def full(parts):  # (N,) numpy, NaN outside rows
            v = np.full(len(self.x), np.nan, np.float32)
            if parts:
                v[idx] = torch.cat(parts).cpu().numpy()
            return v

        if corr:
            self.corr, self.bump, self.streak = full(out), full(bump), full(streak)
            self.skipped = np.zeros(len(self.x), bool)
            if skipped:
                self.skipped[idx] = torch.cat(skipped).cpu().numpy()
        return full(d)
