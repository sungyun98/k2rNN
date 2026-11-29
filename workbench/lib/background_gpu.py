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


def _scales(x, m, t):
    ok = m & torch.isfinite(t)
    tz = torch.nan_to_num(t)
    return torch.where(ok, x, torch.zeros_like(x)).flatten(1).sum(1) / torch.where(
        ok, tz.expand_as(x), torch.zeros_like(x)
    ).flatten(1).sum(1).clamp(min=1e-12)


class Window:
    """A window's shots on the GPU.

    Parameters
    ----------
    img : numpy.ndarray
        Photons ``(N, H, W)``.
    mask : numpy.ndarray
        Valid bins ``(N, H, W)``.
    ring : numpy.ndarray
        Ring map ``(H, W)`` (`workbench.steps.hits.ring_map`).
    device : str
        Torch device.
    c0 : str or float
        ``"data"`` (`c0_from_data`) or a fixed regularization constant.
    """

    def __init__(
        self, img: np.ndarray, mask: np.ndarray, ring: np.ndarray, device="cuda", c0="data"
    ):
        self.x = torch.from_numpy(img).to(device)
        self.m = torch.from_numpy(mask).to(device)
        self.k = gauss_kernel(device=device)
        self.onehot = ring_onehot(ring, device)
        self.c0_mode = c0
        self.device = device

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

    def stats(self, pool: np.ndarray, loo: bool = True):
        """Template and statistic of a pool.

        Parameters
        ----------
        pool : numpy.ndarray
            Boolean ``(N,)``: the pool shots.
        loo : bool
            Test the pool shots against their leave-one-out templates.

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
        tall = t[None].expand(len(self.x), -1, -1).clone()
        if loo and n > 1:  # pool shots against their leave-one-out templates, in chunks
            idx = torch.nonzero(p).flatten()
            for c in range(0, n, 64):
                j = torch.arange(c, min(c + 64, n), device=self.device)
                oj = ok[j]
                tl = self._mean(
                    num[None] - torch.where(oj, xp[j], torch.zeros_like(xp[j])),
                    den[None] - oj * s[j].view(-1, 1, 1),
                    cnt[None] - oj.int(),
                    n - 1,
                )
                tall[idx[j]] = regularize(
                    tl, torch.full((len(j),), float(n - 1), device=self.device), self.k, c0
                )
        okall = self.m & torch.isfinite(tall)
        sc = _scales(self.x, okall, tall)
        d = dq_batch(self.x, okall, sc.view(-1, 1, 1) * torch.nan_to_num(tall), self.onehot)
        return t, d.cpu().numpy(), c0
