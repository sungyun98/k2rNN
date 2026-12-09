"""Evaluation metrics of the paper (Methods, "Evaluation metrics").

Real-space metrics (simulated patterns with a ground truth)
    PSNR and SSIM after aligning each reconstruction with its ground truth for translation and
    the twin image (`Align`) and scaling it to the ground truth by least squares
    (`LeastSquaresScale`). SSIM uses an 11 x 11 Gaussian window with a standard deviation of
    1.5 pixels; the data range of both metrics is the maximum of the ground truth.

Data-consistency metrics (no ground truth needed)
    A reconstruction x gives the model intensity

        lambda = eta * K_sigma (*) |FT[x]|^2 + b,

    where K_sigma is the Gaussian Schell-model coherence kernel, b a known background (zero for
    simulated patterns), eta the scale that matches the total measured counts and sigma the
    coherence length fitted for each pattern (`FitPartialCoherence`). Over 32 shells of
    constant |q|, 8 pixels wide (radius up to 256 pixels):

    - <D>q is the mean over the shells of the shell-averaged Poisson deviance
      2 [I ln(I / lambda) - (I - lambda)] of the measured counts I (`DevianceShells`);
    - <RF>q is the mean over the shells of the Fourier R-factor of lambda,
      sum |sqrt(lambda) - sqrt(I)| / sum sqrt(I), using the pixels with an expected count of at
      least 3 photons (`RFactorShells`, `ExpectedCounts`).

    Lower values indicate a better fit; for a perfect model, <D>q is about 1 in the shells with
    more than about 0.5 photons per pixel.

The pixel-wise RF (`PixelRFactor`) is the summand of the R-factor at each pixel, for
|FT[x]|^2 scaled to the measured pattern by least squares.

All functions take batched tensors: objects ``(N, 1, 64, 64)``, patterns and masks
``(N, 1, 512, 512)`` (see `k2rnn.physics` for the conventions), and return one value per
pattern ``(N,)`` unless stated otherwise.
"""

from __future__ import annotations

import functools

import numpy as np
import torch
import torch.nn.functional as F
from phaseretrieval import AlignObject
from torch import Tensor

from .physics import FFT2C, GRID, IFFT2C, Intensity, MatchScale

__all__ = [
    "Align",
    "LeastSquaresScale",
    "PSNR",
    "SSIM",
    "ExpectedCounts",
    "ModelIntensity",
    "RFactorShells",
    "DevianceShells",
    "FitPartialCoherence",
    "DataConsistency",
    "PixelRFactor",
    "Evaluate",
    "MedianCI",
]

SHELL_WIDTH = 8  # pixels: one speckle at an oversampling ratio of 8
N_SHELLS = 32  # shells up to a radius of 256 pixels (the circle inscribed in the 512 x 512 pattern)
MIN_SHELL_PIXELS = 20  # a shell enters the shell average only with at least this many pixels
MIN_EXPECTED_COUNT = 3.0  # photons: pixels used by <RF>q (P(I = 0) <= 5% at 3 photons)
SIGMA_GRID = [2.0**j for j in range(11)]  # coherence lengths of the coarse search: 1 ... 1024
SIGMA_STEPS = 5  # parabolic refinement steps on ln(sigma)


# ---- real-space metrics ----------------------------------------------------------------------
def Align(output: Tensor, target: Tensor) -> Tensor:
    """Align reconstructions with their ground truths for translation and the twin image.

    Each output, or its 180-degree rotation (the twin image of a real object) if that
    correlates better with the target, is circularly shifted by the translation that maximizes
    its cross-correlation with the target (``phaseretrieval.AlignObject``).

    Parameters
    ----------
    output, target : torch.Tensor
        Real objects ``(N, 1, H, W)``.

    Returns
    -------
    torch.Tensor
        The aligned outputs ``(N, 1, H, W)``.
    """
    return AlignObject(output, target)


def LeastSquaresScale(output: Tensor, target: Tensor) -> Tensor:
    """Scale each output by the factor ``a`` that minimizes ``||a * output - target||^2``.

    Parameters
    ----------
    output, target : torch.Tensor
        Real objects ``(N, 1, H, W)``.

    Returns
    -------
    torch.Tensor
        ``a * output``, same shape as ``output``.
    """
    num = (output * target).sum(dim=(-2, -1), keepdim=True)
    den = output.square().sum(dim=(-2, -1), keepdim=True).clamp(min=1e-30)
    return output * (num / den)


def PSNR(output: Tensor, target: Tensor) -> Tensor:
    """Peak signal-to-noise ratio ``20 log10(max(target) / RMSE)`` in dB.

    Parameters
    ----------
    output, target : torch.Tensor
        Real objects ``(N, 1, H, W)``, already aligned and scaled (see `Evaluate`).

    Returns
    -------
    torch.Tensor
        ``(N,)``.
    """
    rmse = torch.sqrt((output - target).square().mean(dim=(-3, -2, -1)))
    return 20 * torch.log10(target.amax(dim=(-3, -2, -1)) / rmse)


def _GaussianWindow(size: int, sigma: float, device, dtype) -> Tensor:
    x = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def SSIM(output: Tensor, target: Tensor, size: int = 11, sigma: float = 1.5) -> Tensor:
    """Structural similarity index with a Gaussian window (Wang et al., 2004).

    The local statistics are computed with a ``size x size`` Gaussian window of standard
    deviation ``sigma`` over the positions where the window lies inside the image, with the
    constants ``c1 = (0.01 L)^2`` and ``c2 = (0.03 L)^2`` for the data range ``L = max(target)``;
    the SSIM map is averaged over the image.

    Parameters
    ----------
    output, target : torch.Tensor
        Real objects ``(N, 1, H, W)``, already aligned and scaled (see `Evaluate`).
    size : int
        Window size in pixels.
    sigma : float
        Standard deviation of the window in pixels.

    Returns
    -------
    torch.Tensor
        ``(N,)``.
    """
    w = _GaussianWindow(size, sigma, output.device, output.dtype)
    data_range = target.amax(dim=(-3, -2, -1), keepdim=True)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu1, mu2 = F.conv2d(output, w), F.conv2d(target, w)
    s11 = F.conv2d(output * output, w) - mu1**2
    s22 = F.conv2d(target * target, w) - mu2**2
    s12 = F.conv2d(output * target, w) - mu1 * mu2
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1**2 + mu2**2 + c1) * (s11 + s22 + c2)
    return (num / den).mean(dim=(-3, -2, -1))


# ---- data-consistency metrics ----------------------------------------------------------------
def _Shells(n: int, device, dtype) -> Tensor:
    """One-hot membership ``(n^2, N_SHELLS)`` of the |q| shells around the pattern centre.

    Shell ``j`` holds the pixels at a distance ``r`` from pixel ``(n // 2, n // 2)`` with
    ``j <= r / SHELL_WIDTH < j + 1``; the pixels beyond the last shell belong to none. The
    matrix is built once per size, device and dtype (read-only; do not modify it).
    """
    return _ShellsCached(n, torch.device(device), dtype)


@functools.lru_cache(maxsize=8)
def _ShellsCached(n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    c = torch.arange(n, dtype=torch.float64) - n // 2
    r = torch.sqrt(c[:, None] ** 2 + c[None, :] ** 2)
    shell = (r / SHELL_WIDTH).long().clamp(max=N_SHELLS)
    return F.one_hot(shell.flatten(), N_SHELLS + 1)[:, :N_SHELLS].to(device, dtype)


def _ShellSums(x: Tensor, shells: Tensor) -> Tensor:
    """Sums of ``(N, 1, n, n)`` maps over each shell -> ``(N, N_SHELLS)``."""
    return x.flatten(1) @ shells


def _CoherenceKernel(sigma: Tensor) -> Tensor:
    """Gaussian Schell-model kernel ``exp(-|d|^2 / (2 sigma)^2)`` of the lag ``d`` (pixels).

    Parameters
    ----------
    sigma : torch.Tensor
        Coherence lengths ``(N, 1, 1, 1)`` in lag pixels.

    Returns
    -------
    torch.Tensor
        ``(N, 1, 512, 512)`` on the unshifted lag grid of the autocorrelation (zero lag at
        index (0, 0)), as the autocorrelation ``IFFT2C(|FT[x]|^2)`` is laid out.
    """
    ls = torch.linspace(-GRID // 2, GRID // 2 - 1, GRID, device=sigma.device, dtype=sigma.dtype)
    ii, jj = torch.meshgrid(ls, ls, indexing="ij")
    k = torch.exp(-(ii**2 + jj**2)[None, None] / (2 * sigma) ** 2)
    return torch.fft.ifftshift(k, dim=(-2, -1))


def _Counts(data: Tensor, mask: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Measured counts (clamped at zero, zero at unmeasured pixels) and the mask as ``dtype``."""
    m = mask.to(dtype)
    return (torch.where(m > 0, data.to(dtype), 0.0) * m).clamp(min=0), m  # (a NaN unmeasured: 0)


def _Background(background: Tensor | None, m: Tensor) -> Tensor | None:
    if background is None:
        return None
    return torch.nan_to_num(background.to(m.dtype)).clamp(min=0) * m


def _ScaleToCounts(lam: Tensor, k: Tensor, m: Tensor, b: Tensor | None) -> Tensor:
    """``eta * lam + b`` with ``eta`` such that the total over the measured pixels equals the
    total measured counts."""
    tot = (k * m).sum((-2, -1), keepdim=True)
    if b is not None:
        tot = tot - b.sum((-2, -1), keepdim=True)
    lam = lam * (tot.clamp(min=0) / (lam * m).sum((-2, -1), keepdim=True).clamp(min=1e-30))
    return lam if b is None else lam + b


def _CoherentIntensity(x: Tensor, k: Tensor, mask: Tensor) -> Tensor:
    """``|FT[x]|^2`` of the rectified objects (in the dtype of ``k``), at the measured count."""
    return Intensity(MatchScale(x.clamp(min=0).to(k.dtype), k, mask))


def _PartiallyCoherent(i0: Tensor, sigma: Tensor, ac: Tensor | None = None) -> Tensor:
    """``K_sigma (*) i0`` (fully coherent where ``sigma <= 0``); ``ac``: ``IFFT2C(i0)`` if known."""
    s = sigma.view(-1, 1, 1, 1)
    ac = IFFT2C(i0) if ac is None else ac
    blurred = torch.abs(FFT2C(ac * _CoherenceKernel(s.clamp(min=1e-6))))
    return torch.where(s <= 0, i0, blurred)


def ModelIntensity(
    x: Tensor,
    data: Tensor,
    mask: Tensor,
    sigma: Tensor | None = None,
    background: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Model intensity ``lambda = eta * K_sigma (*) |FT[x]|^2 + b`` of reconstructions.

    Parameters
    ----------
    x : torch.Tensor
        Reconstructions ``(N, 1, 64, 64)`` at any scale (clamped at zero).
    data : torch.Tensor
        Measured counts ``(N, 1, 512, 512)`` (negative values count as zero; values at
        unmeasured pixels are ignored).
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.
    sigma : torch.Tensor or None
        Coherence lengths ``(N,)`` in lag pixels (the kernel is ``exp(-|d|^2 / (2 sigma)^2)`` of
        the lag ``d``); values ``<= 0`` or None: fully coherent.
    background : torch.Tensor or None
        Known background ``(N, 1, 512, 512)`` in counts (None: none).
    dtype : torch.dtype
        Precision of the computation.

    Returns
    -------
    torch.Tensor
        ``(N, 1, 512, 512)``; ``eta`` makes the total of ``lambda`` over the measured pixels
        equal to the total measured counts.
    """
    k, m = _Counts(data, mask, dtype)
    i0 = _CoherentIntensity(x, k, mask)
    lam = i0 if sigma is None else _PartiallyCoherent(i0, sigma.to(dtype))
    return _ScaleToCounts(lam, k, m, _Background(background, m))


def ExpectedCounts(data: Tensor, mask: Tensor, window: int = 5) -> Tensor:
    """Leave-one-out estimate of the expected count of each pixel.

    The mean of the measured counts over the measured pixels of the ``window x window``
    neighbourhood, without the pixel itself. The speckles are about 8 pixels wide at an
    oversampling ratio of 8, so the neighbours share the pixel's intensity, and leaving the pixel
    out avoids selecting its own upward fluctuations. Independent of the reconstruction, it
    selects the same pixels for every method.

    Parameters
    ----------
    data : torch.Tensor
        Measured counts ``(N, 1, 512, 512)`` (negative values count as zero).
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.
    window : int
        Neighbourhood size (odd).

    Returns
    -------
    torch.Tensor
        ``(N, 1, 512, 512)``.
    """
    m = mask.to(data.dtype)
    ker = torch.ones(1, 1, window, window, device=data.device, dtype=data.dtype)
    ker[0, 0, window // 2, window // 2] = 0
    num = F.conv2d(data.clamp(min=0) * m, ker, padding=window // 2)
    den = F.conv2d(m, ker, padding=window // 2)
    return num / den.clamp(min=1)


def RFactorShells(
    intensity: Tensor, data: Tensor, mask: Tensor, min_expected: float = MIN_EXPECTED_COUNT
) -> Tensor:
    """Fourier R-factor of a model intensity in each |q| shell.

    ``RF_j = sum_j |sqrt(lambda) - sqrt(I)| / sum_j sqrt(I)`` over the measured pixels of shell
    ``j`` whose expected count (`ExpectedCounts`) is at least ``min_expected`` photons. A shell
    with fewer than 20 such pixels, or without counts, is NaN. <RF>q is the mean over the valid
    shells (``torch.nanmean(..., dim=1)``).

    Parameters
    ----------
    intensity : torch.Tensor
        Model intensity ``lambda`` ``(N, 1, 512, 512)`` (`ModelIntensity`).
    data : torch.Tensor
        Measured counts ``(N, 1, 512, 512)`` (negative values count as zero).
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.
    min_expected : float
        Minimum expected count of the pixels used (0: all measured pixels).

    Returns
    -------
    torch.Tensor
        ``(N, 32)``: shells of 8 pixels up to a radius of 256 pixels.
    """
    k, m = _Counts(data, mask, intensity.dtype)
    if min_expected > 0:
        m = m * (ExpectedCounts(k, mask) >= min_expected).to(m.dtype)
    a = torch.sqrt((k * m).clamp(min=0))
    f = torch.sqrt(intensity.clamp(min=0)) * m
    shells = _Shells(k.shape[-1], k.device, k.dtype)
    num, den = _ShellSums((f - a).abs(), shells), _ShellSums(a, shells)
    ok = (_ShellSums(m, shells) >= MIN_SHELL_PIXELS) & (den > 0)
    return torch.where(ok, num / den.clamp(min=1e-30), torch.full_like(num, float("nan")))


def DevianceShells(intensity: Tensor, data: Tensor, mask: Tensor) -> Tensor:
    """Mean Poisson deviance per measured pixel in each |q| shell.

    The deviance ``2 [I ln(I / lambda) - (I - lambda)]`` of the measured counts ``I`` given the
    model intensity ``lambda`` (``I ln(I / lambda) = 0`` at ``I = 0``), averaged over the measured
    pixels of each shell. A shell with fewer than 20 measured pixels is NaN. <D>q is the mean over
    the valid shells (``torch.nanmean(..., dim=1)``). Unlike an R-factor, the deviance is a proper
    scoring rule: in expectation it is lowest for the true intensity, also where the counts are
    sparse.

    Parameters
    ----------
    intensity : torch.Tensor
        Model intensity ``lambda`` ``(N, 1, 512, 512)`` (`ModelIntensity`).
    data : torch.Tensor
        Measured counts ``(N, 1, 512, 512)`` (negative values count as zero).
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.

    Returns
    -------
    torch.Tensor
        ``(N, 32)``: shells of 8 pixels up to a radius of 256 pixels.
    """
    k, m = _Counts(data, mask, intensity.dtype)
    lam = intensity.clamp(min=1e-8)
    klogk = torch.where(k > 0, k * torch.log(k.clamp(min=1e-30) / lam), torch.zeros_like(k))
    dev = 2 * (klogk - (k - lam)) * m
    shells = _Shells(k.shape[-1], k.device, k.dtype)
    num, cnt = _ShellSums(dev, shells), _ShellSums(m, shells)
    ok = cnt >= MIN_SHELL_PIXELS
    return torch.where(ok, num / cnt.clamp(min=1), torch.full_like(num, float("nan")))


def FitPartialCoherence(
    x: Tensor,
    data: Tensor,
    mask: Tensor,
    background: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Fit the coherence length sigma of each pattern by minimizing <D>q.

    Every reconstruction gets the same fit: <D>q of ``ModelIntensity(x, data, mask, sigma)`` is
    evaluated on the grid sigma = 1, 2, 4, ..., 1024 lag pixels, then refined by five safeguarded
    parabolic steps on ln(sigma) around the best grid point (falling back to golden-section steps
    when a parabolic step leaves the bracket). The fully coherent model is kept if its <D>q is not
    higher than that of the refined sigma.

    Parameters
    ----------
    x : torch.Tensor
        Reconstructions ``(N, 1, 64, 64)`` at any scale (clamped at zero).
    data : torch.Tensor
        Measured counts ``(N, 1, 512, 512)``.
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.
    background : torch.Tensor or None
        Known background ``(N, 1, 512, 512)`` in counts (None: none).
    dtype : torch.dtype
        Precision of the computation.

    Returns
    -------
    torch.Tensor
        Fitted coherence lengths ``(N,)`` in lag pixels (0: fully coherent).
    """
    dev = data.device
    k, m = _Counts(data, mask, dtype)
    b = _Background(background, m)
    i0 = _CoherentIntensity(x, k, mask)
    ac = IFFT2C(i0)
    n = k.shape[0]

    def MeanDeviance(sig: Tensor) -> Tensor:
        lam = _ScaleToCounts(_PartiallyCoherent(i0, sig, ac), k, m, b)
        return torch.nanmean(DevianceShells(lam, k, mask), dim=1)

    d0 = MeanDeviance(torch.zeros(n, dtype=dtype, device=dev))
    grid = torch.stack(
        [MeanDeviance(torch.full((n,), v, dtype=dtype, device=dev)) for v in SIGMA_GRID]
    )
    j = grid.argmin(0).clamp(1, len(SIGMA_GRID) - 2)
    lg = torch.tensor(SIGMA_GRID, dtype=dtype, device=dev).log()
    idx = torch.arange(n, device=dev)
    x1, x2, x3 = lg[j - 1], lg[j], lg[j + 1]
    f1, f2, f3 = grid[j - 1, idx], grid[j, idx], grid[j + 1, idx]
    for _ in range(SIGMA_STEPS):
        num = (x2 - x1) ** 2 * (f2 - f3) - (x2 - x3) ** 2 * (f2 - f1)
        den = (x2 - x1) * (f2 - f3) - (x2 - x3) * (f2 - f1)
        u = x2 - 0.5 * num / torch.where(den.abs() > 1e-12, den, torch.full_like(den, 1e-12))
        gold = torch.where(x3 - x2 > x2 - x1, x2 + 0.382 * (x3 - x2), x2 - 0.382 * (x2 - x1))
        bad = ~torch.isfinite(u) | (u <= x1) | (u >= x3) | ((u - x2).abs() < 1e-4)
        u = torch.where(bad, gold, u)
        fu = MeanDeviance(u.exp())
        right, better = u > x2, fu < f2
        nx1 = torch.where(right, torch.where(better, x2, x1), torch.where(better, x1, u))
        nf1 = torch.where(right, torch.where(better, f2, f1), torch.where(better, f1, fu))
        nx3 = torch.where(right, torch.where(better, x3, u), torch.where(better, x2, x3))
        nf3 = torch.where(right, torch.where(better, f3, fu), torch.where(better, f2, f3))
        x2, f2 = torch.where(better, u, x2), torch.where(better, fu, f2)
        x1, f1, x3, f3 = nx1, nf1, nx3, nf3
    return torch.where(d0 <= f2, torch.zeros_like(f2), x2.exp())


@torch.no_grad()
def DataConsistency(
    x: Tensor,
    data: Tensor,
    mask: Tensor,
    background: Tensor | None = None,
    fit_coherence: bool = True,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """<RF>q and <D>q of reconstructions, with the partial coherence fitted per pattern.

    The patterns are processed one at a time, as for the values in the paper: batched Fourier
    transforms and sums round differently, which moves the fitted sigma within the tolerance of
    the fit and changes <RF>q and <D>q by up to about 1e-3 (relative).

    Parameters
    ----------
    x : torch.Tensor
        Reconstructions ``(N, 1, 64, 64)`` at any scale (clamped at zero).
    data : torch.Tensor
        Measured counts ``(N, 1, 512, 512)`` (negative values count as zero).
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.
    background : torch.Tensor or None
        Known background ``(N, 1, 512, 512)`` in counts, e.g. a background estimate that was
        subtracted from the data given to the reconstruction method (None: none).
    fit_coherence : bool
        Fit sigma (`FitPartialCoherence`); False: the fully coherent model.
    dtype : torch.dtype
        Precision of the computation.

    Returns
    -------
    dict of torch.Tensor
        ``"rf_q"``: <RF>q, ``"d_q"``: <D>q and ``"sigma"``: the coherence length in lag pixels
        (0: fully coherent), each ``(N,)``. <RF>q is NaN for a pattern without a valid shell.
    """
    res: dict[str, list[Tensor]] = {"rf_q": [], "d_q": [], "sigma": []}
    for i in range(data.shape[0]):
        xi, ki, mi = x[i : i + 1], data[i : i + 1].contiguous(), mask[i : i + 1].contiguous()
        bi = None if background is None else background[i : i + 1].contiguous()
        if fit_coherence:
            sigma = FitPartialCoherence(xi, ki, mi, bi, dtype)
        else:
            sigma = torch.zeros(1, dtype=dtype, device=data.device)
        lam = ModelIntensity(xi, ki, mi, sigma, bi, dtype)
        res["rf_q"].append(torch.nanmean(RFactorShells(lam, ki, mi), dim=1))
        res["d_q"].append(torch.nanmean(DevianceShells(lam, ki, mi), dim=1))
        res["sigma"].append(sigma)
    return {key: torch.cat(v) for key, v in res.items()}


def PixelRFactor(x: Tensor, data: Tensor, mask: Tensor, min_counts: float = 0.5) -> Tensor:
    """Pixel-wise R-factor ``|sqrt(s |FT[x]|^2) - sqrt(I)| / sqrt(I)``.

    The scale ``s`` of the intensity ``|FT[x]|^2`` fits the measured counts ``I`` (clamped at
    zero) by least squares over the measured pixels; the map is given at the measured pixels
    with more than ``min_counts`` photons and is NaN elsewhere.

    Parameters
    ----------
    x : torch.Tensor
        Reconstructions ``(N, 1, 64, 64)`` at any scale.
    data : torch.Tensor
        Measured counts ``(N, 1, 512, 512)``.
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.
    min_counts : float
        Pixels with at most this many photons are left out (NaN).

    Returns
    -------
    torch.Tensor
        ``(N, 1, 512, 512)`` in float32 (computed in float64 from the float32 intensity).
    """
    a = Intensity(torch.nan_to_num(x.float())).double()
    i0 = torch.nan_to_num(data.double()).clamp(min=0)
    m = mask.bool()
    s = (a * i0 * m).sum((-2, -1), keepdim=True)
    s = s / (a * a * m).sum((-2, -1), keepdim=True).clamp(min=1e-30)
    ok = m & (i0 > min_counts)
    rf = (torch.sqrt(s * a) - torch.sqrt(i0)).abs() / torch.sqrt(i0.clamp(min=1e-30))
    return torch.where(ok, rf, torch.full_like(rf, float("nan"))).float()


# ---- evaluation ------------------------------------------------------------------------------
@torch.no_grad()
def Evaluate(
    output: Tensor,
    target: Tensor,
    data: Tensor,
    mask: Tensor,
    background: Tensor | None = None,
    aligned: bool = False,
) -> dict[str, Tensor]:
    """All per-pattern metrics of a batch of reconstructions of simulated patterns.

    Parameters
    ----------
    output : torch.Tensor
        Reconstructions ``(N, 1, 64, 64)`` at the method's own scale.
    target : torch.Tensor
        Ground truths ``(N, 1, 64, 64)``.
    data : torch.Tensor
        Measured counts ``(N, 1, 512, 512)`` given to the method.
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.
    background : torch.Tensor or None
        Known background in counts for the data-consistency metrics (None: none, as for the
        Diffraction model V2 test patterns).
    aligned : bool
        True if ``output`` is already aligned with ``target`` (`Align`).

    Returns
    -------
    dict of torch.Tensor
        ``(N,)`` each: ``"psnr"`` and ``"ssim"`` (after alignment, clamping at zero and the
        least-squares scaling to the ground truth); ``"rf_q"`` (<RF>q), ``"d_q"`` (<D>q) and
        ``"sigma"`` (fitted coherence length) of the aligned output (`DataConsistency`).
    """
    out = output.float() if aligned else Align(output.float(), target)
    out = out.clamp(min=0)
    out_ls = LeastSquaresScale(out, target)
    res = {"psnr": PSNR(out_ls, target), "ssim": SSIM(out_ls, target)}
    res.update(DataConsistency(out, data, mask, background))
    return res


def MedianCI(
    values: np.ndarray, n_boot: int = 4000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Median with its bootstrap confidence interval (percentile method).

    Parameters
    ----------
    values : numpy.ndarray
        Per-pattern values (non-finite values are left out).
    n_boot : int
        Number of bootstrap resamples.
    seed : int
        Seed of the resampling (``numpy.random.default_rng``).
    level : float
        Confidence level.

    Returns
    -------
    tuple of float
        ``(median, lower, upper)``.
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, len(v), (n_boot, len(v)))], axis=1)
    q = 100 * (1 - level) / 2
    return float(np.median(v)), float(np.percentile(meds, q)), float(np.percentile(meds, 100 - q))
