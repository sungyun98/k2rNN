"""Geometry and Fourier helpers shared by the models, the diffraction model and the metrics.

Conventions
-----------
- Objects are real tensors ``(N, 1, 64, 64)`` placed at the centre of a 512 x 512 real-space
  grid (oversampling ratio 8 per axis).
- Diffraction patterns are intensities in photon counts, ``(N, 1, 512, 512)``, with the zero
  frequency at the centre (pixel 256, 256).
- Masks are boolean ``(N, 1, 512, 512)`` tensors, True for measured pixels.
- The k-space grid of the network is the 128 x 128 grid of every fourth pixel of the pattern,
  which samples the far field of the 64 x 64 object window at an oversampling ratio of 2.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

GRID = 512  # pattern size (pixels per axis)
OBJ = 64  # object window (pixels per axis)
KGRID = GRID // 4  # 128: the k-space grid of every fourth pixel
PAD = (GRID - OBJ) // 2  # 224: start of the object window on the 512 x 512 grid


def FFT2C(x: Tensor) -> Tensor:
    """Centred 2-D FFT over the last two axes (zero frequency at index ``n // 2``)."""
    return torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))


def IFFT2C(k: Tensor) -> Tensor:
    """Inverse of `FFT2C`."""
    return torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)))


def PadObject(x: Tensor) -> Tensor:
    """Zero-pad ``(..., W, W)`` objects (W even, at most 512) to the centre of the 512 grid."""
    p = (GRID - x.shape[-1]) // 2
    return F.pad(x, (p, p, p, p))


def CropObject(x: Tensor) -> Tensor:
    """Central 64 x 64 window of ``(..., 512, 512)`` real-space tensors."""
    return x[..., PAD : PAD + OBJ, PAD : PAD + OBJ]


def FarField(x: Tensor) -> Tensor:
    """Complex far field (centred, 512 x 512) of 64 x 64 objects."""
    return FFT2C(PadObject(x))


def Intensity(x: Tensor) -> Tensor:
    """Noise-free diffraction intensity ``|FT[x]|^2`` (centred, 512 x 512) of 64 x 64 objects."""
    return FarField(x).abs().square()


def MatchScale(x: Tensor, data: Tensor, mask: Tensor) -> Tensor:
    """Scale objects so that their far fields carry the measured photon count.

    Each object is multiplied by the factor that makes ``sum(|FT[x]|^2)`` over the measured
    pixels equal to ``sum(data)`` over the same pixels.

    Parameters
    ----------
    x : torch.Tensor
        Real objects ``(N, 1, 64, 64)``.
    data : torch.Tensor
        Intensities ``(N, 1, 512, 512)`` in photon counts (values at unmeasured pixels are
        ignored).
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.

    Returns
    -------
    torch.Tensor
        The scaled objects, same shape and dtype as ``x``.
    """
    m = mask.to(x.real.dtype)
    num = (torch.where(m > 0, data, 0.0).clamp(min=0) * m).sum(dim=(-2, -1), keepdim=True)
    den = (Intensity(x) * m).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-30)
    return x * torch.sqrt(num / den)


def PatternMax(x: Tensor) -> Tensor:
    """Maximum of each pattern ``(N, ...) -> (N,)``.

    Computed as the maximum of the row maxima (the same value as ``x.flatten(1).amax(1)``),
    which TensorRT reduces faster than one reduction over a whole 512 x 512 pattern.
    """
    return x.amax(dim=-1).flatten(1).amax(dim=1)


def CoherenceKernel(sigma: Tensor) -> Tensor:
    """Gaussian Schell model kernel on the lag grid of the autocorrelation.

    Partial coherence multiplies the autocorrelation ``IFFT2C(I)`` by
    k(d) = exp(-|d|^2 / (2 sigma)^2), d the lag in pixels, and transforms back,
    ``FFT2C(IFFT2C(I) * k)``. The kernel is returned in the unshifted order of the output of
    `IFFT2C`, with its zero lag at index (0, 0).

    Parameters
    ----------
    sigma : torch.Tensor
        Widths in pixels, ``(N, 1, 1, 1)`` (or any shape broadcasting to ``(N, 1, 512, 512)``).

    Returns
    -------
    torch.Tensor
        Kernels ``(N, 1, 512, 512)`` with the dtype and device of ``sigma``.
    """
    ls = torch.linspace(-GRID // 2, GRID // 2 - 1, GRID, device=sigma.device, dtype=sigma.dtype)
    ii, jj = torch.meshgrid(ls, ls, indexing="ij")
    k = torch.exp(-(ii**2 + jj**2)[None, None] / (2 * sigma) ** 2)
    return torch.fft.ifftshift(k, dim=(-2, -1))
