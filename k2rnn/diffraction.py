"""Diffraction model V2: the simulator of the training, validation and test patterns.

Each pattern is generated on the GPU from a new random object and new random conditions in five
stages. Every random draw of a batch comes from one ``torch.Generator``, so a seed fixes the
batch exactly; each feature has its own switch (a probability or a range in
`DiffractionModelV2Config`).

1. **Object.** An EMNIST character (balanced split), binarized at 0.1, dilated by a square kernel
   of 3-7 px on the native 28 x 28 px, flipped (p 0.5), rotated by 0-360 deg and scaled
   isotropically so that its extent (longest side) is 20-60 px (linear), binarized again after
   the transform; multiplied by a greyscale CIFAR-100 crop (random resized crop) resized to the
   particle's bounding box. The normalized projected thickness s is the product normalized to a
   maximum of 1. The exit wave of a single-element particle is
   o = exp[(i - r) phi_max s] - 1 with r = beta/delta in 5e-4-0.5 and phi_max in 1e-3-2 rad
   (both log-uniform). The target is the phase phi = phi_max s (real, non-negative).
2. **Far field.** The Ewald-sphere curvature series
   F = sum_n (-i kappa rho^2)^n / n! FT[o m_n], where m_n is the column moment of order n of
   (z/D)^n over a column of relative thickness s with mid-plane zeta_0 = alpha s / 2
   (alpha uniform in -1-1), kappa = c phi_max with c log-uniform in 0.2-min(200, 5/phi_max),
   terms while kappa^n/n! >= 1e-3 (for the largest kappa of the batch),
   rho = |q_perp - q_0| / q_max with q_max the q of the grid corner (256 sqrt(2) px) and q_0 the
   beam centre, offset from the grid centre by the beam-centre error Delta (uniform +-2 px per
   axis). Delta is applied exactly as the phase ramp exp(2 pi i Delta.x / 512) on the object, so
   the pattern is evaluated at q - Delta without interpolation. The FT is taken on the 64 x 64
   object zero-padded to 512 x 512.
3. **Intensity.** |F|^2; Gaussian Schell model partial coherence with sigma = 0.2-50 x the object
   size (log-uniform; the convention of `k2rnn.physics.CoherenceKernel`); scaled to 1e5-1e7
   photons over the 512 x 512 grid (log-uniform). Radial background (p 0.2): level 1e-3-1 of
   S_ref, a mix with weight w (uniform 0-1) of a flat part and (q + 5)^-n, n uniform 2-4.
   Streaks (p 0.1): 1-2 lines through the beam centre with a Gaussian profile of FWHM 1-10 px
   (linear), level 1e-3-1 of S_ref at the reference shell, falling as (q + 5)^-n. S_ref is the
   object's mean signal in the shell 224-256 px from the true beam centre.
4. **Detector.** Poisson noise on S + B; gain errors (p 0.2: pixel 0.5-5 %, block 1-10 % on a
   random 1-4 x 1-8 panel grid, linear); Gaussian readout noise of 0.02-0.5 photon (log-uniform);
   offsets (p 0.8, each component with p 0.6: blocks 1e-3-0.2, banding 1e-3-0.1, fixed pattern
   2e-3-0.2, a smooth field 1e-3-0.1 with length 5-200 px, and bad pixels, a fraction
   1e-5-2e-3 of the pixels, of which 75 % are hot (+U(0, 1) x 1-20 photons) and 25 % are set to
   zero at the end and stay unmasked); background subtraction g (1 + eps) B with eps uniform
   +-0.2 wherever background is present. The patterns stay continuous (no thresholding).
5. **Masks.** NVIDIA irregular masks with DPR's augmentations but without DPR's central
   rectangle (see ``scripts/make_datasets.py``), randomly flipped per axis; a rectangular
   beamstop (half sizes 5-50 px per axis, linear, centre within +-min(10, half size) px of the
   true beam centre); detector gaps (p 0.5: each direction with p 0.75, 1-3 full-length bands of
   width 1-20 px, the first within +-20 px of the true beam centre).

Data sources
------------
`SimulationSource` reads, below a ``data_root`` directory:

- EMNIST, balanced split, raw idx files:
  ``EMNIST/raw/emnist-balanced-{train,test}-images-idx3-ubyte``;
- CIFAR-100, python version: ``cifar-100-python/{train,test}``;

and, below a ``mask_root`` directory, the bit-packed mask libraries built from the NVIDIA
Irregular Mask Dataset by ``scripts/make_datasets.py masks``: ``masks_train_96000.npy`` and
``masks_test_12000.npy``.
"""

from __future__ import annotations

import math
import os
import pickle
import struct
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .physics import FFT2C, GRID, IFFT2C, OBJ, CoherenceKernel, PadObject

__all__ = [
    "DiffractionModelV2Config",
    "EwaldField",
    "MakeFarField",
    "MakeMasks",
    "MakeObjects",
    "MakeOffsets",
    "Simulate",
    "SimulationSource",
    "UnpackMasks",
]

QMAX = GRID // 2 * math.sqrt(2)  # q at the grid corner, px
SHELL = (224.0, 256.0)  # reference shell of S_ref around the true beam centre, px
EMNIST_FILE = "EMNIST/raw/emnist-balanced-{}-images-idx3-ubyte"  # {} = train / test
CIFAR_DIR = "cifar-100-python"
TRAIN_MASKS = "masks_train_96000.npy"
TEST_MASKS = "masks_test_12000.npy"


@dataclass
class DiffractionModelV2Config:
    """Probabilities and ranges of diffraction model V2 (defaults: the paper's).

    Ranges are ``(low, high)``; the comment of each field says whether it is drawn uniformly
    (linear) or log-uniformly (log).

    Attributes
    ----------
    n_obj : (float, float)
        Object extent (longest side) in px, linear.
    dilate : (int, int)
        Size of the square dilation kernel on the 28 x 28 px character, integer, inclusive.
    r : (float, float)
        r = beta/delta of the single-element particle, log.
    phi_max : (float, float)
        Maximum phase phi_max in rad, log.
    p_curv : float
        Probability of the Ewald-sphere curvature.
    c : (float, float)
        Curvature factor c = kappa/phi_max, log; the upper bound is also at most
        ``kappa_max / phi_max``.
    kappa_max : float
        Largest curvature strength kappa.
    series_tol : float
        Terms of the curvature series are kept while kappa^n/n! >= ``series_tol``.
    centre_err : float
        Beam-centre error Delta in px per axis, uniform in +-``centre_err``.
    p_coh : float
        Probability of partial coherence.
    sigma_rel : (float, float)
        Coherence width sigma relative to the object extent, log.
    photons : (float, float)
        Photon count over the 512 x 512 grid, log.
    p_bg, bg_level, bg_n, bg_w : float, (float, float) x 3
        Radial background: probability, level relative to S_ref (log), power-law exponent n
        (linear) and weight of the flat part (linear).
    p_streak, streak_w, streak_level : float, (float, float) x 2
        Streaks: probability, FWHM in px (linear) and level relative to S_ref (log).
    p_gain, gain_pix, gain_blk : float, (float, float) x 2
        Gain errors: probability, pixel and block standard deviations (linear).
    readout : (float, float)
        Gaussian readout noise in photons, log.
    p_dc, p_comp : float
        Probability of offsets and of each offset component.
    dc_block, dc_band, dc_fixed, dc_smooth : (float, float)
        Standard deviations in photons of the block, banding, fixed-pattern and smooth offset
        components, log.
    smooth_len : (float, float)
        Correlation length of the smooth offset field in px, log.
    bad_frac : (float, float)
        Fraction of bad pixels, log.
    hot_amp : (float, float)
        Maximum offset of hot pixels in photons, log.
    p_zero : float
        Share of the bad pixels set to zero (the rest are hot).
    eps : float
        Relative error of the background subtraction, uniform in +-``eps``.
    poisson : bool
        Poisson noise.
    p_mask : float
        Probability of an irregular mask.
    p_beamstop, bs_half, bs_off : float, (float, float), float
        Beamstop: probability, half sizes in px per axis (linear) and largest centre offset
        from the true beam centre in px.
    p_gaps, p_gap_dir, gap_n, gap_w, gap_near : float, float, (int, int), (float, float), float
        Detector gaps: probability, probability per direction, number of bands (inclusive),
        band width in px (linear) and largest offset of the first band from the true beam
        centre in px.
    """

    # 1. object
    n_obj: tuple[float, float] = (20.0, 60.0)
    dilate: tuple[int, int] = (3, 7)
    r: tuple[float, float] = (5e-4, 0.5)
    phi_max: tuple[float, float] = (1e-3, 2.0)
    # 2. far field
    p_curv: float = 1.0
    c: tuple[float, float] = (0.2, 200.0)
    kappa_max: float = 5.0
    series_tol: float = 1e-3
    centre_err: float = 2.0
    # 3. intensity
    p_coh: float = 1.0
    sigma_rel: tuple[float, float] = (0.2, 50.0)
    photons: tuple[float, float] = (1e5, 1e7)
    p_bg: float = 0.2
    bg_level: tuple[float, float] = (1e-3, 1.0)
    bg_n: tuple[float, float] = (2.0, 4.0)
    bg_w: tuple[float, float] = (0.0, 1.0)
    p_streak: float = 0.1
    streak_w: tuple[float, float] = (1.0, 10.0)
    streak_level: tuple[float, float] = (1e-3, 1.0)
    # 4. detector
    p_gain: float = 0.2
    gain_pix: tuple[float, float] = (0.005, 0.05)
    gain_blk: tuple[float, float] = (0.01, 0.1)
    readout: tuple[float, float] = (0.02, 0.5)
    p_dc: float = 0.8
    p_comp: float = 0.6
    dc_block: tuple[float, float] = (1e-3, 0.2)
    dc_band: tuple[float, float] = (1e-3, 0.1)
    dc_fixed: tuple[float, float] = (2e-3, 0.2)
    dc_smooth: tuple[float, float] = (1e-3, 0.1)
    smooth_len: tuple[float, float] = (5.0, 200.0)
    bad_frac: tuple[float, float] = (1e-5, 2e-3)
    hot_amp: tuple[float, float] = (1.0, 20.0)
    p_zero: float = 0.25
    eps: float = 0.2
    poisson: bool = True
    # 5. masks
    p_mask: float = 1.0
    p_beamstop: float = 1.0
    bs_half: tuple[float, float] = (5.0, 50.0)
    bs_off: float = 10.0
    p_gaps: float = 0.5
    p_gap_dir: float = 0.75
    gap_n: tuple[int, int] = (1, 3)
    gap_w: tuple[float, float] = (1.0, 20.0)
    gap_near: float = 20.0


# ---- random draws ----------------------------------------------------------------------------
def _uniform(n: int, rng: tuple[float, float], g: torch.Generator, dev: torch.device) -> Tensor:
    return rng[0] + (rng[1] - rng[0]) * torch.rand(n, device=dev, generator=g)


def _log_uniform(n: int, rng: tuple[float, float], g: torch.Generator, dev: torch.device) -> Tensor:
    if rng[0] <= 0:  # a range starting at 0 switches the feature off (no draw)
        return torch.full((n,), float(rng[0]), device=dev)
    lo, hi = math.log(rng[0]), math.log(rng[1])
    return torch.exp(lo + (hi - lo) * torch.rand(n, device=dev, generator=g))


def _bernoulli(n: int, p: float, g: torch.Generator, dev: torch.device) -> Tensor:
    return torch.rand(n, device=dev, generator=g) < p


def _integers(n: int, lo: int, hi: int, g: torch.Generator, dev: torch.device) -> Tensor:
    """Uniform integers in ``[lo, hi]`` (inclusive)."""
    return torch.randint(lo, hi + 1, (n,), device=dev, generator=g)


# ---- sources ---------------------------------------------------------------------------------
def _read_emnist(data_root: str, train: bool) -> np.ndarray:
    """EMNIST characters (balanced split) ``(N, 28, 28)`` uint8 from the raw idx file."""
    path = os.path.join(data_root, EMNIST_FILE.format("train" if train else "test"))
    with open(path, "rb") as f:
        _, n, h, w = struct.unpack(">IIII", f.read(16))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, h, w).copy()


def _read_cifar_grey(data_root: str, train: bool) -> np.ndarray:
    """CIFAR-100 images in greyscale ``(N, 32, 32)`` float32 in [0, 1] (ITU-R 601-2 luma)."""
    with open(os.path.join(data_root, CIFAR_DIR, "train" if train else "test"), "rb") as f:
        d = pickle.load(f, encoding="bytes")[b"data"].reshape(-1, 3, 32, 32).astype(np.float32)
    return (0.299 * d[:, 0] + 0.587 * d[:, 1] + 0.114 * d[:, 2]) / 255.0


class SimulationSource:
    """Characters, densities and bit-packed masks of one split, kept on the device.

    Parameters
    ----------
    split : {'train', 'valid', 'test'}
        ``'train'``: the EMNIST and CIFAR-100 training splits and the training mask library.
        ``'valid'`` / ``'test'``: the first / second halves of the EMNIST test split
        (9,400 characters each), of the CIFAR-100 test split (5,000 images each) and of the
        test mask library (6,000 masks each).
    data_root : str
        Directory holding ``EMNIST/raw/emnist-balanced-{train,test}-images-idx3-ubyte`` and
        ``cifar-100-python/{train,test}``.
    mask_root : str
        Directory holding the mask libraries ``masks_train_96000.npy`` and
        ``masks_test_12000.npy``.
    device : str or torch.device
        Device of the simulation.
    mask_file : str, optional
        File name of the mask library in ``mask_root`` instead of the default of the split.

    Attributes
    ----------
    glyph : torch.Tensor
        Characters ``(N_g, 28, 28)`` uint8.
    dens : torch.Tensor
        Greyscale images ``(N_d, 32, 32)`` float32 in [0, 1].
    masks : torch.Tensor
        Bit-packed masks ``(N_m, 512 * 512 / 8)`` uint8 (see `UnpackMasks`).
    """

    def __init__(
        self,
        split: str,
        data_root: str,
        mask_root: str,
        device: str | torch.device = "cuda",
        mask_file: str | None = None,
    ):
        if split not in ("train", "valid", "test"):
            raise ValueError(f"unknown split {split!r}")
        train = split == "train"
        glyph, dens = _read_emnist(data_root, train), _read_cifar_grey(data_root, train)
        name = mask_file or (TRAIN_MASKS if train else TEST_MASKS)
        masks = np.load(os.path.join(mask_root, name), mmap_mode="r")
        if not train:

            def half(a: np.ndarray) -> slice:
                return slice(0, len(a) // 2) if split == "valid" else slice(len(a) // 2, len(a))

            glyph, dens, masks = glyph[half(glyph)], dens[half(dens)], masks[half(masks)]
        self.glyph = torch.from_numpy(np.ascontiguousarray(glyph)).to(device)
        self.dens = torch.from_numpy(np.ascontiguousarray(dens)).to(device)
        self.masks = torch.from_numpy(np.array(masks)).to(device)  # copy of the memory map
        self.device = self.glyph.device
        self.split = split


def UnpackMasks(packed: Tensor) -> Tensor:
    """Unpack bit-packed masks.

    Parameters
    ----------
    packed : torch.Tensor
        ``(N, 512 * 512 / 8)`` uint8, bits in little order (``np.packbits(..., bitorder='little')``
        of the flattened 512 x 512 mask).

    Returns
    -------
    torch.Tensor
        Boolean masks ``(N, 1, 512, 512)``, True for measured pixels.
    """
    bits = (packed[..., None] >> torch.arange(8, device=packed.device, dtype=torch.uint8)) & 1
    return bits.reshape(-1, 1, GRID, GRID).bool()


# ---- 1. object -------------------------------------------------------------------------------
def MakeObjects(
    n: int, cfg: DiffractionModelV2Config, src: SimulationSource, g: torch.Generator
) -> tuple[Tensor, dict[str, Tensor]]:
    """Random normalized projected thicknesses s (stage 1, without the exit wave).

    Parameters
    ----------
    n : int
        Number of objects.
    cfg : DiffractionModelV2Config
        Ranges of the draws.
    src : SimulationSource
        Characters and densities.
    g : torch.Generator
        Generator on ``src.device``.

    Returns
    -------
    s : torch.Tensor
        ``(n, 1, 64, 64)`` float32 in [0, 1], maximum 1.
    info : dict of str to torch.Tensor
        Draws ``(n,)``: ``n_obj`` (extent, px), ``dilate`` (kernel size), ``theta`` (rad).
    """
    dev = src.device
    gi = torch.randint(0, len(src.glyph), (n,), device=dev, generator=g)
    sh = (src.glyph[gi].float() > int(255 * 0.1)).float()[:, None]  # binarized, (n, 1, 28, 28)
    k = _integers(n, cfg.dilate[0], cfg.dilate[1], g, dev)
    out = torch.empty_like(sh)
    for kk in range(cfg.dilate[0], cfg.dilate[1] + 1):  # square maximum filter
        sel = k == kk
        if sel.any():
            p = F.pad(sh[sel], ((kk - 1) // 2, kk // 2, (kk - 1) // 2, kk // 2))
            out[sel] = F.max_pool2d(p, kk, stride=1)
    sh = out
    # flip, rotate, then scale so that the rotated extent (longest side) is n_obj
    flip = torch.where(_bernoulli(n, 0.5, g, dev), -1.0, 1.0)
    th = _uniform(n, (0.0, 2 * math.pi), g, dev)
    nobj = _uniform(n, cfg.n_obj, g, dev)
    c28 = torch.arange(28, device=dev).float() - 13.5
    yy, xx = torch.meshgrid(c28, c28, indexing="ij")  # pixel centres, origin at the centre
    xf = xx[None] * flip[:, None, None]
    cs, sn = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    u = cs * xf - sn * yy[None]  # rotated frame (x right, y down)
    v = sn * xf + cs * yy[None]
    half = 0.5 * (cs.abs() + sn.abs())  # half extent of a rotated unit pixel
    on = sh[:, 0] > 0
    big = torch.tensor(1e6, device=dev)
    umin = torch.where(on, u - half, big).flatten(1).amin(1)
    umax = torch.where(on, u + half, -big).flatten(1).amax(1)
    vmin = torch.where(on, v - half, big).flatten(1).amin(1)
    vmax = torch.where(on, v + half, -big).flatten(1).amax(1)
    ext = torch.maximum(umax - umin, vmax - vmin).clamp(min=1.0)
    scale = nobj / ext
    cu, cv = (umax + umin) / 2, (vmax + vmin) / 2
    # pixel centres of the 64 x 64 window -> rotated frame -> character frame
    cw = torch.arange(OBJ, device=dev).float() - (OBJ - 1) / 2
    wy, wx = torch.meshgrid(cw, cw, indexing="ij")
    ru = wx[None] / scale[:, None, None] + cu[:, None, None]
    rv = wy[None] / scale[:, None, None] + cv[:, None, None]
    gx = (cs * ru + sn * rv) * flip[:, None, None]
    gy = -sn * ru + cs * rv
    grid = torch.stack([(gx + 13.5 + 0.5) / 28 * 2 - 1, (gy + 13.5 + 0.5) / 28 * 2 - 1], -1)
    shape = (
        F.grid_sample(sh, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5
    ).float()
    density = _density(shape, src, g)
    s = _normalize(shape * density, shape)
    return s, {"n_obj": nobj, "dilate": k.float(), "theta": th}


def _normalize(s: Tensor, shape: Tensor) -> Tensor:
    """s / max s; a black crop falls back to the binary shape."""
    m = s.flatten(1).amax(1).view(-1, 1, 1, 1)
    return torch.where(m > 1e-3, s / m.clamp(min=1e-3), shape)


def _density(shape: Tensor, src: SimulationSource, g: torch.Generator) -> Tensor:
    """A random resized crop of a random greyscale CIFAR-100 image mapped onto the bounding box
    of each particle, ``(n, 1, 64, 64)``."""
    n, dev = shape.shape[0], shape.device
    big = torch.tensor(1e6, device=dev)
    di = torch.randint(0, len(src.dens), (n,), device=dev, generator=g)
    dens = src.dens[di][:, None]
    area = _uniform(n, (0.08, 1.0), g, dev)
    lr = _uniform(n, (math.log(3 / 4), math.log(4 / 3)), g, dev)
    cw_ = (torch.sqrt(area * torch.exp(lr)) * 32).clamp(max=32.0)
    ch_ = (torch.sqrt(area / torch.exp(lr)) * 32).clamp(max=32.0)
    x0 = torch.rand(n, device=dev, generator=g) * (32 - cw_)
    y0 = torch.rand(n, device=dev, generator=g) * (32 - ch_)
    rows, cols = shape[:, 0].amax(2) > 0, shape[:, 0].amax(1) > 0  # (n, 64)
    idx = torch.arange(OBJ, device=dev).float()
    r0 = torch.where(rows, idx, big).amin(1)
    r1 = torch.where(rows, idx, -big).amax(1) + 1
    c0 = torch.where(cols, idx, big).amin(1)
    c1 = torch.where(cols, idx, -big).amax(1) + 1
    py = (idx[None, :, None] + 0.5 - r0[:, None, None]) / (r1 - r0).clamp(min=1)[:, None, None]
    px = (idx[None, None, :] + 0.5 - c0[:, None, None]) / (c1 - c0).clamp(min=1)[:, None, None]
    sy = y0[:, None, None] + py * ch_[:, None, None]  # CIFAR pixel coordinates
    sx = x0[:, None, None] + px * cw_[:, None, None]
    dgrid = torch.stack(
        [(sx / 32 * 2 - 1).expand(n, OBJ, OBJ), (sy / 32 * 2 - 1).expand(n, OBJ, OBJ)], -1
    )
    return F.grid_sample(dens, dgrid, mode="bilinear", padding_mode="border", align_corners=False)


# ---- 2. far field ----------------------------------------------------------------------------
def _q_grid(dev: torch.device) -> tuple[Tensor, Tensor]:
    """Pixel coordinates ``(1, 512, 1)`` (rows) and ``(1, 1, 512)`` (columns)."""
    k = torch.arange(GRID, device=dev).float()
    return k.view(1, GRID, 1), k.view(1, 1, GRID)


def EwaldField(
    s: Tensor,
    phi_max: Tensor,
    r: Tensor,
    kappa: Tensor,
    alpha: Tensor,
    delta: Tensor,
    tol: float = 1e-3,
) -> tuple[Tensor, int]:
    """Far field of single-element objects with Ewald-sphere curvature and beam-centre error.

    Computes F = sum_n (-i kappa rho^2)^n / n! FT[o m_n ramp] for o = exp[(i - r) phi_max s] - 1,
    with rho = |q - q_0| / q_max, the column moments m_n of (z/D)^n over a column of relative
    thickness s between (alpha - 1) s / 2 and (alpha + 1) s / 2, and the ramp
    exp(2 pi i Delta.x / 512) of the beam-centre error.

    Parameters
    ----------
    s : torch.Tensor
        Normalized projected thicknesses ``(n, 1, 64, 64)`` float32.
    phi_max, r, kappa, alpha : torch.Tensor
        ``(n,)`` maximum phase (rad), beta/delta, curvature strength and mid-plane factor.
    delta : torch.Tensor
        Beam-centre error ``(n, 2)`` in px (rows, columns).
    tol : float
        Terms are kept while kappa^n/n! >= ``tol`` for the largest kappa of the batch.

    Returns
    -------
    field : torch.Tensor
        Complex far field ``(n, 512, 512)`` complex64, zero frequency at (256, 256).
    n_terms : int
        Number of terms of the series.
    """
    n, dev = s.shape[0], s.device
    phi = phi_max.view(-1, 1, 1, 1) * s
    mu = r.view(-1, 1, 1, 1) * phi
    o = torch.exp(torch.complex(-mu, phi)) - 1  # exp(i phi - mu) - 1
    y = torch.arange(GRID, device=dev).float()
    ramp = torch.exp(
        2j
        * math.pi
        * (
            delta[:, 0].view(-1, 1, 1, 1) * y.view(1, 1, -1, 1)
            + delta[:, 1].view(-1, 1, 1, 1) * y.view(1, 1, 1, -1)
        )
        / GRID
    )
    op = torch.complex(PadObject(o.real), PadObject(o.imag)) * ramp
    km = float(kappa.max())
    nterm = 1
    while km**nterm / math.factorial(nterm) >= tol:
        nterm += 1
    if nterm == 1:
        return FFT2C(op[:, 0]), 1
    by, bx = GRID // 2 + delta[:, 0], GRID // 2 + delta[:, 1]
    qy, qx = _q_grid(dev)
    rho2 = ((qy - by.view(-1, 1, 1)) ** 2 + (qx - bx.view(-1, 1, 1)) ** 2) / QMAX**2
    tau = PadObject(s[:, 0])  # relative column thickness (D = thickness at s = 1)
    a = (alpha.view(-1, 1, 1) - 1) * tau / 2
    b = (alpha.view(-1, 1, 1) + 1) * tau / 2
    tz = tau.clamp(min=1e-12)
    fld = torch.zeros(n, GRID, GRID, dtype=torch.complex64, device=dev)
    for j in range(nterm):  # one term at a time keeps the memory at a few fields
        mom = torch.where(
            tau > 0,
            (b ** (j + 1) - a ** (j + 1)) / ((j + 1) * tz),
            torch.full_like(tau, float(j == 0)),
        )
        coef = (-1j * kappa.view(-1, 1, 1) * rho2) ** j / math.factorial(j)
        fld = fld + FFT2C(op[:, 0] * mom) * coef
    return fld, nterm


def MakeFarField(
    s: Tensor, cfg: DiffractionModelV2Config, g: torch.Generator
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Exit waves and coherent intensities of objects s (stages 1-2).

    Parameters
    ----------
    s : torch.Tensor
        Normalized projected thicknesses ``(n, 1, 64, 64)`` float32.
    cfg : DiffractionModelV2Config
        Ranges of the draws.
    g : torch.Generator
        Generator on the device of ``s``.

    Returns
    -------
    intensity : torch.Tensor
        ``|F|^2`` ``(n, 1, 512, 512)`` float32, zero frequency at (256, 256).
    phi : torch.Tensor
        Target phase phi = phi_max s ``(n, 1, 64, 64)`` float32, rad.
    info : dict of str to torch.Tensor
        Draws: ``phi_max``, ``r``, ``kappa``, ``c``, ``alpha``, ``n_terms`` ``(n,)`` and
        ``delta`` ``(n, 2)``.
    """
    n, dev = s.shape[0], s.device
    phi_max = _log_uniform(n, cfg.phi_max, g, dev)
    r = _log_uniform(n, cfg.r, g, dev)
    delta = (2 * torch.rand(n, 2, device=dev, generator=g) - 1) * cfg.centre_err
    curv = _bernoulli(n, cfg.p_curv, g, dev)
    c_hi = torch.minimum(torch.full_like(phi_max, cfg.c[1]), cfg.kappa_max / phi_max)
    c = torch.exp(
        math.log(cfg.c[0])
        + (torch.log(c_hi) - math.log(cfg.c[0])) * torch.rand(n, device=dev, generator=g)
    )
    kappa = torch.where(curv, c * phi_max, torch.zeros_like(c))
    alpha = _uniform(n, (-1.0, 1.0), g, dev)
    phi = phi_max.view(-1, 1, 1, 1) * s
    fld, nterm = EwaldField(s, phi_max, r, kappa, alpha, delta, cfg.series_tol)
    intensity = fld.abs().square()[:, None]
    info = {
        "phi_max": phi_max,
        "r": r,
        "kappa": kappa,
        "c": torch.where(kappa > 0, kappa / phi_max, 0.0),
        "alpha": alpha,
        "delta": delta,
        "n_terms": torch.full_like(phi_max, float(nterm)),
    }
    return intensity, phi, info


# ---- 4. detector -----------------------------------------------------------------------------
def _tiling(n: int, g: torch.Generator, dev: torch.device) -> tuple[Tensor, Tensor]:
    """Panel row and column ids ``(n, 512)`` of a random 1-4 x 1-8 grid with a random phase."""
    yy = torch.arange(GRID, device=dev)
    npy, npx = _integers(n, 1, 4, g, dev), _integers(n, 1, 8, g, dev)
    sy = torch.randint(0, GRID, (n,), device=dev, generator=g)
    sx = torch.randint(0, GRID, (n,), device=dev, generator=g)
    rid = (((yy[None] + sy[:, None]) % GRID) * npy[:, None]) // GRID
    cid = (((yy[None] + sx[:, None]) % GRID) * npx[:, None]) // GRID
    return rid, cid


def _block_field(n: int, sigma: Tensor, g: torch.Generator, dev: torch.device) -> Tensor:
    """Gaussian values of standard deviation ``sigma`` (n,) per panel, ``(n, 1, 512, 512)``."""
    rid, cid = _tiling(n, g, dev)
    pid = rid[:, :, None] * 8 + cid[:, None, :]
    off = torch.randn(n, 32, device=dev, generator=g) * sigma[:, None]
    return torch.gather(off, 1, pid.flatten(1)).view(n, 1, GRID, GRID)


def MakeOffsets(
    n: int, cfg: DiffractionModelV2Config, g: torch.Generator, dev: torch.device
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Residual offset field of the detector, including the hot pixels (stage 4).

    Parameters
    ----------
    n : int
        Number of patterns.
    cfg : DiffractionModelV2Config
        Ranges of the draws.
    g : torch.Generator
        Generator on ``dev``.
    dev : torch.device
        Device.

    Returns
    -------
    field : torch.Tensor
        Offsets ``(n, 1, 512, 512)`` float32 in photons.
    zero : torch.Tensor
        Boolean ``(n, 1, 512, 512)``, True for the bad pixels set to zero.
    info : dict of str to torch.Tensor
        Draws ``(n,)``: ``dc`` (offsets on), ``dc_bad`` (bad pixels on), ``bad_frac``.
    """
    on = _bernoulli(n, cfg.p_dc, g, dev)

    def comp() -> Tensor:
        return on & _bernoulli(n, cfg.p_comp, g, dev)

    def f(b: Tensor) -> Tensor:
        return b.float().view(-1, 1, 1, 1)

    c_blk, c_band, c_fix, c_smooth, c_bad = comp(), comp(), comp(), comp(), comp()
    field = _block_field(n, _log_uniform(n, cfg.dc_block, g, dev), g, dev) * f(c_blk)
    rid, cid = _tiling(n, g, dev)
    sb = _log_uniform(n, cfg.dc_band, g, dev)[:, None, None]
    rb = torch.randn(n, GRID, 8, device=dev, generator=g) * sb
    cb = torch.randn(n, 4, GRID, device=dev, generator=g) * sb
    rows = torch.gather(rb, 2, cid[:, None, :].expand(n, GRID, GRID))
    cols = torch.gather(cb, 1, rid[:, :, None].expand(n, GRID, GRID))
    field = field + (rows + cols)[:, None] * f(c_band)
    field = field + torch.randn(n, 1, GRID, GRID, device=dev, generator=g) * _log_uniform(
        n, cfg.dc_fixed, g, dev
    ).view(-1, 1, 1, 1) * f(c_fix)
    lvl, ln = _log_uniform(n, cfg.dc_smooth, g, dev), _log_uniform(n, cfg.smooth_len, g, dev)
    for i in torch.nonzero(c_smooth).flatten().tolist():
        size = max(2, int(round(GRID / float(ln[i]))))
        z = F.interpolate(
            torch.randn(1, 1, size, size, device=dev, generator=g),
            size=(GRID, GRID),
            mode="bicubic",
            align_corners=False,
        )
        field[i] += ((z - z.mean()) / z.std().clamp(min=1e-6))[0] * lvl[i]
    frac = _log_uniform(n, cfg.bad_frac, g, dev).view(-1, 1, 1, 1) * f(c_bad)
    bad = torch.rand(n, 1, GRID, GRID, device=dev, generator=g) < frac
    zero = bad & (torch.rand(n, 1, GRID, GRID, device=dev, generator=g) < cfg.p_zero)
    hot = bad & ~zero
    amp = _log_uniform(n, cfg.hot_amp, g, dev).view(-1, 1, 1, 1) * torch.rand(
        n, 1, GRID, GRID, device=dev, generator=g
    )
    field = field + hot * amp
    info = {"dc": on.float(), "dc_bad": c_bad.float(), "bad_frac": frac.flatten()}
    return field, zero, info


# ---- 5. masks --------------------------------------------------------------------------------
def MakeMasks(
    n: int,
    beam: Tensor,
    cfg: DiffractionModelV2Config,
    src: SimulationSource,
    g: torch.Generator,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Masks of irregular regions, beamstop and detector gaps (stage 5).

    Parameters
    ----------
    n : int
        Number of masks.
    beam : torch.Tensor
        True beam centres ``(n, 2)`` in pixel coordinates (rows, columns) of the centred grid.
    cfg : DiffractionModelV2Config
        Ranges of the draws.
    src : SimulationSource
        Mask library.
    g : torch.Generator
        Generator on ``src.device``.

    Returns
    -------
    mask : torch.Tensor
        Boolean ``(n, 1, 512, 512)``, True for measured pixels.
    info : dict of str to torch.Tensor
        Draws ``(n,)``: ``bs_hy``, ``bs_hx`` (beamstop half sizes, 0 without beamstop), ``gaps``,
        ``n_bands``.
    """
    dev = src.device
    qy, qx = _q_grid(dev)
    valid = torch.ones(n, 1, GRID, GRID, dtype=torch.bool, device=dev)
    use = _bernoulli(n, cfg.p_mask, g, dev)
    if use.any():
        mi = torch.randint(0, len(src.masks), (n,), device=dev, generator=g)
        m = UnpackMasks(src.masks[mi])
        fy = _bernoulli(n, 0.5, g, dev).view(-1, 1, 1, 1)
        fx = _bernoulli(n, 0.5, g, dev).view(-1, 1, 1, 1)
        m = torch.where(fy, m.flip(-2), m)
        m = torch.where(fx, m.flip(-1), m)
        valid &= torch.where(use.view(-1, 1, 1, 1), m, valid)
    # rectangular beamstop near the true beam centre
    bs = _bernoulli(n, cfg.p_beamstop, g, dev)
    hy, hx = _uniform(n, cfg.bs_half, g, dev), _uniform(n, cfg.bs_half, g, dev)
    oy = (2 * torch.rand(n, device=dev, generator=g) - 1) * hy.clamp(max=cfg.bs_off)
    ox = (2 * torch.rand(n, device=dev, generator=g) - 1) * hx.clamp(max=cfg.bs_off)
    cy, cx = (beam[:, 0] + oy).view(-1, 1, 1), (beam[:, 1] + ox).view(-1, 1, 1)
    rect = ((qy - cy).abs() < hy.view(-1, 1, 1)) & ((qx - cx).abs() < hx.view(-1, 1, 1))
    valid &= ~(rect & bs.view(-1, 1, 1))[:, None]
    # detector gaps
    gaps = _bernoulli(n, cfg.p_gaps, g, dev)
    band = torch.zeros(n, GRID, GRID, dtype=torch.bool, device=dev)
    nb = torch.zeros(n, device=dev)
    for axis, coord in ((0, qy), (1, qx)):
        on = gaps & _bernoulli(n, cfg.p_gap_dir, g, dev)
        cnt = _integers(n, cfg.gap_n[0], cfg.gap_n[1], g, dev)
        for j in range(cfg.gap_n[1]):
            w = torch.round(_uniform(n, cfg.gap_w, g, dev))
            near = beam[:, axis] + (2 * torch.rand(n, device=dev, generator=g) - 1) * cfg.gap_near
            anyw = torch.rand(n, device=dev, generator=g) * GRID
            ctr = torch.where(torch.full_like(near, j == 0, dtype=torch.bool), near, anyw)
            act = on & (cnt > j)
            nb += act.float()
            band |= act.view(-1, 1, 1) & ((coord - ctr.view(-1, 1, 1)).abs() < w.view(-1, 1, 1) / 2)
    valid &= ~band[:, None]
    info = {
        "bs_hy": torch.where(bs, hy, 0.0),
        "bs_hx": torch.where(bs, hx, 0.0),
        "gaps": gaps.float(),
        "n_bands": nb,
    }
    return valid, info


# ---- full model ------------------------------------------------------------------------------
def Simulate(
    n: int,
    src: SimulationSource,
    cfg: DiffractionModelV2Config | None = None,
    g: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Simulate a batch of patterns with diffraction model V2 (stages 1-5).

    Parameters
    ----------
    n : int
        Number of patterns. The number of curvature terms depends on the largest kappa of the
        batch, so a seed reproduces a set only with the same batch sizes.
    src : SimulationSource
        Characters, densities and masks of one split.
    cfg : DiffractionModelV2Config, optional
        Probabilities and ranges (default: the paper's).
    g : torch.Generator, optional
        Generator on ``src.device``; every draw of the batch comes from it.

    Returns
    -------
    data : torch.Tensor
        Masked patterns (pattern x mask) ``(n, 1, 512, 512)`` float32 in photon counts, zero
        frequency at (256, 256); continuous, and negative where noise and offsets exceed the
        signal.
    mask : torch.Tensor
        Boolean ``(n, 1, 512, 512)``, True for measured pixels.
    target : torch.Tensor
        Phase phi = phi_max s ``(n, 1, 64, 64)`` float32, rad.
    info : dict of str to torch.Tensor
        Every draw per pattern, ``(n,)`` (``delta``: ``(n, 2)``), from `MakeObjects`,
        `MakeFarField`, the intensity stage (``flux``, ``sigma_rel`` (inf when coherent),
        ``bg``, ``bg_level``, ``bg_w``, ``bg_n``, ``streak``, ``n_streaks``), `MakeOffsets`,
        the detector stage (``gain``, ``gain_pix``, ``gain_blk``, ``readout``, ``eps``) and
        `MakeMasks`.
    """
    cfg = cfg or DiffractionModelV2Config()
    dev = src.device
    info: dict[str, Tensor] = {}
    # 1-2. object and far field
    s, oi = MakeObjects(n, cfg, src, g)
    info.update(oi)
    inten, phi, fi = MakeFarField(s, cfg, g)
    info.update(fi)
    nobj = info["n_obj"]
    # 3. partial coherence and photon count
    coh = _bernoulli(n, cfg.p_coh, g, dev)
    sig = _log_uniform(n, cfg.sigma_rel, g, dev) * nobj
    if coh.any():
        k = CoherenceKernel(sig.view(-1, 1, 1, 1))
        k = torch.where(coh.view(-1, 1, 1, 1), k, torch.ones_like(k))
        inten = torch.abs(FFT2C(IFFT2C(inten) * k))
    flux = _log_uniform(n, cfg.photons, g, dev).view(-1, 1, 1, 1)
    lam = inten * flux / inten.sum(dim=(-2, -1), keepdim=True)  # expected photon counts
    # background around the true beam centre
    beam = torch.stack([GRID // 2 + info["delta"][:, 0], GRID // 2 + info["delta"][:, 1]], 1)
    qy, qx = _q_grid(dev)
    dy, dx = qy - beam[:, 0].view(-1, 1, 1), qx - beam[:, 1].view(-1, 1, 1)
    d = torch.sqrt(dy**2 + dx**2)[:, None]
    shell = ((d >= SHELL[0]) & (d < SHELL[1])).float()
    sref = (lam * shell).sum((-2, -1), keepdim=True) / shell.sum((-2, -1), keepdim=True)
    bg = _bernoulli(n, cfg.p_bg, g, dev)
    nb = _uniform(n, cfg.bg_n, g, dev).view(-1, 1, 1, 1)
    pw = (d + 5) ** (-nb)
    pw = pw / ((pw * shell).sum((-2, -1), keepdim=True) / shell.sum((-2, -1), keepdim=True))
    w = _uniform(n, cfg.bg_w, g, dev).view(-1, 1, 1, 1)
    lvl = _log_uniform(n, cfg.bg_level, g, dev).view(-1, 1, 1, 1)
    B = bg.view(-1, 1, 1, 1) * lvl * sref * (w + (1 - w) * pw)
    st = _bernoulli(n, cfg.p_streak, g, dev)
    nst = _integers(n, 1, 2, g, dev)
    for j in range(2):
        th = _uniform(n, (0.0, math.pi), g, dev).view(-1, 1, 1, 1)
        fw = _uniform(n, cfg.streak_w, g, dev).view(-1, 1, 1, 1)
        sl = _log_uniform(n, cfg.streak_level, g, dev).view(-1, 1, 1, 1)
        ns = _uniform(n, cfg.bg_n, g, dev).view(-1, 1, 1, 1)
        dl = (-torch.sin(th) * dx[:, None] + torch.cos(th) * dy[:, None]).abs()
        prof = torch.exp(-4 * math.log(2) * dl**2 / fw**2) * ((d + 5) / (sum(SHELL) / 2 + 5)) ** (
            -ns
        )
        act = (st & (nst > j)).view(-1, 1, 1, 1)
        B = B + act * sl * sref * prof
    info.update(
        {
            "flux": flux.flatten(),
            "sigma_rel": torch.where(coh, sig / nobj, torch.full_like(sig, float("inf"))),
            "bg": bg.float(),
            "bg_level": torch.where(bg, lvl.flatten(), 0.0),
            "streak": st.float(),
            "bg_w": torch.where(bg, w.flatten(), 0.0),
            "bg_n": torch.where(bg, nb.flatten(), 0.0),
            "n_streaks": torch.where(st, nst.float(), 0.0),
        }
    )
    # 4. detector
    x = torch.poisson((lam + B).clamp(min=0), generator=g) if cfg.poisson else lam + B
    gain = _bernoulli(n, cfg.p_gain, g, dev)
    gp, gb = _uniform(n, cfg.gain_pix, g, dev), _uniform(n, cfg.gain_blk, g, dev)
    gmap = (1 + gp.view(-1, 1, 1, 1) * torch.randn(n, 1, GRID, GRID, device=dev, generator=g)) * (
        1 + _block_field(n, gb, g, dev)
    )
    gmap = torch.where(gain.view(-1, 1, 1, 1), gmap, torch.ones_like(gmap))
    x = x * gmap
    sr = _log_uniform(n, cfg.readout, g, dev).view(-1, 1, 1, 1)
    x = x + sr * torch.randn(n, 1, GRID, GRID, device=dev, generator=g)
    dc, zero, di = MakeOffsets(n, cfg, g, dev)
    x = x + dc
    eps = _uniform(n, (-cfg.eps, cfg.eps), g, dev).view(-1, 1, 1, 1)
    x = x - gmap * (1 + eps) * B  # background subtraction (B = 0 without background)
    x = torch.where(zero, torch.zeros_like(x), x)
    info.update(di)
    info.update(
        {
            "gain": gain.float(),
            "gain_pix": torch.where(gain, gp, 0.0),
            "gain_blk": torch.where(gain, gb, 0.0),
            "readout": sr.flatten(),
            "eps": eps.flatten(),
        }
    )
    # 5. masks
    mask, mi = MakeMasks(n, beam, cfg, src, g)
    info.update(mi)
    return x * mask, mask, phi, info
