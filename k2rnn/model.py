"""k2rNN and k2rNN-S: non-iterative phase retrieval from one far-field diffraction pattern.

The network follows the paper (Methods, "Network architecture"; Supplementary Fig. 1):

1. **Input mapping.** The pattern I and its mask M are mapped to an RGB image,
   R = ln(1 + I)/max, G = M, B = I/max, and two statistics describe the total photon count and
   the measured fraction, s1 = log10(sum I) - 6 and s2 = 2<M> - 1.
2. **VFM backbone.** A pretrained vision foundation model (DINOv3 ConvNeXt-B for k2rNN, StarNet
   S1 or S4 for k2rNN-S) encodes the RGB image. The features of its four stages are bilinearly
   resized to 32 x 32, projected pixel-wise, and an embedding of (s1, s2) is added to each.
3. **k-space tokens.** Each patch of the pattern (8 x 8 pixels for k2rNN, 16 x 16 for k2rNN-S)
   forms a token from the Fourier features of q ("q-code"), its R and G values and |q|, plus the
   VFM features sampled at the patch centre. The tokens are ordered along a Z-order curve.
4. **k-space ViT.** Blocks of windowed multi-head self-attention (windows of 256 tokens,
   shifted by half a window in every second block), register self-attention with
   register-to-token cross-attention, and token-to-register cross-attention. Each token
   predicts a, b and ln A on its samples of the 128 x 128 k-space grid (every fourth pixel),
   which form the k-space field Y = c1 A exp(i arg(a + ib)), where c1 is the square root of the
   mean sampled intensity over the measured pixels.
5. **k-space mixer.** The amplitude of Y is blended with the measured amplitudes,
   (|Y| + gamma sqrt(I_4)) / (1 + gamma), with a pixel-wise weight gamma >= 0 from a small MLP
   ("Pixel MLP") of ln(1 + I_4)/10 and |q_4|, set to zero at unmeasured pixels; an inverse FFT
   gives the r-space object on the 128 x 128 period.
6. **r-space FFC refiner.** Stages of FFC blocks (group normalization, local 3 x 3 convolutions
   and a spectral branch) refine the object, normalized by c2 = max|Re[x]|. Between stages, the
   updated object passes through a k-space mixer and is fed back through a pixel-wise
   projection.
7. **Output.** The central 64 x 64 window, rectified and scaled so that its far field carries
   the measured photon count.

On CUDA devices the backbone, the k-space ViT and the refiner run in BF16 autocast; the input
mapping, the Fourier transforms and the k-space mixers run in FP32.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .physics import GRID, KGRID, OBJ, MatchScale, PatternMax

__all__ = [
    "CONFIGS",
    "InputMapping",
    "K2rNN",
    "K2rNNConfig",
    "LoadModel",
]


# ---- configuration ---------------------------------------------------------------------------
@dataclass
class K2rNNConfig:
    """Hyperparameters of k2rNN (defaults) and k2rNN-S (see `CONFIGS`).

    Attributes
    ----------
    backbone : str
        timm model name with pretrained tag of the VFM backbone.
    vfm_channels : int
        Channels of each projected backbone stage.
    patch : int
        Patch size of the k-space tokens in pattern pixels (8: 4,096 tokens; 16: 1,024 tokens).
    width, depth, heads : int
        Width, number of blocks and number of attention heads of the k-space ViT.
    window : int
        Tokens per attention window.
    registers : int
        Number of register tokens.
    refiner_stages, refiner_blocks, refiner_channels : int
        Stages, FFC blocks per stage and channels of the r-space FFC refiner.
    """

    backbone: str = "convnext_base.dinov3_lvd1689m"
    vfm_channels: int = 384
    patch: int = 8
    width: int = 192
    depth: int = 8
    heads: int = 6
    window: int = 256
    registers: int = 16
    refiner_stages: int = 4
    refiner_blocks: int = 3
    refiner_channels: int = 96


CONFIGS = {
    "k2rnn": K2rNNConfig(),
    "k2rnn-s1": K2rNNConfig(
        backbone="starnet_s1.in1k",
        vfm_channels=96,
        patch=16,
        width=128,
        depth=6,
        heads=4,
        refiner_stages=6,
        refiner_channels=32,
    ),
    "k2rnn-s4": K2rNNConfig(
        backbone="starnet_s4.in1k",
        vfm_channels=96,
        patch=16,
        width=128,
        depth=6,
        heads=4,
        refiner_stages=6,
        refiner_channels=32,
    ),
}


def _Autocast(x: Tensor, enabled: bool = True):
    """BF16 autocast on CUDA tensors if ``enabled``, a no-op otherwise."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled and x.is_cuda)


# ---- input mapping ---------------------------------------------------------------------------
def InputMapping(data: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Map patterns to the RGB input of the VFM backbone and compute the statistics.

    Parameters
    ----------
    data : torch.Tensor
        Intensities ``(N, 1, 512, 512)`` in photon counts, zero frequency at the centre.
    mask : torch.Tensor
        Boolean ``(N, 1, 512, 512)``, True for measured pixels.

    Returns
    -------
    rgb : torch.Tensor
        ``(N, 3, 512, 512)``: R = ln(1 + I)/max, G = M, B = I/max (unmeasured pixels 0 in R
        and B).
    stats : torch.Tensor
        ``(N, 2)``: s1 = log10(sum I) - 6 and s2 = 2<M> - 1.
    """
    m = mask.float()
    data = torch.where(m > 0, data, 0.0)  # unmeasured pixels ignored (also a NaN there)
    log_i = torch.log1p(data.clamp(min=0)) * m
    r = log_i / PatternMax(log_i).clamp(min=1e-3).view(-1, 1, 1, 1)
    lin = data.clamp(min=0) * m
    total = lin.sum(dim=(-3, -2, -1))
    stats = torch.stack([torch.log10(total.clamp(min=1)) - 6, m.mean(dim=(-3, -2, -1)) * 2 - 1], 1)
    b = lin / PatternMax(lin).clamp(min=1e-12).view(-1, 1, 1, 1)
    return torch.cat([r, m, b], 1), stats


def _MLP(d_in: int, d_out: int) -> nn.Sequential:
    """Embedding MLP of the statistics (Linear, SiLU, Linear)."""
    return nn.Sequential(nn.Linear(d_in, d_out), nn.SiLU(), nn.Linear(d_out, d_out))


# ---- VFM backbone ----------------------------------------------------------------------------
class VFMBackbone(nn.Module):
    """Pretrained VFM backbone with per-stage projections and the statistics embedding.

    Parameters
    ----------
    backbone : str
        timm model name with pretrained tag, e.g. ``"convnext_base.dinov3_lvd1689m"`` or
        ``"starnet_s1.in1k"``.
    channels : int
        Channels of each projected stage.
    weights : str or None
        None: random initialization (to load a k2rNN checkpoint); ``"hub"``: the pretrained
        weights from the Hugging Face Hub (through timm); otherwise the path of a local
        ``model.safetensors`` file with the pretrained weights.
    """

    def __init__(self, backbone: str, channels: int, weights: str | None = None):
        super().__init__()
        import timm

        kw = {"pretrained": weights is not None}
        if weights not in (None, "hub"):
            kw["pretrained_cfg_overlay"] = {"file": weights}
        self.encoder = timm.create_model(
            backbone, features_only=True, out_indices=(0, 1, 2, 3), **kw
        )
        self.proj = nn.ModuleList(
            [nn.Conv2d(c, channels, 1) for c in self.encoder.feature_info.channels()]
        )
        self.stats_embed = _MLP(2, channels)
        self.n = 32  # feature grid
        mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
        self.register_buffer("mean", mean.view(1, 3, 1, 1), persistent=False)  # ImageNet statistics
        self.register_buffer("std", std.view(1, 3, 1, 1), persistent=False)

    def forward(self, rgb: Tensor, stats: Tensor) -> Tensor:
        """``(N, 3, 512, 512)``, ``(N, 2)`` -> concatenated stage features ``(N, 4 C, 32, 32)``."""
        b, n = rgb.shape[0], self.n
        x = (rgb - self.mean) / self.std
        e = self.stats_embed(stats)[:, None]
        tokens = []  # per stage (N, n^2, C), the statistics embedding added at every position
        for f, proj in zip(self.encoder(x), self.proj, strict=True):
            if f.shape[-1] != n:
                f = F.interpolate(f, size=(n, n), mode="bilinear", align_corners=False)
            tokens.append(proj(f).flatten(2).transpose(1, 2) + e)
        return torch.cat([t.transpose(1, 2).reshape(b, -1, n, n) for t in tokens], 1)


# ---- k-space tokens --------------------------------------------------------------------------
def _ZOrder(n: int) -> Tensor:
    """Z-order (Morton) permutation of an n x n grid (n a power of two)."""
    y, x = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    y, x = y.flatten(), x.flatten()
    code = torch.zeros_like(y)
    for b in range(int(math.log2(n))):
        code |= ((x >> b) & 1) << (2 * b) | ((y >> b) & 1) << (2 * b + 1)
    return torch.argsort(code)


class KSpaceTokens(nn.Module):
    """Embedding of the k-space tokens (one per ``patch x patch`` block of the pattern).

    Each token embeds the q-code (32 random Fourier features of its centre q), the R and G
    values of its pixels, |q|, and the VFM features bilinearly sampled at its centre (after
    layer normalization and a linear projection).
    """

    def __init__(self, patch: int, width: int, vfm_channels: int):
        super().__init__()
        self.g = patch // 4  # k-space samples per token side
        self.n = KGRID // self.g  # tokens per side
        n, g = self.n, self.g
        c = (torch.arange(n) * g + (g - 1) / 2 - KGRID // 2) / (KGRID // 2)
        qy, qx = torch.meshgrid(c, c, indexing="ij")
        self.register_buffer("q", torch.stack([qy, qx], -1).view(-1, 2), persistent=False)
        gen = torch.Generator().manual_seed(3)
        self.register_buffer("q_code_freqs", torch.randn(2, 16, generator=gen) * 8.0)
        self.patch_embed = nn.Linear(32 + 2 * patch * patch + 1, width)
        self.vfm_norm = nn.LayerNorm(4 * vfm_channels)
        self.vfm_proj = nn.Linear(4 * vfm_channels, width)
        c = (
            (torch.arange(n) * patch + patch / 2) / GRID
        ) * 2 - 1  # patch centres (align_corners=False)
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        self.register_buffer("centres", torch.stack([xx, yy], -1)[None], persistent=False)
        self.register_buffer("order", _ZOrder(n), persistent=False)
        self.register_buffer("inverse", torch.argsort(_ZOrder(n)), persistent=False)

    def QCode(self) -> Tensor:
        """Random Fourier features of the token centres q (in units of the grid half-width)."""
        a = 2 * math.pi * self.q @ self.q_code_freqs
        return torch.cat([a.sin(), a.cos()], dim=-1)

    def PatchFeatures(self, data: Tensor, mask: Tensor) -> Tensor:
        """Per-token pattern features (q-code, R values, G values, |q|) in Z-order ``(N, T, F)``."""
        b, p = data.shape[0], 4 * self.g
        m = mask.float()
        data = torch.where(m > 0, data, 0.0)  # unmeasured pixels ignored (also a NaN there)
        log_i = torch.log1p(data.clamp(min=0)) * m
        norm = PatternMax(log_i).clamp(min=1e-3).view(-1, 1, 1, 1)
        r = (F.pixel_unshuffle(log_i, p) / norm).flatten(2).transpose(1, 2)
        gm = F.pixel_unshuffle(m, p).flatten(2).transpose(1, 2)
        rq = self.q.norm(dim=-1)[None, :, None].expand(b, -1, 1)
        feat = torch.cat([self.QCode().expand(b, -1, -1), r, gm, rq], -1)
        return feat[:, self.order]

    def VFMFeatures(self, vfm: Tensor) -> Tensor:
        """VFM features ``(N, 4 C, 32, 32)`` at the token centres, in Z-order ``(N, T, F)``."""
        b = vfm.shape[0]
        f = F.grid_sample(
            vfm,
            self.centres.expand(b, -1, -1, -1).to(vfm.dtype),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return self.vfm_proj(self.vfm_norm(f.flatten(2).transpose(1, 2)))[:, self.order]


# ---- k-space ViT -----------------------------------------------------------------------------
def _SplitHeads(t: Tensor, h: int) -> Tensor:
    b, n, d = t.shape
    return t.view(b, n, h, d // h).transpose(1, 2)


def _MergeHeads(t: Tensor) -> Tensor:
    b, h, n, e = t.shape
    return t.transpose(1, 2).reshape(b, n, h * e)


def _FeedForward(d: int, ratio: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d, int(ratio * d)), nn.GELU(), nn.Linear(int(ratio * d), d))


class WindowBlock(nn.Module):
    """Multi-head self-attention within a window of tokens and a GELU MLP (pre-norm, residual)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.norm1, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.norm2, self.mlp = nn.LayerNorm(d), _FeedForward(d, 4.0)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        a = F.scaled_dot_product_attention(*(_SplitHeads(t, self.h) for t in (q, k, v)))
        x = x + self.proj(_MergeHeads(a))
        return x + self.mlp(self.norm2(x))


class RegisterBlock(nn.Module):
    """Register self-attention, register-to-token cross-attention and a GELU MLP.

    The registers attend to each other, then query all tokens of the pattern.
    """

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.norm1, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.proj_cross = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.norm2, self.mlp = nn.LayerNorm(d), _FeedForward(d, 4.0)

    def forward(self, reg: Tensor, tokens: Tensor) -> Tensor:
        q, k, v = self.qkv(self.norm1(reg)).chunk(3, dim=-1)
        a = F.scaled_dot_product_attention(*(_SplitHeads(t, self.h) for t in (q, k, v)))
        reg = reg + self.proj(_MergeHeads(a))
        q = _SplitHeads(self.q(self.norm_q(reg)), self.h)
        k, v = (_SplitHeads(t, self.h) for t in self.kv(self.norm_kv(tokens)).chunk(2, dim=-1))
        reg = reg + self.proj_cross(_MergeHeads(F.scaled_dot_product_attention(q, k, v)))
        return reg + self.mlp(self.norm2(reg))


class TokenBlock(nn.Module):
    """Token-to-register cross-attention and a GELU MLP (the tokens query the registers)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.proj = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.norm2, self.mlp = nn.LayerNorm(d), _FeedForward(d, 2.0)

    def forward(self, tokens: Tensor, reg: Tensor) -> Tensor:
        q = _SplitHeads(self.q(self.norm_q(tokens)), self.h)
        k, v = (_SplitHeads(t, self.h) for t in self.kv(self.norm_kv(reg)).chunk(2, dim=-1))
        tokens = tokens + self.proj(_MergeHeads(F.scaled_dot_product_attention(q, k, v)))
        return tokens + self.mlp(self.norm2(tokens))


class KSpaceViTBlock(nn.Module):
    """One block of the k-space ViT: windowed self-attention (windows shifted by half a window
    if ``shift``), then the register and token cross-attention updates."""

    def __init__(self, d: int, heads: int, window: int, shift: bool):
        super().__init__()
        self.window_size, self.shift = window, shift
        self.window = WindowBlock(d, heads)
        self.registers = RegisterBlock(d, heads)
        self.tokens = TokenBlock(d, heads)

    def forward(self, x: Tensor, reg: Tensor) -> tuple[Tensor, Tensor]:
        b, n, d = x.shape
        w = self.window_size
        if self.shift:
            x = torch.roll(x, -w // 2, dims=1)
        x = self.window(x.reshape(b * n // w, w, d)).reshape(b, n, d)
        if self.shift:
            x = torch.roll(x, w // 2, dims=1)
        reg = self.registers(reg, x)
        x = self.tokens(x, reg)
        return x, reg


class KSpaceViT(nn.Module):
    """Registers, the k-space ViT blocks and the head predicting (a, b, ln A) per sample."""

    def __init__(self, width: int, depth: int, heads: int, window: int, registers: int, g: int):
        super().__init__()
        self.g = g
        self.registers = nn.Parameter(torch.randn(1, registers, width) * 0.02)
        self.register_stats_embed = _MLP(2, width)
        self.blocks = nn.ModuleList(
            [KSpaceViTBlock(width, heads, window, i % 2 == 1) for i in range(depth)]
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * g * g))

    def forward(self, x: Tensor, stats: Tensor) -> Tensor:
        """Tokens ``(N, T, D)`` in Z-order -> per-token outputs ``(N, T, 3 g^2)`` in Z-order."""
        reg = self.registers.expand(x.shape[0], -1, -1) + self.register_stats_embed(stats)[:, None]
        for blk in self.blocks:
            x, reg = blk(x, reg)
        return self.head(x)


# ---- k-space mixer ---------------------------------------------------------------------------
def _KRadius() -> Tensor:
    """|q| on the 128 x 128 k-space grid in units of the grid half-width ``(1, 1, 128, 128)``."""
    c = (torch.arange(KGRID) - KGRID // 2) / (KGRID // 2)
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.sqrt(yy**2 + xx**2)[None, None]


def SampledData(data: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """The pattern and mask sampled at every fourth pixel (the 128 x 128 k-space grid)."""
    d, m = data[..., ::4, ::4], mask[..., ::4, ::4].float()
    d = torch.where((m > 0) | torch.isfinite(d), d, 0.0)  # a NaN at an unmeasured pixel: 0
    return d.clamp(min=0), m


class PixelMLP(nn.Module):
    """Pixel-wise SiLU MLP giving the mixing weight gamma = softplus(MLP(ln(1 + I_4)/10, |q_4|))."""

    def __init__(self, init: float = 1.0, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(2, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.net[2].weight)  # starts at gamma = init everywhere
        nn.init.constant_(self.net[2].bias, float(torch.log(torch.expm1(torch.tensor(init)))))

    def forward(self, log_counts: Tensor, radius: Tensor) -> Tensor:
        return F.softplus(self.net(torch.cat([log_counts, radius.expand_as(log_counts)], 1)))


class KSpaceMixer(nn.Module):
    """Blend the amplitudes of a k-space field with the measured amplitudes.

    The amplitude becomes ``(|Y| + gamma sqrt(I_4)) / (1 + gamma)`` with gamma from the Pixel
    MLP, zero at unmeasured pixels; the phase of Y is kept.
    """

    def __init__(self, init: float = 1.0):
        super().__init__()
        self.pixel_mlp = PixelMLP(init)
        self.register_buffer("radius", _KRadius(), persistent=False)

    def Weight(self, data: Tensor, mask: Tensor) -> Tensor:
        """Mixing weight gamma ``(N, 1, 128, 128)`` (before masking)."""
        dc, mc = SampledData(data, mask)
        return self.pixel_mlp(torch.log1p(dc) * mc / 10, self.radius)

    def forward(self, x: Tensor, data: Tensor, mask: Tensor) -> Tensor:
        """Mix an r-space period ``(N, 1, 128, 128)`` (object window centred) and return the mixed
        period as (real, imaginary) channels ``(N, 2, 128, 128)``."""
        dc, mc = SampledData(data, mask)
        x = x if x.is_complex() else x.float()
        h = KGRID // 2
        f = torch.fft.fftshift(torch.fft.fft2(torch.roll(x, (h, h), (-2, -1))), dim=(-2, -1))
        a = f.abs()
        gamma = self.pixel_mlp(torch.log1p(dc) * mc / 10, self.radius) * mc
        new = (a + gamma * torch.sqrt(dc)) / (1 + gamma)
        f = f * (new / a.clamp(min=1e-8))
        u = torch.roll(torch.fft.ifft2(torch.fft.ifftshift(f, dim=(-2, -1))), (-h, -h), (-2, -1))
        return torch.cat([u.real, u.imag], 1)


def FieldToPeriod(out: Tensor, gamma: Tensor, data: Tensor, mask: Tensor) -> Tensor:
    """k-space field from (a, b, ln A), mixed with the measured amplitudes, to the r-space period.

    Parameters
    ----------
    out : torch.Tensor
        ``(N, 3, 128, 128)``: a, b and ln A on the k-space grid.
    gamma : torch.Tensor
        ``(N, 1, 128, 128)`` mixing weight of the k-space mixer (before masking).
    data, mask : torch.Tensor
        The pattern and its mask, ``(N, 1, 512, 512)``.

    Returns
    -------
    torch.Tensor
        Complex r-space period ``(N, 1, 128, 128)`` with the object window at ``[32:96]``.
    """
    dc, mc = SampledData(data, mask)
    c1 = torch.sqrt(
        (dc * mc).sum(dim=(-2, -1), keepdim=True) / mc.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
    )
    amp = c1 * torch.exp(out[:, 2:3].clamp(-12, 8))
    gamma = gamma * mc
    amp = (amp + gamma * torch.sqrt(dc)) / (1 + gamma)
    phasor = torch.complex(out[:, 0:1], out[:, 1:2])
    field = amp * phasor / phasor.abs().clamp(min=1e-6)
    x = torch.fft.ifft2(torch.fft.ifftshift(field, dim=(-2, -1)))
    return torch.roll(x, shifts=(-KGRID // 2, -KGRID // 2), dims=(-2, -1))


# ---- r-space FFC refiner ---------------------------------------------------------------------
class SpectralBranch(nn.Module):
    """Spectral branch of an FFC block: rFFT, 1 x 1 convolution, GELU, 1 x 1 convolution on the
    real and imaginary parts, inverse rFFT."""

    def __init__(self, c: int):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv2d(2 * c, 2 * c, 1), nn.GELU(), nn.Conv2d(2 * c, 2 * c, 1))

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        z = torch.fft.rfft2(x.float(), norm="ortho")
        z = self.mix(torch.cat([z.real, z.imag], 1).to(x.dtype)).float()
        re, im = z.chunk(2, 1)
        zc = torch.complex(re, im)
        y = torch.fft.irfft2(zc, s=(h, w), norm="ortho")
        if not x.is_cuda and h == w == 128:
            # trained with cuFFT: its inverse rFFT of a 128 x 128 map keeps a part of the
            # non-Hermitian kx = 0 and n/2 columns that the CPU's (pocketfft) drops; added
            # here, so the CPU gives the trained output (engine.export.MatrixSpectralBranch)
            g = torch.fft.ifft(zc[..., [0, -1]], dim=-2, norm="ortho").imag  # (..., h, 2)
            alt = (-1.0) ** torch.arange(w, device=x.device, dtype=y.dtype)
            y = y - (g[..., :1] * alt + g[..., 1:]) / w**0.5
        return y.to(x.dtype)


class FFCBlock(nn.Module):
    """Residual FFC block: group normalization, then a local branch (3 x 3 convolution, group
    normalization, GELU, 3 x 3 convolution) and a spectral branch, added to the input."""

    def __init__(self, c: int):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
        )
        self.spectral = SpectralBranch(c)
        self.norm = nn.GroupNorm(8, c)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        return x + self.local(h) + self.spectral(h)


class RSpaceRefiner(nn.Module):
    """r-space FFC refiner with k-space mixers between its stages."""

    def __init__(self, stages: int, blocks: int, c: int):
        super().__init__()
        self.inp = nn.Conv2d(3, c, 3, padding=1)
        self.stages = nn.ModuleList(
            [nn.Sequential(*[FFCBlock(c) for _ in range(blocks)]) for _ in range(stages)]
        )
        self.to_image = nn.ModuleList([nn.Conv2d(c, 1, 3, padding=1) for _ in range(stages)])
        self.mixers = nn.ModuleList([KSpaceMixer(init=1.0) for _ in range(stages - 1)])
        self.mixer_proj = nn.ModuleList([nn.Conv2d(2, c, 1) for _ in range(stages - 1)])
        for m in self.to_image:  # the refiner starts as the identity
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.bf16 = True  # BF16 autocast on CUDA (see `K2rNN.SetPrecision`)

    def forward(self, x: Tensor, data: Tensor, mask: Tensor) -> Tensor:
        """Complex period ``(N, 1, 128, 128)`` -> refined real period ``(N, 1, 128, 128)``."""
        c2 = x.real.flatten(1).abs().amax(dim=1).clamp(min=1e-12).view(-1, 1, 1, 1)
        y = x.real
        with _Autocast(data, self.bf16):
            h = self.inp(torch.cat([x.real, x.imag, x.abs()], 1) / c2)
            for k, stage in enumerate(self.stages):
                h = stage(h)
                y = y + c2 * self.to_image[k](h).float()
                if k < len(self.mixers):
                    u = self.mixers[k](y, data, mask)
                    h = h + self.mixer_proj[k]((u / c2).to(h.dtype))
        return y


# ---- k2rNN -----------------------------------------------------------------------------------
class K2rNN(nn.Module):
    """k2rNN (default configuration) or k2rNN-S (``CONFIGS["k2rnn-s1"]`` / ``["k2rnn-s4"]``).

    Parameters
    ----------
    config : K2rNNConfig or None
        Hyperparameters (k2rNN if None).
    backbone_weights : str or None
        Pretrained weights of the VFM backbone, as in `VFMBackbone` (None when a k2rNN
        checkpoint is loaded afterwards).

    Notes
    -----
    Call the model with ``(data, mask)``: ``data`` are intensities ``(N, 1, 512, 512)`` in
    photon counts with the zero frequency at the centre (e.g. background-subtracted measured
    patterns), ``mask`` is boolean, True for measured pixels. The output ``(N, 1, 64, 64)`` is
    the real, non-negative projected phase of the object in the central 64 x 64 window,
    scaled so that its far field carries the measured photon count.
    """

    def __init__(self, config: K2rNNConfig | None = None, backbone_weights: str | None = None):
        super().__init__()
        cfg = config or K2rNNConfig()
        if cfg.patch not in (8, 16) or KGRID % (cfg.patch // 4):
            raise ValueError(f"unsupported patch size {cfg.patch}")
        self.config = cfg
        self.backbone = VFMBackbone(cfg.backbone, cfg.vfm_channels, backbone_weights)
        self.tokens = KSpaceTokens(cfg.patch, cfg.width, cfg.vfm_channels)
        g = cfg.patch // 4
        self.vit = KSpaceViT(cfg.width, cfg.depth, cfg.heads, cfg.window, cfg.registers, g)
        self.mixer = KSpaceMixer(init=4.0)
        self.refiner = RSpaceRefiner(cfg.refiner_stages, cfg.refiner_blocks, cfg.refiner_channels)
        self.bf16 = True

    def SetPrecision(self, bf16: bool) -> K2rNN:
        """Choose the precision of the backbone, the k-space ViT and the refiner.

        ``True`` (the default and the paper's setting): BF16 autocast on CUDA; ``False``: FP32,
        e.g. for GPUs without native BF16. The Fourier transforms and the k-space mixers always
        run in FP32. Returns the model.
        """
        self.bf16 = self.refiner.bf16 = bool(bf16)
        return self

    def KSpaceField(self, data: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Run the backbone and the k-space ViT.

        Returns
        -------
        out : torch.Tensor
            ``(N, 3, 128, 128)``: a, b and ln A on the k-space grid (FP32).
        gamma : torch.Tensor
            ``(N, 1, 128, 128)``: weight of the first k-space mixer (before masking).
        """
        b, n, g = data.shape[0], self.tokens.n, self.tokens.g
        feat = self.tokens.PatchFeatures(data, mask)
        rgb, stats = InputMapping(data, mask)
        with _Autocast(data, self.bf16):
            x = self.tokens.patch_embed(feat)
            x = x + self.tokens.VFMFeatures(self.backbone(rgb, stats))
            out = self.vit(x, stats).float()[:, self.tokens.inverse]
        out = F.pixel_shuffle(out.transpose(1, 2).reshape(b, 3 * g * g, n, n), g)
        return out, self.mixer.Weight(data, mask)

    def Period(self, data: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Initial complex period (after the first k-space mixer) and the refined real period."""
        out, gamma = self.KSpaceField(data, mask)
        x = FieldToPeriod(out, gamma, data, mask)
        return x, self.refiner(x, data, mask)

    @staticmethod
    def Readout(y: Tensor, data: Tensor, mask: Tensor) -> Tensor:
        """Central 64 x 64 window of a period, rectified and scaled to the measured photon count."""
        s = KGRID // 2 - OBJ // 2
        return MatchScale(F.relu(y[..., s : s + OBJ, s : s + OBJ]), data, mask)

    def forward(self, data: Tensor, mask: Tensor) -> Tensor:
        _, y = self.Period(data, mask)
        return self.Readout(y, data, mask)

    def VFMParameters(self) -> list[nn.Parameter]:
        """Parameters of the pretrained VFM backbone (fine-tuned at a lower learning rate)."""
        return list(self.backbone.encoder.parameters())


# ---- loading ---------------------------------------------------------------------------------
def LoadModel(path: str, device: str | torch.device = "cpu") -> K2rNN:
    """Build a model from a checkpoint file and load its weights.

    Parameters
    ----------
    path : str
        Checkpoint written by `SaveModel` or the training script: a dict with ``"config"``
        (the `K2rNNConfig` fields) and ``"model_state_dict"``.
    device : str or torch.device
        Device of the returned model.

    Returns
    -------
    K2rNN
        The model in evaluation mode.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = K2rNN(K2rNNConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


def SaveModel(model: K2rNN, path: str, **extra) -> None:
    """Save a model as ``{"config", "model_state_dict", **extra}`` (loadable by `LoadModel`)."""
    torch.save(
        {"config": asdict(model.config), "model_state_dict": model.state_dict(), **extra}, path
    )
