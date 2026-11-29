"""Triton kernel of the 1 x 1 mixing of a spectral branch (tuned on an RTX 6000 Ada).

The mixing is pointwise in q: at every frequency, the C real and C imaginary input channels pass
through the MLP 2C -> 2C (GELU) -> 2C of `k2rnn.model.SpectralBranch`. The kernel takes TP
frequencies of one pattern at a time and processes the 2C hidden units in chunks of HC (GELU is
elementwise, so the share of each chunk in the second product is accumulated directly); FP16
operands, FP32 accumulation. With C = 3 x 32 (k2rNN), the channels are handled as three exact
chunks of 32; otherwise they are padded to a power of two CP and masked.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["Mix"]


@triton.jit
def _mix(
    Z,
    W1,
    B1,
    W2,
    B2,
    Out,
    NPIX,
    C: tl.constexpr,
    CP: tl.constexpr,
    HC: tl.constexpr,
    TP: tl.constexpr,
):
    """Z, Out (B, C, NPIX, 2) FP16 (Re, Im pairs); W1, W2 (2C, 2C) FP16 with the channels ordered
    [Re 0..C-1, Im 0..C-1]; B1, B2 (2C,) FP32."""
    b = tl.program_id(1)
    p0 = tl.program_id(0) * TP
    ci = tl.arange(0, CP)
    cm = ci < C
    pp = p0 + tl.arange(0, TP)
    ok = cm[:, None] & (pp < NPIX)[None, :]
    off = b * C * NPIX * 2 + ci[:, None] * (NPIX * 2) + pp[None, :] * 2
    zr = tl.load(Z + off, mask=ok, other=0.0).to(tl.float16)
    zi = tl.load(Z + off + 1, mask=ok, other=0.0).to(tl.float16)
    outr = tl.zeros((CP, TP), tl.float32)
    outi = tl.zeros((CP, TP), tl.float32)
    for k in tl.static_range((2 * C) // HC):
        hk = k * HC + tl.arange(0, HC)
        w1r = tl.load(W1 + hk[:, None] * (2 * C) + ci[None, :], mask=cm[None, :], other=0.0)
        w1i = tl.load(W1 + hk[:, None] * (2 * C) + C + ci[None, :], mask=cm[None, :], other=0.0)
        h = tl.dot(w1r, zr) + tl.dot(w1i, zi) + tl.load(B1 + hk)[:, None]
        h = 0.5 * h * (1.0 + tl.erf(h * 0.7071067811865476))
        h16 = h.to(tl.float16)
        w2r = tl.load(W2 + ci[:, None] * (2 * C) + hk[None, :], mask=cm[:, None], other=0.0)
        w2i = tl.load(W2 + (C + ci)[:, None] * (2 * C) + hk[None, :], mask=cm[:, None], other=0.0)
        outr = tl.dot(w2r, h16, outr)
        outi = tl.dot(w2i, h16, outi)
    outr += tl.load(B2 + ci, mask=cm, other=0.0)[:, None]
    outi += tl.load(B2 + C + ci, mask=cm, other=0.0)[:, None]
    tl.store(Out + off, outr, mask=ok)
    tl.store(Out + off + 1, outi, mask=ok)


@triton.jit
def _load(Z, b, j, pp, ok, C: tl.constexpr, NPIX, CH: tl.constexpr):
    """Channels j CH ... (j + 1) CH - 1 of Z at the frequencies pp: Re, Im (CH, TP) FP16."""
    ci = j * CH + tl.arange(0, CH)
    off = b * C * NPIX * 2 + ci[:, None] * (NPIX * 2) + pp[None, :] * 2
    re = tl.load(Z + off, mask=ok[None, :], other=0.0)
    return re, tl.load(Z + off + 1, mask=ok[None, :], other=0.0)


@triton.jit
def _first(W1, B1, hk, j, C: tl.constexpr, CH: tl.constexpr, zr, zi, acc):
    """Accumulate the share of the channel chunk j in the hidden units hk."""
    ci = j * CH + tl.arange(0, CH)
    acc = tl.dot(tl.load(W1 + hk[:, None] * (2 * C) + ci[None, :]), zr, acc)
    return tl.dot(tl.load(W1 + hk[:, None] * (2 * C) + C + ci[None, :]), zi, acc)


@triton.jit
def _second(W2, hk, j, C: tl.constexpr, CH: tl.constexpr, h16, ar, ai):
    """Accumulate the share of the hidden units hk in the output channel chunk j."""
    ci = j * CH + tl.arange(0, CH)
    ar = tl.dot(tl.load(W2 + ci[:, None] * (2 * C) + hk[None, :]), h16, ar)
    return ar, tl.dot(tl.load(W2 + (C + ci)[:, None] * (2 * C) + hk[None, :]), h16, ai)


@triton.jit
def _store(Out, B2, b, j, pp, ok, C: tl.constexpr, NPIX, CH: tl.constexpr, ar, ai):
    ci = j * CH + tl.arange(0, CH)
    off = b * C * NPIX * 2 + ci[:, None] * (NPIX * 2) + pp[None, :] * 2
    tl.store(Out + off, ar + tl.load(B2 + ci)[:, None], mask=ok[None, :])
    tl.store(Out + off + 1, ai + tl.load(B2 + C + ci)[:, None], mask=ok[None, :])


@triton.jit
def _mix3(Z, W1, B1, W2, B2, Out, NPIX, C: tl.constexpr, HC: tl.constexpr, TP: tl.constexpr):
    """`_mix` for C = 3 x CH channels (CH a power of two) without padding."""
    CH: tl.constexpr = C // 3
    b = tl.program_id(1)
    pp = tl.program_id(0) * TP + tl.arange(0, TP)
    ok = pp < NPIX
    zr0, zi0 = _load(Z, b, 0, pp, ok, C, NPIX, CH)
    zr1, zi1 = _load(Z, b, 1, pp, ok, C, NPIX, CH)
    zr2, zi2 = _load(Z, b, 2, pp, ok, C, NPIX, CH)
    ar0 = tl.zeros((CH, TP), tl.float32)
    ai0 = tl.zeros((CH, TP), tl.float32)
    ar1 = tl.zeros((CH, TP), tl.float32)
    ai1 = tl.zeros((CH, TP), tl.float32)
    ar2 = tl.zeros((CH, TP), tl.float32)
    ai2 = tl.zeros((CH, TP), tl.float32)
    for k in tl.static_range((2 * C) // HC):
        hk = k * HC + tl.arange(0, HC)
        h = tl.zeros((HC, TP), tl.float32) + tl.load(B1 + hk)[:, None]
        h = _first(W1, B1, hk, 0, C, CH, zr0, zi0, h)
        h = _first(W1, B1, hk, 1, C, CH, zr1, zi1, h)
        h = _first(W1, B1, hk, 2, C, CH, zr2, zi2, h)
        h16 = (0.5 * h * (1.0 + tl.erf(h * 0.7071067811865476))).to(tl.float16)
        ar0, ai0 = _second(W2, hk, 0, C, CH, h16, ar0, ai0)
        ar1, ai1 = _second(W2, hk, 1, C, CH, h16, ar1, ai1)
        ar2, ai2 = _second(W2, hk, 2, C, CH, h16, ar2, ai2)
    _store(Out, B2, b, 0, pp, ok, C, NPIX, CH, ar0, ai0)
    _store(Out, B2, b, 1, pp, ok, C, NPIX, CH, ar1, ai1)
    _store(Out, B2, b, 2, pp, ok, C, NPIX, CH, ar2, ai2)


# tiles per channel count C (best throughput at the best batch size): (HC, TP, num_warps)
TILES = {32: (64, 32, 4), 96: (64, 64, 4)}


def Mix(
    z: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Apply the mixing MLP to a half-spectrum.

    Parameters
    ----------
    z, out : torch.Tensor
        ``(B, C, N, N/2 + 1, 2)`` FP16, contiguous (Re, Im pairs).
    w1, w2 : torch.Tensor
        ``(2C, 2C)`` FP16 weights of the two 1 x 1 convolutions, channels [Re, Im].
    b1, b2 : torch.Tensor
        ``(2C,)`` FP32 biases.
    """
    bsz, c = z.shape[0], z.shape[1]
    npix = z.shape[2] * z.shape[3]
    hc, tp, nw = TILES.get(c, (64, 32, 4))
    hc = min(hc, 2 * c)
    grid = (triton.cdiv(npix, tp), bsz)
    chunk = c // 3
    if c % 3 == 0 and triton.next_power_of_2(chunk) == chunk and chunk >= 16:
        _mix3[grid](z, w1, b1, w2, b2, out, npix, C=c, HC=hc, TP=tp, num_warps=nw)
    else:
        cp = triton.next_power_of_2(c)
        _mix[grid](z, w1, b1, w2, b2, out, npix, C=c, CP=cp, HC=hc, TP=tp, num_warps=nw)
