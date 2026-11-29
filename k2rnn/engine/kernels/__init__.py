"""Hand-written kernels of the spectral branch: FFTs (CUDA C++ through CuPy) and the mixing MLP
(Triton), FP16 tensors throughout.

`SpectralBranch` runs one spectral branch of an FFC block of the r-space FFC refiner: the real
2-D FFT of each 128 x 128 channel, the mixing MLP and the inverse real 2-D FFT, as
`k2rnn.model.SpectralBranch` does with cuFFT. `Reference` is that branch in FP32 PyTorch.
"""

from __future__ import annotations

import torch

__all__ = ["Reference", "SpectralBranch"]

_scratch: dict = {}  # stream -> FP16 buffers (all kept alive: CUDA graphs may hold their pointers)


def _Scratch(n: int, stream: int, device: torch.device) -> torch.Tensor:
    """``n`` FP16 elements of a buffer shared by the branches enqueued on ``stream``.

    The branches on one stream run one after another, so they share one buffer. It grows
    geometrically and every smaller buffer is kept alive, so that a CUDA graph captured earlier
    keeps valid pointers. A new input shape must run once before it is captured (as
    `k2rnn.engine.EngineModel` does), so that the buffer has grown before the capture.
    """
    bufs = _scratch.setdefault(stream, [])
    if not bufs or bufs[-1].numel() < n:
        size = max(n, 2 * bufs[-1].numel()) if bufs else n
        bufs.append(torch.empty(size, device=device, dtype=torch.float16))
    return bufs[-1][:n]


def SpectralBranch(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    out: torch.Tensor,
    stream: int,
    cufft_edges: bool = True,
) -> None:
    """Run one spectral branch on a CUDA stream.

    Parameters
    ----------
    x : torch.Tensor
        ``(B, C, N, N)`` FP16, contiguous, on the GPU (N a power of two from 32 to 128).
    w1, w2 : torch.Tensor
        ``(2C, 2C)`` FP16 weights of the two 1 x 1 convolutions of the mixing MLP.
    b1, b2 : torch.Tensor
        ``(2C,)`` FP32 biases.
    out : torch.Tensor
        ``(B, C, N, N)`` FP16, contiguous: the output.
    stream : int
        Raw CUDA stream handle.
    cufft_edges : bool
        cuFFT's handling of the non-Hermitian edge columns in the inverse FFT (the trained
        models' semantics).
    """
    from .fft import IRFFT2, RFFT2
    from .mixing import Mix

    b, c, h, w = x.shape
    shape = (b, c, h, w // 2 + 1, 2)
    n = b * c * h * (w // 2 + 1) * 2
    with torch.cuda.stream(torch.cuda.ExternalStream(stream)):
        buf = _Scratch(2 * n, stream, x.device)
        z, zo = buf[:n].view(shape), buf[n:].view(shape)
        RFFT2(x, z, stream)
        Mix(z, w1, b1, w2, b2, zo)
        IRFFT2(zo, out, stream, cufft_edges)


def Reference(
    x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor
) -> torch.Tensor:
    """The spectral branch in FP32 with ``torch.fft`` (cuFFT on the GPU), for tests."""
    z = torch.fft.rfft2(x.float(), norm="ortho")
    zz = torch.cat([z.real, z.imag], 1)
    hh = torch.einsum("oc,bchw->bohw", w1.float(), zz) + b1.float()[:, None, None]
    o = torch.einsum("oc,bchw->bohw", w2.float(), torch.nn.functional.gelu(hh))
    re, im = (o + b2.float()[:, None, None]).chunk(2, 1)
    return torch.fft.irfft2(torch.complex(re, im), s=x.shape[-2:], norm="ortho")
