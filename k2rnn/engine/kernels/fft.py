"""Hand-written 2-D real FFTs of N x N planes for the spectral branches.

CUDA C++ compiled at run time for each N (NVRTC through CuPy); tuned on an RTX 6000 Ada
(Ada Lovelace, sm_89). One thread block transforms one plane, entirely in shared memory:

- rows: the N-point real transform as an N/2-point complex FFT of ``x[2n] + i x[2n+1]``,
  followed by the even/odd split;
- columns: N-point complex radix-2 FFTs;
- one warp per row or column; the butterflies in FP16 arithmetic (``half2``), the even/odd split
  and the twiddle factors in FP32; the "ortho" scale split over the two passes to stay within
  the FP16 range;
- FP16 real planes in, the half-spectrum as interleaved FP16 (Re, Im) pairs out, in the layout
  of ``torch.fft.rfft2`` ``(B, C, N, N/2 + 1)``, and back.

The inverse transform handles the kx = 0 and kx = N/2 columns, where a mixed half-spectrum is
not Hermitian, as cuFFT does for batched 128 x 128 transforms (``cufft_edges``; see
`k2rnn.engine.export.MatrixSpectralBranch`), so that the kernels reproduce the transforms the
models were trained with; without it, the exact inverse (the imaginary parts of the edge columns
dropped).
"""

from __future__ import annotations

import math

import torch

__all__ = ["IRFFT2", "RFFT2"]

_SOURCE = r"""
#include <cuda_fp16.h>
__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// twiddle factors tw[j] = e^{-2 pi i j / N}, j < H
__device__ __forceinline__ void twiddles(float2* tw) {
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
        float s, c;
        sincospif(-2.f * j / (float)N, &s, &c);
        tw[j] = make_float2(c, s);
    }
}

// (ar br - ai bi, ar bi + ai br) in half2 arithmetic
__device__ __forceinline__ __half2 hcmul(__half2 a, __half2 b) {
    __half2 t = __hmul2(__high2half2(a), __lowhigh2highlow(b));  // (ai bi, ai br)
    t = __halves2half2(__hneg(__low2half(t)), __high2half(t));
    return __hfma2(__low2half2(a), b, t);
}

// in-place radix-2 DIT FFT (length L = 2^logL <= N) of a per-warp buffer in bit-reversed order
__device__ __forceinline__ void warp_fft(__half2* buf, int L, int logL, const __half2* tw, bool inv,
                                         int lane) {
    for (int s = 1; s <= logL; ++s) {
        int m = 1 << s, h = m >> 1, step = N >> s;
        for (int b = lane; b < (L >> 1); b += 32) {
            int j = b & (h - 1), i0 = ((b >> (s - 1)) << s) + j, i1 = i0 + h;
            __half2 w = tw[j * step];
            if (inv) w = __halves2half2(__low2half(w), __hneg(__high2half(w)));
            __half2 t = hcmul(w, buf[i1]), u = buf[i0];
            buf[i0] = __hadd2(u, t);
            buf[i1] = __hsub2(u, t);
        }
        __syncwarp();
    }
}

extern "C" __global__ void __launch_bounds__(NT) rfft2(const __half* __restrict__ x,
                                                       __half2* __restrict__ z) {
    extern __shared__ float2 sm[];
    float2* tw = sm; __half2* twh = reinterpret_cast<__half2*>(tw + H); __half2* scr = twh + H;
    __half2* S = scr + NW * N;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __half2* buf = scr + warp * N;
    twiddles(tw);
    __syncthreads();
    for (int j = tid; j < H; j += NT) twh[j] = __float22half2_rn(tw[j]);
    __syncthreads();
    const __half2* xp = reinterpret_cast<const __half2*>(x + (size_t)blockIdx.x * N * N);
    const __half2 s1 = __float2half2_rn(SC_ROW), s2 = __float2half2_rn(SC_COL);
    for (int y = warp; y < N; y += NW) {  // rows: real transform via an H-point complex FFT
        for (int n = lane; n < H; n += 32)
            buf[__brev(n) >> (32 - LOGH)] = __hmul2(xp[y * H + n], s1);
        __syncwarp();
        warp_fft(buf, H, LOGH, twh, false, lane);
        for (int k = lane; k <= H; k += 32) {  // even / odd split (FP32)
            float2 a = __half22float2(buf[k & (H - 1)]), b = __half22float2(buf[(H - k) & (H - 1)]);
            float2 e = make_float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));
            float2 o = make_float2(0.5f * (a.y + b.y), -0.5f * (a.x - b.x));
            float2 w = k < H ? tw[k] : make_float2(-1.f, 0.f);
            float2 t = cmul(w, o);
            S[y * LDH + k] = __floats2half2_rn(e.x + t.x, e.y + t.y);
        }
        __syncwarp();
    }
    __syncthreads();
    for (int k = warp; k < NH; k += NW) {  // columns: N-point complex FFTs
        for (int r = lane; r < N; r += 32)
            buf[__brev(r) >> (32 - LOGN)] = __hmul2(S[r * LDH + k], s2);
        __syncwarp();
        warp_fft(buf, N, LOGN, twh, false, lane);
        for (int r = lane; r < N; r += 32) S[r * LDH + k] = buf[r];
        __syncwarp();
    }
    __syncthreads();
    __half2* zp = z + (size_t)blockIdx.x * N * NH;
    for (int i = tid; i < N * NH; i += NT) zp[i] = S[(i / NH) * LDH + (i % NH)];
}

extern "C" __global__ void __launch_bounds__(NT) irfft2(const __half2* __restrict__ z,
                                                        __half* __restrict__ x) {
    extern __shared__ float2 sm[];
    float2* tw = sm; __half2* twh = reinterpret_cast<__half2*>(tw + H); __half2* scr = twh + H;
    __half2* S = scr + NW * N;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __half2* buf = scr + warp * N;
    twiddles(tw);
    __syncthreads();
    for (int j = tid; j < H; j += NT) twh[j] = __float22half2_rn(tw[j]);
    const __half2* zp = z + (size_t)blockIdx.x * N * NH;
    for (int i = tid; i < N * NH; i += NT) S[(i / NH) * LDH + (i % NH)] = zp[i];
    __syncthreads();
    const __half2 s1 = __float2half2_rn(SC_COL);
    for (int k = warp; k < NH; k += NW) {  // columns: inverse N-point complex FFTs
        for (int r = lane; r < N; r += 32)
            buf[__brev(r) >> (32 - LOGN)] = __hmul2(S[r * LDH + k], s1);
        __syncwarp();
        warp_fft(buf, N, LOGN, twh, true, lane);
        for (int r = lane; r < N; r += 32) S[r * LDH + k] = buf[r];
        __syncwarp();
    }
    __syncthreads();
    __half2* xp = reinterpret_cast<__half2*>(x + (size_t)blockIdx.x * N * N);
    for (int y = warp; y < N; y += NW) {  // rows: complex-to-real via an H-point complex FFT
        for (int k = lane; k < H; k += 32) {
            float2 a = __half22float2(S[y * LDH + k]), b = __half22float2(S[y * LDH + H - k]);
            if (!CUFFT_EDGES && k == 0) { a.y = 0.f; b.y = 0.f; }  // exact: edges' Im dropped
            float2 e = make_float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));  // (H[k] + H*[H-k]) / 2
            float2 d = make_float2(0.5f * (a.x - b.x), 0.5f * (a.y + b.y));  // (H[k] - H*[H-k]) / 2
            float2 w = tw[k]; w.y = -w.y;                                    // e^{+2 pi i k / N}
            float2 o = cmul(w, d);
            // E + i O, times 2 (the complex-to-real split) and the row share of the scale
            buf[__brev(k) >> (32 - LOGH)] = __floats2half2_rn(2.f * SC_ROW * (e.x - o.y),
                                                              2.f * SC_ROW * (e.y + o.x));
        }
        __syncwarp();
        warp_fft(buf, H, LOGH, twh, true, lane);
        for (int n = lane; n < H; n += 32) xp[y * H + n] = buf[n];
        __syncwarp();
    }
}
"""

WARPS = 8  # warps per thread block (one plane per block)
_modules: dict = {}
_kernels: dict = {}


def _Config(n: int, cufft_edges: bool) -> tuple[str, int]:
    """Preprocessor definitions of an N x N build and its dynamic shared memory in bytes."""
    logn = int(math.log2(n))
    if 1 << logn != n or not 32 <= n <= 128:
        raise ValueError(f"unsupported plane size {n} (a power of two from 32 to 128)")
    h, row_bits = n // 2, logn // 2  # SC_ROW = 2^-floor(log2(N) / 2), SC_COL the rest of 1 / N
    ldh = h + 2  # padded row stride of the shared half-spectrum
    defs = {
        "N": n,
        "H": h,
        "NH": h + 1,
        "LDH": ldh,
        "LOGN": logn,
        "LOGH": logn - 1,
        "NW": WARPS,
        "NT": 32 * WARPS,
        "CUFFT_EDGES": int(cufft_edges),
        "SC_ROW": f"{2.0**-row_bits!r}f",
        "SC_COL": f"{2.0 ** -(logn - row_bits)!r}f",
    }
    smem = h * 8 + (h + WARPS * n) * 4 + n * ldh * 4  # twiddles (FP32, FP16), warp buffers, plane
    return "".join(f"#define {k} {v}\n" for k, v in defs.items()), smem


def _Kernel(name: str, n: int, cufft_edges: bool):
    """Compiled kernel ``name`` for N x N planes (cached), its shared memory and block size."""
    key = (name, n, cufft_edges)
    if key not in _kernels:
        import cupy as cp

        defs, smem = _Config(n, cufft_edges)
        if (n, cufft_edges) not in _modules:
            code = _SOURCE.replace("#include <cuda_fp16.h>\n", "#include <cuda_fp16.h>\n" + defs, 1)
            _modules[n, cufft_edges] = cp.RawModule(code=code, options=("--std=c++17",))
        kernel = _modules[n, cufft_edges].get_function(name)
        kernel.max_dynamic_shared_size_bytes = smem
        _kernels[key] = (kernel, smem, 32 * WARPS)
    return _kernels[key]


def RFFT2(x: torch.Tensor, out: torch.Tensor, stream: int) -> None:
    """Forward real 2-D FFT ("ortho") of FP16 planes.

    Parameters
    ----------
    x : torch.Tensor
        ``(B, C, N, N)`` FP16, contiguous, on the GPU.
    out : torch.Tensor
        ``(B, C, N, N/2 + 1, 2)`` FP16 (Re, Im pairs), contiguous: the half-spectrum.
    stream : int
        Raw CUDA stream handle.
    """
    import cupy as cp

    planes = x.shape[0] * x.shape[1]
    kernel, smem, threads = _Kernel("rfft2", x.shape[-1], False)
    with cp.cuda.ExternalStream(stream):
        args = (cp.uint64(x.data_ptr()), cp.uint64(out.data_ptr()))
        kernel((planes,), (threads,), args, shared_mem=smem)


def IRFFT2(z: torch.Tensor, out: torch.Tensor, stream: int, cufft_edges: bool = True) -> None:
    """Inverse real 2-D FFT ("ortho") to FP16 planes.

    Parameters
    ----------
    z : torch.Tensor
        ``(B, C, N, N/2 + 1, 2)`` FP16 (Re, Im pairs), contiguous: the half-spectrum.
    out : torch.Tensor
        ``(B, C, N, N)`` FP16, contiguous.
    stream : int
        Raw CUDA stream handle.
    cufft_edges : bool
        cuFFT's handling of the non-Hermitian edge columns (True) or the exact inverse.
    """
    import cupy as cp

    planes = out.shape[0] * out.shape[1]
    kernel, smem, threads = _Kernel("irfft2", out.shape[-1], cufft_edges)
    with cp.cuda.ExternalStream(stream):
        args = (cp.uint64(z.data_ptr()), cp.uint64(out.data_ptr()))
        kernel((planes,), (threads,), args, shared_mem=smem)
