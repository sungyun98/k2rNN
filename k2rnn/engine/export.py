"""Export of k2rNN and k2rNN-S to one ONNX graph without FFTs or complex tensors.

TensorRT has neither FFTs nor complex tensors, so every Fourier transform of the model is written
as the exact matrix of its separable 1-D map (the torch operation applied to an identity matrix,
with the shifts and rolls folded in), applied to (real, imaginary) pairs of real tensors:

- `MatrixSpectralBranch`: the spectral branch of an FFC block (rFFT, 1 x 1 mixing, inverse rFFT,
  "ortho" scaling) on the 128 x 128 period;
- the physics: the field-to-period transform with the first k-space mixer (`FieldToPeriod`), the
  k-space mixers of the r-space FFC refiner (`KSpaceMixer`) and the output scaling
  (`MatchScale`, the 512 x 512 far field of the 64 x 64 window from a 512 x 64 matrix per axis).

The physics carries the measured amplitudes, whose high-q values lie orders of magnitude below
the low-q ones; its ONNX nodes are named ``physics/...`` and are kept in FP32 in the engine. The
nodes of each spectral branch are named ``spectral/<k>/...``; the engine builder replaces each
branch by one plugin node with hand-written FFT kernels (`k2rnn.engine.build`).

``EngineExport(model)(data, mask)`` equals ``model(data, mask)`` in FP32 (`CheckExport`).
"""

from __future__ import annotations

import copy
import re

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..model import FFCBlock, K2rNN, SampledData
from ..physics import GRID, KGRID, OBJ

__all__ = ["CheckExport", "EngineExport", "ExportOnnx", "MatrixSpectralBranch"]

PHYSICS = "physics"  # name prefix of the physics nodes (FP32 in the engine)
SPECTRAL = "spectral"  # name prefix of the spectral-branch nodes


# ---- transforms as matrices ------------------------------------------------------------------
def _OpMatrix(fn, n: int, dtype: torch.dtype = torch.complex128) -> Tensor:
    """Matrix M of a linear 1-D map along dim 0 (``fn(x) = M @ x`` for every n-vector x)."""
    return fn(torch.eye(n, dtype=dtype))


def _MatMulLeft(mr: Tensor, mi: Tensor, xr: Tensor, xi: Tensor | None) -> tuple[Tensor, Tensor]:
    """``(mr + i mi) @ (xr + i xi)`` along dim -2 (``xi`` None: a real x)."""
    if xi is None:
        return mr @ xr, mi @ xr
    return mr @ xr - mi @ xi, mr @ xi + mi @ xr


def _MatMulRight(xr: Tensor, xi: Tensor | None, mr: Tensor, mi: Tensor) -> tuple[Tensor, Tensor]:
    """``(xr + i xi) @ (mr + i mi)^T`` along dim -1 (``xi`` None: a real x)."""
    if xi is None:
        return xr @ mr.T, xr @ mi.T
    return xr @ mr.T - xi @ mi.T, xr @ mi.T + xi @ mr.T


class _Separable2D(nn.Module):
    """Separable complex 2-D map ``y = A x B^T`` (A along dim -2, B along dim -1) as real
    matrix products (FP32 buffers)."""

    def __init__(self, a: Tensor, b: Tensor | None = None):
        super().__init__()
        b = a if b is None else b
        for k, v in (("ar", a.real), ("ai", a.imag), ("br", b.real), ("bi", b.imag)):
            self.register_buffer(k, v.float().contiguous(), persistent=False)

    def forward(self, xr: Tensor, xi: Tensor | None = None) -> tuple[Tensor, Tensor]:
        yr, yi = _MatMulRight(xr, xi, self.br, self.bi)
        return _MatMulLeft(self.ar, self.ai, yr, yi)


def _CenteredFFTMatrix() -> Tensor:
    """1-D map of the k-space mixers: roll by half the period, FFT, fftshift (128 x 128)."""
    h = KGRID // 2
    return _OpMatrix(
        lambda e: torch.fft.fftshift(torch.fft.fft(torch.roll(e, h, 0), dim=0), dim=0), KGRID
    )


def _CenteredIFFTMatrix() -> Tensor:
    """1-D map back to the period: ifftshift, inverse FFT, roll back (128 x 128)."""
    h = KGRID // 2
    return _OpMatrix(
        lambda e: torch.roll(torch.fft.ifft(torch.fft.ifftshift(e, dim=0), dim=0), -h, 0), KGRID
    )


# ---- spectral branch -------------------------------------------------------------------------
class MatrixSpectralBranch(nn.Module):
    """`k2rnn.model.SpectralBranch` with its rFFT and inverse rFFT as matrix products.

    Parameters
    ----------
    mix : torch.nn.Module
        The 1 x 1 mixing of the branch (``SpectralBranch.mix``), shared, not copied.
    n : int
        Size of the square map (128: the period).
    cufft_edges : bool
        Reproduce cuFFT's inverse rFFT at the two edge columns (see Notes). True for the
        trained models, which were trained with cuFFT.

    Notes
    -----
    After the mixing, the half-spectrum is not Hermitian in its kx = 0 and kx = n/2 columns,
    where the inverse real FFT is implementation-defined. pocketfft (CPU) drops the
    non-Hermitian part. cuFFT, for batched 128 x 128 transforms, transforms the two real edge
    columns as one complex column, so the imaginary part of each edge column (after the inverse
    transform along y) leaks into the other column's x pattern:
    ``irfft2_cuFFT = irfft2_exact - [Im g_0(y) (-1)^x + Im g_{n/2}(y)] / sqrt(n)``, with g the
    columns after the inverse transform along y. This holds at n = 128 (not at n = 64, where
    cuFFT is exact); ``cufft_edges`` reproduces it.
    """

    def __init__(self, mix: nn.Module, n: int = KGRID, cufft_edges: bool = True):
        super().__init__()
        self.mix, self.n, self.cufft_edges = mix, n, cufft_edges
        h = n // 2 + 1
        self.register_buffer("alt", ((-1.0) ** torch.arange(n)).float(), persistent=False)
        f = _OpMatrix(lambda e: torch.fft.fft(e, dim=0, norm="ortho"), n)  # along y (full)
        r = _OpMatrix(lambda e: torch.fft.rfft(e.real, dim=0, norm="ortho"), n, torch.float64)
        self.fwd = _Separable2D(f, r)  # (h, n) real-to-complex along x
        g = _OpMatrix(lambda e: torch.fft.ifft(e, dim=0, norm="ortho"), n)  # inverse along y
        self.register_buffer("gr", g.real.float().contiguous(), persistent=False)
        self.register_buffer("gi", g.imag.float().contiguous(), persistent=False)
        # complex-to-real along x: real-linear in the (Re, Im) parts of the h samples
        eye = torch.eye(h, dtype=torch.complex128)
        cr = torch.fft.irfft(eye, n=n, dim=-1, norm="ortho")  # (h, n): real basis
        ci = torch.fft.irfft(1j * eye, n=n, dim=-1, norm="ortho")  # imaginary basis
        self.register_buffer("cr", cr.float().contiguous(), persistent=False)
        self.register_buffer("ci", ci.float().contiguous(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        zr, zi = self.fwd(x)
        zr, zi = self.mix(torch.cat([zr, zi], 1)).chunk(2, 1)
        zr, zi = _MatMulLeft(self.gr, self.gi, zr, zi)
        y = zr @ self.cr + zi @ self.ci
        if self.cufft_edges:
            y = y - (zi[..., :, :1] * self.alt + zi[..., :, -1:]) / self.n**0.5
        return y


# ---- physics (FP32 in the engine) ------------------------------------------------------------
class _PhysicsPeriod(nn.Module):
    """`k2rnn.model.FieldToPeriod` on (real, imaginary) pairs."""

    def __init__(self):
        super().__init__()
        self.inv = _Separable2D(_CenteredIFFTMatrix())

    def forward(
        self, out: Tensor, gamma: Tensor, dc: Tensor, mc: Tensor, sdc: Tensor
    ) -> tuple[Tensor, Tensor]:
        c1 = torch.sqrt(
            (dc * mc).sum(dim=(-2, -1), keepdim=True)
            / mc.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
        )
        amp = c1 * torch.exp(out[:, 2:3].clamp(-12, 8))
        gamma = gamma * mc
        amp = (amp + gamma * sdc) / (1 + gamma)
        pr, pi = out[:, 0:1], out[:, 1:2]
        k = amp / torch.sqrt(pr * pr + pi * pi).clamp(min=1e-6)
        return self.inv(pr * k, pi * k)


class _PhysicsMixer(nn.Module):
    """`k2rnn.model.KSpaceMixer` on (real, imaginary) pairs (its Pixel MLP shared)."""

    def __init__(self, mixer: nn.Module):
        super().__init__()
        self.pixel_mlp = mixer.pixel_mlp
        self.register_buffer("radius", mixer.radius, persistent=False)
        self.fwd = _Separable2D(_CenteredFFTMatrix())
        self.inv = _Separable2D(_CenteredIFFTMatrix())

    def forward(self, y: Tensor, mc: Tensor, sdc: Tensor, log_counts: Tensor) -> Tensor:
        fr, fi = self.fwd(y)
        a = torch.sqrt(fr * fr + fi * fi)
        gamma = self.pixel_mlp(log_counts, self.radius) * mc
        g = (a + gamma * sdc) / (1 + gamma) / a.clamp(min=1e-8)
        ur, ui = self.inv(fr * g, fi * g)
        return torch.cat([ur, ui], 1)


class _PhysicsScale(nn.Module):
    """`k2rnn.physics.MatchScale` of the 64 x 64 window (its 512 x 512 far field from a
    512 x 64 matrix per axis)."""

    def __init__(self, w: int = OBJ):
        super().__init__()
        p = (GRID - w) // 2

        def FarField1D(e: Tensor) -> Tensor:
            return torch.fft.fftshift(torch.fft.fft(F.pad(e, (0, 0, p, p)), dim=0), dim=0)

        self.ff = _Separable2D(_OpMatrix(FarField1D, w))

    def forward(self, x: Tensor, data: Tensor, mask: Tensor) -> Tensor:
        num = (data.clamp(min=0) * mask).sum(dim=(-2, -1), keepdim=True)
        fr, fi = self.ff(x)
        den = ((fr * fr + fi * fi) * mask).sum(dim=(-2, -1), keepdim=True).clamp(min=1e-30)
        return x * torch.sqrt(num / den)


# ---- the whole model -------------------------------------------------------------------------
class EngineExport(nn.Module):
    """A k2rNN or k2rNN-S model as one graph without FFTs or complex tensors.

    Parameters
    ----------
    model : K2rNN
        The model (copied; the copy's spectral branches are replaced by `MatrixSpectralBranch`).
    cufft_edges : bool
        Passed to `MatrixSpectralBranch` (True: the semantics of the trained models).

    Notes
    -----
    Call with ``(data, mask)``, both float ``(N, 1, 512, 512)``, the mask as 0/1. The output is
    that of ``model(data, mask)`` (the central 64 x 64 window). On CPU tensors (as for the ONNX
    export) everything runs in FP32; on CUDA tensors the backbone and the k-space ViT run in the
    BF16 autocast of `K2rNN` (`CheckExport` disables it). The physics modules are the attributes
    ``phys_*``.
    """

    def __init__(self, model: K2rNN, cufft_edges: bool = True):
        super().__init__()
        model = copy.deepcopy(model).float().eval()
        for mod in model.refiner.stages.modules():
            if isinstance(mod, FFCBlock):
                mod.spectral = MatrixSpectralBranch(mod.spectral.mix, KGRID, cufft_edges)
        self.model = model
        self.phys_period = _PhysicsPeriod()
        self.phys_mixers = nn.ModuleList([_PhysicsMixer(m) for m in model.refiner.mixers])
        self.phys_scale = _PhysicsScale(OBJ)

    def forward(self, data: Tensor, mask: Tensor) -> Tensor:
        m, ref = self.model, self.model.refiner
        out, gamma = m.KSpaceField(data, mask)
        dc, mc = SampledData(data, mask)
        sdc, log_counts = torch.sqrt(dc), torch.log1p(dc) * mc / 10
        xr, xi = self.phys_period(out, gamma, dc, mc, sdc)
        c2 = xr.flatten(1).abs().amax(dim=1).clamp(min=1e-12).view(-1, 1, 1, 1)
        y = xr
        h = ref.inp(torch.cat([xr, xi, torch.sqrt(xr * xr + xi * xi)], 1) / c2)
        for k, stage in enumerate(ref.stages):
            h = stage(h)
            y = y + c2 * ref.to_image[k](h)
            if k < len(self.phys_mixers):
                u = self.phys_mixers[k](y, mc, sdc, log_counts)
                h = h + ref.mixer_proj[k](u / c2)
        s = KGRID // 2 - OBJ // 2
        return self.phys_scale(F.relu(y[..., s : s + OBJ, s : s + OBJ]), data, mask)


def _Namespace(node) -> str:
    """Module path of an ONNX node exported by the dynamo exporter (node metadata)."""
    return next((p.value for p in node.metadata_props if p.key == "namespace"), "")


def ExportOnnx(model: K2rNN, path: str, max_batch: int = 64) -> dict[str, int]:
    """Export a model as an FP32 ONNX graph with a dynamic batch size.

    The graph has the inputs ``data`` and ``mask`` (float ``(N, 1, 512, 512)``, the mask as 0/1)
    and the output ``image`` ``(N, 1, 64, 64)``. Nodes of the physics are renamed
    ``physics/<name>``, nodes of the k-th spectral branch ``spectral/<k>/<name>``.

    Parameters
    ----------
    model : K2rNN
        The model (any device; exported on the CPU).
    path : str
        Output ONNX file (weights embedded).
    max_batch : int
        Largest batch size of the dynamic batch dimension.

    Returns
    -------
    dict of str to int
        Number of physics nodes, spectral branches and spectral-branch nodes.
    """
    import onnx

    ex = EngineExport(model.cpu()).eval()
    g = torch.Generator().manual_seed(0)
    data = torch.rand(2, 1, GRID, GRID, generator=g) * 10
    mask = (torch.rand(2, 1, GRID, GRID, generator=g) > 0.1).float()
    batch = torch.export.Dim("batch", min=1, max=max_batch)
    with torch.no_grad():
        torch.onnx.export(
            ex,
            (data, mask),
            path,
            input_names=["data", "mask"],
            output_names=["image"],
            dynamo=True,
            dynamic_shapes={"data": {0: batch}, "mask": {0: batch}},
            external_data=False,
        )
    graph = onnx.load(path)
    branches: dict[str, int] = {}
    count = {"physics_nodes": 0, "spectral_nodes": 0}
    for n in graph.graph.node:
        ns = _Namespace(n)
        branch = re.search(r"^(.*?: [\w.]*MatrixSpectralBranch)", ns)
        if re.search(r"/phys_\w+", ns):
            n.name = f"{PHYSICS}/{n.name}"
            count["physics_nodes"] += 1
        elif branch:
            k = branches.setdefault(branch.group(1), len(branches))
            n.name = f"{SPECTRAL}/{k}/{n.name}"
            count["spectral_nodes"] += 1
    onnx.save(graph, path)
    return {**count, "spectral_branches": len(branches)}


@torch.no_grad()
def CheckExport(
    model: K2rNN, data: Tensor, mask: Tensor, device: str | torch.device = "cuda"
) -> dict[str, float]:
    """Compare `EngineExport` with the model in FP32 (autocast and TF32 off).

    The export reproduces cuFFT's inverse rFFT (``cufft_edges=True``), as the model does on a CUDA
    device and, since k2rnn 1.0.1, also on the CPU (`k2rnn.model.SpectralBranch`).

    Returns
    -------
    dict of str to float
        ``max_abs`` (largest absolute difference), ``ref_max`` (largest output value) and
        ``rel`` (their ratio).
    """
    dev = torch.device(device)
    model = copy.deepcopy(model).float().eval().to(dev).SetPrecision(False)
    data, mask = data.to(dev).float(), mask.to(dev)
    ex = EngineExport(model, cufft_edges=True).to(dev)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        ref = model(data, mask.bool())
        out = ex(data, mask.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    diff = (out - ref).abs().max()
    top = ref.abs().max()
    return {"max_abs": float(diff), "ref_max": float(top), "rel": float(diff / top.clamp(1e-30))}
