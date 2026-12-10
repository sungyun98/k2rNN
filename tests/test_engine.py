"""Tests of the optimized FP16 engines (`k2rnn.engine`).

The export tests run on the CPU; the kernel tests need a CUDA GPU with CuPy and Triton; the engine
tests need TensorRT and an engine built with ``scripts/build_engine.py`` in ``engines/``.
"""

import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from k2rnn import CONFIGS, K2rNN, LoadModel
from k2rnn.engine import CheckExport, MatrixSpectralBranch
from k2rnn.model import SpectralBranch
from k2rnn.physics import Intensity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "examples", "nanorod_cluster_1ps.npz")
S1 = os.path.join(ROOT, "pretrained", "k2rnn_s_starnet_s1.pt")
S1_ENGINE = os.path.join(ROOT, "engines", "k2rnn_s_starnet_s1_fp16_ada.plan")

HAS_GPU = torch.cuda.is_available()
HAS_KERNELS = HAS_GPU and all(importlib.util.find_spec(m) for m in ("cupy", "triton"))
HAS_TRT = HAS_KERNELS and importlib.util.find_spec("tensorrt") is not None


def _Relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max())


def test_matrix_spectral_branch():
    torch.manual_seed(0)
    branch = SpectralBranch(8).eval()
    x = torch.randn(2, 8, 128, 128)
    with torch.no_grad():
        ref = branch(x)  # on the CPU with cuFFT's edge columns, as trained
        out = MatrixSpectralBranch(branch.mix, 128, cufft_edges=True)(x)
        z = torch.fft.rfft2(x, norm="ortho")  # the exact inverse rFFT (pocketfft)
        re, im = branch.mix(torch.cat([z.real, z.imag], 1)).chunk(2, 1)
        exact = torch.fft.irfft2(torch.complex(re, im), s=(128, 128), norm="ortho")
        out_exact = MatrixSpectralBranch(branch.mix, 128, cufft_edges=False)(x)
    assert _Relative(out, ref) < 1e-5
    assert _Relative(out_exact, exact) < 1e-5


def test_export_cpu():
    torch.manual_seed(0)
    model = K2rNN(CONFIGS["k2rnn-s1"]).eval()
    data = torch.poisson(torch.rand(2, 1, 512, 512) * 3)
    mask = torch.rand(2, 1, 512, 512) > 0.2
    assert CheckExport(model, data * mask, mask, "cpu")["rel"] < 1e-4


@pytest.mark.skipif(not os.path.exists(S1), reason="k2rNN-S S1 weights not found")
def test_export_cpu_trained():
    """With trained weights the edge columns matter (a random model hides them)."""
    z = np.load(EXAMPLE)
    data = torch.from_numpy(z["pattern"])[None, None]
    mask = torch.from_numpy(z["mask"])[None, None]
    assert CheckExport(LoadModel(S1), data, mask, "cpu")["rel"] < 1e-4


@pytest.mark.skipif(not HAS_KERNELS, reason="needs a CUDA GPU, CuPy and Triton")
@pytest.mark.parametrize("channels", [32, 96])
def test_spectral_kernels(channels):
    from k2rnn.engine.kernels import Reference, SpectralBranch

    g = torch.Generator().manual_seed(0)
    c2 = 2 * channels
    w1, w2 = (torch.randn(c2, c2, generator=g) / c2**0.5 for _ in range(2))
    b1, b2 = (torch.randn(c2, generator=g) * 0.1 for _ in range(2))
    x = torch.randn(3, channels, 128, 128, generator=g).cuda().half()
    w1, w2, b1, b2 = w1.cuda().half(), w2.cuda().half(), b1.cuda(), b2.cuda()
    out = torch.empty_like(x)
    SpectralBranch(x, w1, b1, w2, b2, out, torch.cuda.current_stream().cuda_stream)
    ref = Reference(x, w1, b1, w2, b2)  # cuFFT in FP32: the trained models' edge columns
    assert _Relative(out, ref) < 5e-3


@pytest.mark.skipif(not HAS_TRT, reason="needs TensorRT, CuPy, Triton and a CUDA GPU")
@pytest.mark.skipif(not os.path.exists(S1_ENGINE), reason="k2rNN-S S1 engine not built")
def test_engine_s1():
    from k2rnn.engine import EngineModel

    z = np.load(EXAMPLE)
    data = torch.from_numpy(z["pattern"])[None, None].cuda()
    mask = torch.from_numpy(z["mask"])[None, None].cuda()
    engine = EngineModel(S1_ENGINE)
    out = engine(data, mask)
    assert out.shape == (1, 1, 64, 64) and out.dtype == torch.float32
    assert torch.isfinite(out).all() and (out >= 0).all()
    assert torch.equal(engine(data, mask), out)  # graph replay: the same values
    assert torch.equal(engine(data.repeat(3, 1, 1, 1), mask.repeat(3, 1, 1, 1))[1:2], out)
    # the physics in FP32: the far field carries the measured photon count
    n_model = float((Intensity(out.double()) * mask).sum())
    n_data = float((data.clamp(min=0) * mask).sum())
    assert abs(n_model / n_data - 1) < 1e-4
    with torch.no_grad():
        ref = LoadModel(S1, "cuda")(data, mask)  # BF16 autocast
    assert float((out - ref).norm() / ref.norm()) < 0.05  # FP16 engine vs BF16 model


@pytest.mark.skipif(not HAS_TRT, reason="needs TensorRT, CuPy, Triton and a CUDA GPU")
@pytest.mark.skipif(not os.path.exists(S1_ENGINE), reason="k2rNN-S S1 engine not built")
@pytest.mark.parametrize("graph", [False, True])
def test_engine_exit_unused(graph):
    """An engine loaded and never called: the interpreter exits cleanly (TensorRT 11.4 crashed
    when an engine with the Python plugin was freed after a context that had never run)."""
    code = f"from k2rnn.engine import EngineModel; e = EngineModel({S1_ENGINE!r}, graph={graph})"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]))
    cmd = [sys.executable, "-B", "-c", code]
    r = subprocess.run(cmd, env=env, capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode(errors="replace")[-2000:]
