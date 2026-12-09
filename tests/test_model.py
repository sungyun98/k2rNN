"""Tests of the model package (CPU)."""

import os

import numpy as np
import pytest
import torch

from k2rnn import CONFIGS, InputMapping, K2rNN, LoadModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "examples", "nanorod_cluster_1ps.npz")
S1 = os.path.join(ROOT, "pretrained", "k2rnn_s_starnet_s1.pt")
S4 = os.path.join(ROOT, "pretrained", "k2rnn_s_starnet_s4.pt")


def test_input_mapping():
    data = torch.zeros(1, 1, 512, 512)
    data[0, 0, 256, 256] = 99.0
    data[0, 0, 0, 0] = 1e6  # unmeasured: ignored
    mask = torch.ones(1, 1, 512, 512, dtype=torch.bool)
    mask[0, 0, 0, 0] = False
    rgb, stats = InputMapping(data, mask)
    assert rgb.shape == (1, 3, 512, 512)
    assert torch.isclose(rgb[0, 0, 256, 256], torch.tensor(1.0))  # R = ln(1 + I) / max
    assert torch.isclose(rgb[0, 2, 256, 256], torch.tensor(1.0))  # B = I / max
    assert rgb[0, 1, 0, 0] == 0 and rgb[0, 0, 0, 0] == 0  # G = M; R zero where unmeasured
    assert torch.isclose(stats[0, 0], torch.log10(torch.tensor(99.0)) - 6)


@pytest.mark.parametrize("name", ["k2rnn-s1", "k2rnn-s4"])
def test_shapes(name):
    torch.manual_seed(0)
    model = K2rNN(CONFIGS[name]).eval()
    data = torch.poisson(torch.rand(2, 1, 512, 512) * 3)
    mask = torch.rand(2, 1, 512, 512) > 0.2
    with torch.no_grad():
        out = model(data, mask)
    assert out.shape == (2, 1, 64, 64)
    assert torch.isfinite(out).all() and (out >= 0).all()


@pytest.mark.skipif(not os.path.exists(S1), reason="k2rNN-S S1 weights not found")
def test_example_s1():
    z = np.load(EXAMPLE)
    data = torch.from_numpy(z["pattern"])[None, None]
    mask = torch.from_numpy(z["mask"])[None, None]
    model = LoadModel(S1)
    with torch.no_grad():
        out = model(data, mask)
    # the output carries the measured photon count over the measured pixels
    from k2rnn.physics import Intensity

    n_model = float((Intensity(out) * mask).sum())
    n_data = float((data.clamp(min=0) * mask).sum())  # negative counts (background) excluded
    assert abs(n_model / n_data - 1) < 1e-4
    # recorded on a CPU in FP32, with cuFFT's edge columns as trained (the engine export: 172.586)
    assert abs(float(out.sum()) - 172.586) < 0.5
    # a NaN at an unmeasured pixel is ignored
    data2 = data.clone()
    data2[~mask.bool()] = float("nan")
    with torch.no_grad():
        out2 = model(data2, mask)
    assert torch.equal(out2, out)


@pytest.mark.skipif(not os.path.exists(S4), reason="k2rNN-S S4 weights not found")
def test_example_s4():
    z = np.load(EXAMPLE)
    data = torch.from_numpy(z["pattern"])[None, None]
    mask = torch.from_numpy(z["mask"])[None, None]
    with torch.no_grad():
        out = LoadModel(S4)(data, mask)
    assert abs(float(out.sum()) - 177.868) < 0.5  # CPU, FP32, cuFFT's edge columns (as trained)
