"""Tests of the evaluation metrics (CPU)."""

import math

import numpy as np
import pytest
import torch

from k2rnn.metrics import (
    PSNR,
    SSIM,
    Align,
    DataConsistency,
    DevianceShells,
    ExpectedCounts,
    FitPartialCoherence,
    LeastSquaresScale,
    MedianCI,
    ModelIntensity,
    PixelRFactor,
    RFactorShells,
)
from k2rnn.physics import Intensity


def _Object(seed: int = 0) -> torch.Tensor:
    """A smooth non-negative object of about 24 x 24 pixels in the 64 x 64 window."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(1, 1, 64, 64)
    x[..., 20:44, 22:42] = torch.rand(1, 1, 24, 20, generator=g) + 0.5
    k = torch.ones(1, 1, 3, 3) / 9
    return torch.nn.functional.conv2d(x, k, padding=1)


def _Pattern(x: torch.Tensor, photons: float = 1e6) -> tuple[torch.Tensor, torch.Tensor]:
    """Noise-free pattern of ``photons`` counts and a mask with a central beamstop."""
    i = Intensity(x)
    i = i * (photons / i.sum())
    mask = torch.ones_like(i, dtype=torch.bool)
    mask[..., 248:264, 248:264] = False
    return i * mask, mask


def test_psnr_ssim():
    t = _Object()
    assert math.isinf(float(PSNR(t, t)))
    assert torch.allclose(SSIM(t, t), torch.ones(1))
    out = t + 0.01 * t.amax()
    assert torch.isclose(PSNR(out, t), torch.tensor(40.0), atol=1e-4)  # RMSE = 1% of the maximum
    assert float(SSIM(out + 0.05 * torch.randn_like(t), t)) < 1


def test_least_squares_scale_and_align():
    t = _Object()
    assert torch.allclose(LeastSquaresScale(3 * t, t), t, atol=1e-6)
    twin = torch.rot90(t, 2, dims=(-2, -1))  # the twin image
    moved = torch.roll(twin, (5, -7), dims=(-2, -1))
    assert torch.equal(Align(moved, t), t)


def test_expected_counts_leave_one_out():
    data = torch.full((1, 1, 32, 32), 4.0)
    data[0, 0, 10, 10] = 100.0  # the pixel itself is left out
    mask = torch.ones_like(data, dtype=torch.bool)
    e = ExpectedCounts(data, mask)
    assert torch.isclose(e[0, 0, 10, 10], torch.tensor(4.0))
    assert torch.isclose(e[0, 0, 10, 11], torch.tensor((23 * 4 + 100) / 24))
    mask[0, 0, 0:3, 0:3] = False  # unmeasured pixels are left out of the mean
    assert torch.isclose(ExpectedCounts(data, mask)[0, 0, 1, 1], torch.tensor(4.0))


def test_model_intensity_total():
    x = _Object()
    data, mask = _Pattern(x)
    bg = torch.full_like(data, 0.1)
    for sigma, b in ((None, None), (torch.tensor([50.0]), None), (torch.tensor([50.0]), bg)):
        lam = ModelIntensity(17 * x, data, mask, sigma, b)
        assert torch.isclose((lam * mask).sum(), data.sum(), rtol=1e-5)


def test_perfect_model_scores_zero():
    x = _Object()
    data, mask = _Pattern(x)
    lam = ModelIntensity(x, data, mask)
    assert torch.nanmean(RFactorShells(lam, data, mask)).abs() < 1e-3
    assert torch.nanmean(DevianceShells(lam, data, mask)).abs() < 1e-3
    pix = PixelRFactor(x, data, mask)
    assert float(pix.nan_to_num(0).max()) < 1e-3
    assert torch.isnan(pix[~mask]).all() and torch.isnan(pix[data <= 0.5]).all()


def test_shells_need_twenty_pixels():
    x = _Object()
    data, mask = _Pattern(x)
    mask[..., :, :] = False
    mask[..., 256, 256:300] = True  # 44 pixels on a line: 5 or 6 per shell
    lam = ModelIntensity(x, data, mask)
    assert torch.isnan(DevianceShells(lam, data, mask)).all()
    assert torch.isnan(RFactorShells(lam, data, mask)).all()


@pytest.mark.parametrize("sigma", [0.0, 40.0])
def test_fit_partial_coherence(sigma):
    x = _Object()
    data, mask = _Pattern(x)
    if sigma > 0:  # the partially coherent pattern of the same total
        data = ModelIntensity(x, data, mask, torch.tensor([sigma]), dtype=torch.float64).float()
        data = data * mask
    fit = FitPartialCoherence(x, data, mask)
    if sigma == 0:
        assert float(fit) == 0
    else:
        assert abs(float(fit) / sigma - 1) < 0.05
    res = DataConsistency(x, data, mask)
    assert float(res["d_q"]) < 0.01 and float(res["rf_q"]) < 0.01
    coherent = DataConsistency(x, data, mask, fit_coherence=False)
    assert float(coherent["sigma"]) == 0
    if sigma > 0:
        assert float(coherent["d_q"]) > float(res["d_q"])


def test_poisson_counts_deviance_near_one():
    x = _Object()
    data, mask = _Pattern(x, photons=1e7)
    torch.manual_seed(0)
    counts = torch.poisson(data) * mask
    lam = ModelIntensity(x, counts, mask)
    dev = DevianceShells(lam, counts, mask)
    # the first shells hold many photons per pixel: the deviance per pixel is about 1
    assert abs(float(dev[0, 1:4].mean()) - 1) < 0.15


def test_median_ci():
    v = np.arange(101, dtype=float)
    med, lo, hi = MedianCI(np.append(v, np.nan))
    assert med == 50 and lo < 50 < hi
    assert MedianCI(np.array([np.nan]))[0] != MedianCI(np.array([np.nan]))[0]  # NaN
