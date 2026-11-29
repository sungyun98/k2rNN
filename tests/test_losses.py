"""Tests of the training loss (CPU)."""

import torch

from k2rnn import CONFIGS, K2rNN
from k2rnn.losses import WEIGHTS, InitialImage, TrainingLoss
from k2rnn.model import FieldToPeriod


def test_training_loss():
    torch.manual_seed(0)
    model = K2rNN(CONFIGS["k2rnn-s1"]).train()
    data = torch.poisson(torch.rand(2, 1, 512, 512) * 3)
    mask = torch.rand(2, 1, 512, 512) > 0.2
    target = torch.rand(2, 1, 64, 64)
    loss, logs = TrainingLoss(model, data * mask, mask, target)
    assert set(logs) == set(WEIGHTS)
    assert abs(float(loss) - sum(WEIGHTS[k] * v for k, v in logs.items())) < 1e-5
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_initial_image_matches_readout():
    torch.manual_seed(1)
    model = K2rNN(CONFIGS["k2rnn-s1"]).eval()
    data = torch.poisson(torch.rand(1, 1, 512, 512) * 3)
    mask = torch.rand(1, 1, 512, 512) > 0.2
    with torch.no_grad():
        out, gamma = model.KSpaceField(data, mask)
        a = InitialImage(out, gamma, data, mask)
        b = K2rNN.Readout(FieldToPeriod(out, gamma, data, mask).real, data, mask)
    assert torch.allclose(a, b, rtol=1e-5, atol=1e-7)
