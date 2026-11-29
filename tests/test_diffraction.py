"""Tests of diffraction model V2 and the data sets on a small synthetic source (CPU, and GPU when
available); no external data sets are needed."""

import numpy as np
import pytest
import torch

from k2rnn.data import BuildSet, ReadSet, TrainSeed, TrainStream, ValidationSet
from k2rnn.diffraction import (
    DiffractionModelV2Config,
    EwaldField,
    MakeMasks,
    Simulate,
    UnpackMasks,
)
from k2rnn.physics import CoherenceKernel, FarField

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _Source:
    """A stand-in for `SimulationSource`: 8 characters, 8 densities and 4 masks."""

    def __init__(self, device: str = "cpu"):
        rng = np.random.default_rng(0)
        glyph = np.zeros((8, 28, 28), np.uint8)
        for i in range(8):
            y0, x0 = rng.integers(4, 12, 2)
            glyph[i, y0 : y0 + 12, x0 : x0 + 4] = 255  # a bar
            glyph[i, y0 : y0 + 4, x0 : x0 + 10] = 200  # and a cap
        dens = rng.random((8, 32, 32), dtype=np.float32)
        masks = rng.random((4, 512 * 512)) > 0.1
        self.glyph = torch.from_numpy(glyph).to(device)
        self.dens = torch.from_numpy(dens).to(device)
        self.masks = torch.from_numpy(np.packbits(masks, axis=1, bitorder="little")).to(device)
        self.device = torch.device(device)
        self.split = "test"


def test_unpack_masks():
    m = np.random.default_rng(1).random((3, 512 * 512)) > 0.5
    packed = torch.from_numpy(np.packbits(m, axis=1, bitorder="little"))
    out = UnpackMasks(packed)
    assert out.shape == (3, 1, 512, 512) and out.dtype == torch.bool
    assert np.array_equal(out.reshape(3, -1).numpy(), m)


def test_coherence_kernel():
    k = CoherenceKernel(torch.tensor([3.0, 1e9]).view(-1, 1, 1, 1))
    assert k.shape == (2, 1, 512, 512)
    assert k[0, 0, 0, 0] == 1 and torch.isclose(k[0, 0, 0, 6], torch.exp(torch.tensor(-1.0)))
    assert torch.equal(k[0, 0, 0, 1], k[0, 0, 0, -1])  # symmetric lags
    assert torch.allclose(k[1], torch.ones(1, 512, 512))  # coherent limit


def test_ewald_field_flat():
    """Without curvature and beam-centre error the far field is the FT of the exit wave."""
    s = torch.rand(2, 1, 64, 64)
    phi_max, r = torch.tensor([0.5, 1.5]), torch.tensor([0.01, 0.3])
    z = torch.zeros(2)
    fld, nterm = EwaldField(s, phi_max, r, z, z, torch.zeros(2, 2))
    phi = phi_max.view(-1, 1, 1, 1) * s
    o = torch.exp(torch.complex(-r.view(-1, 1, 1, 1) * phi, phi)) - 1
    assert nterm == 1 and fld.shape == (2, 512, 512)
    assert torch.allclose(fld, FarField(o)[:, 0], atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_simulate_shapes_and_determinism(device):
    src = _Source(device)
    g = torch.Generator(device=device)
    out1 = Simulate(4, src, g=g.manual_seed(7))
    out2 = Simulate(4, src, g=g.manual_seed(7))
    data, mask, target, info = out1
    assert data.shape == (4, 1, 512, 512) and data.dtype == torch.float32
    assert mask.shape == (4, 1, 512, 512) and mask.dtype == torch.bool
    assert target.shape == (4, 1, 64, 64) and target.dtype == torch.float32
    assert torch.isfinite(data).all() and (target >= 0).all()
    assert (data[~mask] == 0).all()
    assert torch.allclose(target.amax(dim=(1, 2, 3)), info["phi_max"])  # phi = phi_max s, max s = 1
    assert info["delta"].shape == (4, 2) and info["delta"].abs().max() <= 2
    for k, v in info.items():
        assert v.shape[0] == 4, k
        assert torch.equal(v, out2[3][k]), k
    for a, b in zip(out1[:3], out2[:3], strict=True):
        assert torch.equal(a, b)
    other = Simulate(4, src, g=g.manual_seed(8))
    assert not torch.equal(data, other[0])


def test_masks_switches():
    src = _Source()
    beam = torch.full((2, 2), 256.0)
    cfg = DiffractionModelV2Config(p_mask=0.0, p_beamstop=0.0, p_gaps=0.0)
    m, info = MakeMasks(2, beam, cfg, src, torch.Generator().manual_seed(0))
    assert m.all() and (info["n_bands"] == 0).all()
    cfg = DiffractionModelV2Config(p_mask=0.0, p_gaps=0.0)
    m, info = MakeMasks(2, beam, cfg, src, torch.Generator().manual_seed(0))
    assert not m[:, 0, 256, 256].any()  # the beamstop covers the beam centre
    assert (info["bs_hy"] >= 5).all()


def test_train_stream():
    src = _Source()
    assert TrainSeed(3, rank=2, start_step=10) == 3 + 10 + 2 * 7919
    a = TrainStream(seed=1, src=src)
    b = TrainStream(seed=0, rank=0, start_step=1, src=src)  # same generator seed
    da, ma, ta = a.Sample(2)
    db, mb, tb = b.Sample(2)
    assert torch.equal(da, db) and torch.equal(ma, mb) and torch.equal(ta, tb)
    assert set(a.last_info) == set(b.last_info)
    state = a.generator.get_state()
    nxt = a.Sample(2)[0]
    a.generator.set_state(state)
    assert torch.equal(a.Sample(2)[0], nxt)  # resuming continues the stream


def test_build_and_read_set(tmp_path):
    src = _Source()
    path = str(tmp_path / "set.h5")
    BuildSet(path, "test", 3, seed=11, src=src)
    x, m, t, info = ReadSet(path, draws=True)
    assert x.shape == (3, 1, 512, 512) and m.dtype == torch.bool and t.shape == (3, 1, 64, 64)
    assert info["delta"].shape == (3, 2) and info["phi_max"].dtype == torch.float64
    ref = Simulate(3, src, g=torch.Generator().manual_seed(11))
    assert torch.equal(x, ref[0]) and torch.equal(m, ref[1]) and torch.equal(t, ref[2])
    v = ValidationSet(path, device="cpu", n=2)
    batches = list(v.Batches(1))
    assert len(v) == 2 and len(batches) == 2 and torch.equal(batches[1][2], t[1:2])
