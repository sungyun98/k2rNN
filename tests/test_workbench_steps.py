"""Tests of the CDI Workbench processing helpers on synthetic data (no beamtime data, CPU only)."""

import importlib
import importlib.util
import os

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DETECTORS = os.path.join(ROOT, "workbench", "detectors")


def _detector(version: str):
    path = os.path.join(DETECTORS, f"jf4m_palxfel_{version}.py")
    spec = importlib.util.spec_from_file_location(f"det_{version}", path)
    det = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(det)
    return det


# ---- detector codes --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "version, shape", [("v1", (2129, 2129)), ("v2", (2129, 2129)), ("v3", (2204, 2120))]
)
def test_detector_assembly(version, shape):
    det = _detector(version)
    mods = np.ones((8, 512, 1024), np.float32)
    mods[3, 100, 100] = det.DAQ_FLAG
    frame = det.assemble(mods)
    assert frame.shape == shape and frame.dtype == np.float32
    valid = det.module_valid()
    # every valid pixel of every module lands in the frame once; the flagged one is NaN
    assert np.isfinite(frame).sum() == 8 * valid.sum() - 1
    # the module map of the 2 x 2 crop: 512 x 512 bins, modules 0-7 and gaps (-1)
    mm = det.crop_module_map(2)
    assert mm.shape == (512, 512) and set(np.unique(mm)) <= set(range(-1, 8))
    # the crop puts a centre at bin 256 of the binned crop (to half a pixel)
    r0, c0, w = det.crop_for_centre(1063.5, 1071.5, w=1024, binning=2)
    assert w == 1024
    assert abs(r0 + 2 * 256 + 0.5 - 1063.5) <= 0.5 and abs(c0 + 2 * 256 + 0.5 - 1071.5) <= 0.5


def test_detector_names_complete():
    names = {
        "CHIPS",
        "DAQ_FLAG",
        "CROP",
        "module_valid",
        "assemble",
        "crop_for_centre",
        "crop_module_map",
        "run_dir",
        "positions",
        "chip_file",
        "shot_keys",
        "pulse_id",
        "read_shot",
    }
    for v in ("v1", "v2", "v3"):
        assert names <= set(dir(_detector(v))), v


# ---- histogram helpers -----------------------------------------------------------------------
def test_peak_and_first_photon_peak():
    from workbench.lib.hist import first_photon_peak, peak

    rng = np.random.default_rng(0)
    sigma0, gain = 0.3, 9.0
    zero = rng.normal(0, sigma0, 400_000)
    one = rng.normal(gain, sigma0, 20_000)
    two = rng.normal(2 * gain, sigma0, 2_000)
    v = np.concatenate([zero, one, two])
    edges = np.arange(-2, 2, sigma0 / 4)
    h, _ = np.histogram(v, edges)
    pos, width = peak(0.5 * (edges[1:] + edges[:-1]), h.astype(float), -1, 1)
    assert abs(pos) < 0.02 and abs(width - sigma0) < 0.03
    assert abs(first_photon_peak(v, sigma0) - gain) < 0.05
    assert np.isnan(first_photon_peak(zero, sigma0))  # no photon peak: NaN


# ---- real-space helpers ----------------------------------------------------------------------
def test_mincut_joins_split_object():
    from workbench.lib.realspace import main_region, mincut_roll, resample_binning

    x = np.zeros((1, 64, 64), np.float32)
    x[0, 20:30, 10:22] = 1.0
    split = np.roll(x, (25, 30), (1, 2))  # wraps across both window edges
    rolled, shifts = mincut_roll(split)
    assert shifts.shape == (1, 2)
    r = rolled[0]
    rows, cols = np.nonzero(r)
    # joined: one contiguous block, away from the edges
    assert rows.max() - rows.min() == 9 and cols.max() - cols.min() == 11
    assert rows.min() > 0 and cols.min() > 0 and rows.max() < 63 and cols.max() < 63
    m = main_region(rolled)
    assert m.shape == (1, 64, 64) and m[0, rows.min(), cols.min()]
    np.testing.assert_allclose(resample_binning(r, 2, 2), r)


# ---- background templates (step 5) -----------------------------------------------------------
def test_background_window_flags_hits():
    from workbench.lib.background_gpu import Window
    from workbench.steps.hits import left_threshold, ring_map

    rng = np.random.default_rng(1)
    n = 128
    yy, xx = np.mgrid[:n, :n]
    bg = 2.0 * np.exp(-((yy - n / 2) ** 2 + (xx - n / 2) ** 2) / 2000) + 0.2
    shots = rng.poisson(bg, (60, n, n)).astype(np.float32)
    hit = np.zeros((n, n))
    hit[(np.abs(yy - n / 2) < 20) & (np.abs(xx - n / 2) < 3)] = 3.0  # a streak
    shots[-5:] += rng.poisson(hit, (5, n, n)).astype(np.float32)
    mask = np.ones_like(shots, bool)
    ring = ring_map((n / 2, n / 2), n=n, width=8, rmax=n // 2)
    w = Window(shots, mask, ring, device="cpu", c0=10.0)
    pool = np.zeros(60, bool)
    pool[:40] = True
    t, d, c0 = w.stats(pool)
    assert t.shape == (n, n) and c0 == 10.0
    np.testing.assert_allclose(t.numpy().mean(), bg.mean(), rtol=0.05)
    assert d[-5:].min() > d[:55].max()  # the hits stand out
    th = left_threshold(d, log=True)
    assert (d[-5:] > th).all()


def _geo(n):
    yy, xx = np.mgrid[:n, :n]
    rbin = np.hypot(yy - n / 2, xx - n / 2).astype(np.int64)
    abin = (((np.arctan2(yy - n / 2, xx - n / 2) + np.pi) / (2 * np.pi) * 90).astype(np.int64)) % 90
    return rbin, abin


def test_structure_statistics_and_against():
    from workbench.lib.background_gpu import Window
    from workbench.steps.hits import ring_map

    rng = np.random.default_rng(2)
    n = 192
    yy, xx = np.mgrid[:n, :n]
    bg = 3.0 * np.exp(-((yy - n / 2) ** 2 + (xx - n / 2) ** 2) / 4000) + 0.3
    static = (np.abs(xx - n / 2) < 2) & (yy < n / 2 - 10)  # in every shot: part of the template
    bg = bg + 2.0 * static
    shots = rng.poisson(bg, (50, n, n)).astype(np.float32)
    streak = (np.abs((yy - n / 2) - (xx - n / 2)) < 2) & (np.hypot(yy - n / 2, xx - n / 2) > 20)
    shots[-4:] += rng.poisson(2.0 * streak, (4, n, n)).astype(np.float32)
    mask = np.ones_like(shots, bool)
    mask[:, n // 2 - 6 : n // 2 + 6, n // 2 - 6 : n // 2 + 6] = False  # a beamstop
    rbin, abin = _geo(n)
    ring = ring_map((n / 2, n / 2), n=n, width=8, rmax=n // 2)
    w = Window(shots, mask, ring, device="cpu", c0=10.0, rbin=rbin, abin=abin)
    pool = np.zeros(50, bool)
    pool[:40] = True
    t, d, _ = w.stats(pool, corr=True)
    s = w.streak.copy()
    assert s[-4:].min() > s[:46].max()  # the new streak stands out, the static one cancels
    # the same statistics against a given template (no leave-one-out) for the shots outside the pool
    d2 = w.against(t, corr=True)
    np.testing.assert_allclose(d2[40:], d[40:], rtol=1e-5)
    np.testing.assert_allclose(w.streak[40:], s[40:], rtol=1e-4)
    # rows: only those shots, the same values
    rows = np.zeros(50, bool)
    rows[[3, 47]] = True
    _, d3, _ = w.stats(pool, corr=True, rows=rows)
    np.testing.assert_allclose(d3[rows], d[rows], rtol=1e-6)
    assert np.isnan(d3[~rows]).all()


def test_erode_mask_edges():
    from workbench.lib.background_gpu import erode

    ok = torch.ones(1, 20, 20, dtype=torch.bool)
    ok[0, 8:12, 8:12] = False
    e = erode(ok, 3)[0]
    assert not e[5:15, 5:15].any() and e[:5].all() and e[15:].all()
    assert torch.equal(erode(ok, 0), ok)


def test_rank_clean_order_independent():
    from workbench.steps.hits import rank_clean

    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 4, 40).astype(float), rng.integers(0, 4, 40).astype(float)  # many ties
    b[5] = np.nan
    ph = rng.random(40)
    cand = np.ones(40, bool)
    cand[7] = False
    r = rank_clean(cand, a, b, ph)
    p = rng.permutation(40)
    rp = rank_clean(cand[p], a[p], b[p], ph[p])
    np.testing.assert_allclose(rp, r[p])
    assert np.isinf(r[7])


def test_seed_thresholds_lowest_estimate():
    from types import SimpleNamespace

    from workbench.steps.hits import seed_thresholds

    rng = np.random.default_rng(4)
    bgd = np.exp(rng.normal(np.log(0.6), 0.08, 300))
    hitd = np.exp(rng.normal(np.log(2.0), 0.5, 700))
    mixed = np.r_[bgd[:100], hitd]  # a <D>q seed dominated by hits
    clean = np.r_[bgd, hitd[:100]]  # a seed mostly of backgrounds

    def mat(d):
        x = np.zeros((len(d), 4))
        x[:, 0] = d
        x[:, 1:] = rng.normal(1.0, 0.1, (len(d), 3))
        return x

    seeds = {"d": mat(mixed), "c": mat(clean), "z": mat(clean), "s": mat(clean), "all": mat(clean)}
    a = SimpleNamespace(z=3.09, threshold_from="auto")
    th, used = seed_thresholds(seeds, np.r_[hitd, hitd], a)
    est = used["d_estimates"]
    assert th["d"] == min(est.values()) and th["d"] < 1.0  # the clean estimate wins
    assert set(est) == {"all shots", "<D>q seed", "seed"}


def test_read_run_labels(tmp_path):
    from workbench.steps.hits import read_run_labels

    f = tmp_path / "run_labels.csv"
    f.write_text("series,run,label,time\nS1,1,White,t\nS1,2,Dark,t\nS2,3.0,other,t\n")
    assert read_run_labels(str(f)) == {("S1", "1"): "white", ("S1", "2"): "dark"}
    assert read_run_labels(None) == {} and read_run_labels(str(tmp_path / "none.csv")) == {}


# ---- grouping (step 7) -----------------------------------------------------------------------
def test_kmeans_and_stable_k():
    from workbench.steps.grouping import choose_k_gpu, features, grouping_name, kmeans_gpu

    rng = np.random.default_rng(2)
    centres = 20 * np.eye(4, 16)  # four equally separated groups
    X = np.concatenate([c + rng.normal(0, 0.5, (40, 16)) for c in centres])
    truth = np.repeat(np.arange(4), 40)
    Z, nc = features(X, "z")
    assert Z.shape[0] == 160 and 1 <= nc <= 16
    lab = kmeans_gpu(Z, 4, n_init=3)
    # the same partition as the truth (up to the label names)
    assert len({(a, b) for a, b in zip(lab, truth, strict=True)}) == 4
    k, stab = choose_k_gpu(Z, (2, 7), pairs=3)
    assert k == 4 and stab[4] > 0.99
    assert grouping_name() == "realspace"
    assert grouping_name(0.25, "l2z") == "realspace+pattern0.25_l2"


def test_default_exclusion():
    from workbench.steps.grouping import default_exclusion

    groups = [{"group": g, "rq_fit_median": v} for g, v in enumerate([0.1, 0.12, 0.15, 0.6, 0.7])]
    groups.append({"group": -2, "rq_fit_median": 0.4})
    default_exclusion(groups)
    ex = {x["group"] for x in groups if x["default_exclude"]}
    assert ex == {3, 4, -2}


# ---- data-consistency metrics (step 6) -------------------------------------------------------
def test_fit_quality_known_coherence():
    from k2rnn.metrics import ModelIntensity
    from workbench.lib.quality import FitQuality, RFactorBackground

    torch.manual_seed(0)
    x = torch.zeros(2, 1, 64, 64, dtype=torch.float64)
    x[0, 0, 20:44, 28:36] = 1.0
    x[1, 0, 24:40, 24:40] = 1.0
    mask = torch.ones(2, 1, 512, 512, dtype=torch.bool)
    mask[..., 250:262, 250:262] = False  # a beam stop
    # a flat "measurement" only sets the total count (1e7 photons) of the model intensity
    flat = torch.full((2, 1, 512, 512), 1e7 / float(mask[0].sum()), dtype=torch.float64)
    sigma = torch.tensor([0.0, 60.0], dtype=torch.float64)
    lam = ModelIntensity(x, flat, mask, sigma, None, torch.float64)
    counts = torch.poisson(lam).float()
    q = FitQuality(x.float(), counts, mask)
    assert (
        q["sigma"][0] == 0 or q["sigma"][0] > 300
    )  # coherent data: no finite coherence length needed
    assert 30 < q["sigma"][1] < 120  # the partial coherence recovered roughly
    assert (q["d_q"] < 1.5).all() and (q["rf_q"] < 0.1).all()
    rf = RFactorBackground(x.float(), counts, mask, None, q["sigma"], torch.float32)
    torch.testing.assert_close(rf, q["rf_q"], rtol=1e-4, atol=1e-6)


# ---- k2rNN pattern embedding (step 6) --------------------------------------------------------
def test_pattern_embedding_hook():
    from k2rnn import CONFIGS, K2rNN
    from workbench.steps.reconstruct import PatternEmbeddingHook

    torch.manual_seed(0)
    model = K2rNN(CONFIGS["k2rnn-s1"]).eval()
    store = []
    PatternEmbeddingHook(model, store)
    data = torch.poisson(torch.rand(2, 1, 512, 512) * 3)
    mask = torch.rand(2, 1, 512, 512) > 0.2
    with torch.no_grad():
        model(data, mask)
        from k2rnn import InputMapping

        rgb, stats = InputMapping(data, mask)
        feat = model.backbone(rgb, stats)
    assert len(store) == 2 and store[0].shape == (2, 8 * model.config.vfm_channels)
    c = model.config.vfm_channels
    first = feat[:, :c].flatten(2)  # stage 1: mean and std over the 32 x 32 positions
    torch.testing.assert_close(store[0][:, :c], first.mean(-1))
    torch.testing.assert_close(store[0][:, c : 2 * c], first.std(-1))


# ---- configuration ---------------------------------------------------------------------------
def test_paths_configuration(monkeypatch, tmp_path):
    import workbench.lib.paths as P

    for k in ("CDI_DATA", "CDI_CACHE", "CDI_RAW", "CDI_LOG", "CDI_FILTER", "CDI_DETECTOR"):
        monkeypatch.delenv(k, raising=False)
    P = importlib.reload(P)
    assert P.DATA == "" and P.CACHE == "" and P.FILTERS == [] and P.keep_series("anything")
    assert P.DETECTOR.endswith(os.path.join("detectors", "jf4m_palxfel_v3.py"))
    with pytest.raises(SystemExit, match="CDI_DATA"):
        P.index_file()
    monkeypatch.setenv("CDI_DATA", str(tmp_path))
    monkeypatch.setenv("CDI_FILTER", '["sampleA", "sampleB"]')
    monkeypatch.setenv("CDI_DETECTOR", "jf4m_palxfel_v3")
    P = importlib.reload(P)
    assert P.CACHE == os.path.join(str(tmp_path), "cache")
    assert P.keep_series("x_sampleB_2") and not P.keep_series("other")
    assert P.detector().assemble(np.zeros((8, 512, 1024), np.float32)).shape == (2204, 2120)
    log = tmp_path / "log.csv"
    log.write_text("Prefix,Run #,Fluence,Delay\nsampleA,3,0,0\nsampleA,,0,0\n")
    rows = P.read_log(str(log))
    assert len(rows) == 1 and rows[0]["series"] == "sampleA" and rows[0]["run"] == 3
    bad = tmp_path / "bad.csv"
    bad.write_text("Filename,Run #,Fluence,Delay\nsampleA,3,0,0\n")
    with pytest.raises(SystemExit, match="no column.*series: 'Prefix'.*Filename"):
        P.read_log(str(bad))
    for k in ("CDI_DATA", "CDI_FILTER", "CDI_DETECTOR"):
        monkeypatch.delenv(k)
    importlib.reload(P)


def test_vlm_optional(monkeypatch):
    import workbench.lib.vlm as V

    monkeypatch.setenv("CDI_VLM", "off")
    V = importlib.reload(V)
    assert V.VLMStatus() == (False, "disabled (CDI_VLM=off)")
    monkeypatch.setenv("CDI_VLM", "auto")
    monkeypatch.delenv("CDI_VLM_PATH", raising=False)
    V = importlib.reload(V)
    ok, why = V.VLMStatus()
    assert not ok and "CDI_VLM_PATH" in why
    monkeypatch.setenv("CDI_VLM", "on")
    V = importlib.reload(V)
    with pytest.raises(SystemExit):
        V.VLMStatus()
    monkeypatch.delenv("CDI_VLM")
    importlib.reload(V)


def test_window_from_parts_equals_whole():
    """A window put together on the device from per-run arrays equals the one from one array."""
    from workbench.lib.background_gpu import Window
    from workbench.steps.hits import ring_map

    rng = np.random.default_rng(6)
    n = 96
    parts = [rng.poisson(2.0, (k, n, n)).astype(np.float32) for k in (7, 1, 12)]
    masks = [np.ones_like(p, bool) for p in parts]
    masks[1][:, :5] = False
    rbin, abin = _geo(n)
    ring = ring_map((n / 2, n / 2), n=n, width=8, rmax=n // 2)
    kw = dict(device="cpu", c0=10.0, rbin=rbin, abin=abin)
    w1 = Window(np.concatenate(parts), np.concatenate(masks), ring, **kw)
    w2 = Window(parts, masks, ring, **kw)
    assert torch.equal(w1.x, w2.x) and torch.equal(w1.m, w2.m)
    pool = np.zeros(20, bool)
    pool[:15] = True
    t1, d1, _ = w1.stats(pool, corr=True)
    b1, s1 = w1.bump.copy(), w1.streak.copy()
    t2, d2, _ = w2.stats(pool, corr=True)
    np.testing.assert_array_equal(d1, d2)
    np.testing.assert_array_equal(b1, w2.bump)
    np.testing.assert_array_equal(s1, w2.streak)


def test_white_fallback(monkeypatch):
    """A run without background candidates takes the nearest White run's template."""
    from types import SimpleNamespace

    from workbench.steps import hits as H

    rng = np.random.default_rng(7)
    n = 64
    white = {("S", "2"): 1.0, ("S", "9"): 5.0}  # two White runs: mean photons per bin

    def fake_read(path, gain, binning, *args):
        lvl = white[path]
        img = rng.poisson(lvl, (8, n, n)).astype(np.float32)
        return img, np.ones_like(img, bool), [(path[0], int(path[1]), i) for i in range(8)]

    monkeypatch.setattr(H, "read_shots", fake_read)
    monkeypatch.setattr(H.P, "cache_file", lambda s, r, *a: (s, r))
    monkeypatch.setattr(H.P, "gain", lambda: 1.0)
    order = [("S", "1"), ("S", "2"), ("S", "8"), ("S", "9")]
    data = SimpleNamespace(
        white={r: [] for r in white},
        ph={(s, r, str(i)): 100.0 for s, r in white for i in range(8)},
        order=order,
        t_first=[0.0, 60.0, 400.0, 500.0],
    )
    res = {
        0: dict(no_template=True, t=np.zeros((n, n), np.float32)),  # nearest White: S:2
        2: dict(no_template=True, t=np.zeros((n, n), np.float32)),  # nearest White: S:9
    }
    a = SimpleNamespace(binning=2, min_template=5, c0=10.0)
    ring = H.ring_map((n / 2, n / 2), n=n, width=8, rmax=n // 2)
    out = H.white_fallback(data, a, ring, res)
    assert out == {"S:1": "S:2", "S:8": "S:9"}
    assert abs(np.nanmean(res[0]["t"]) - 1.0) < 0.1 and abs(np.nanmean(res[2]["t"]) - 5.0) < 0.3
    assert len(res[0]["white_keys"]) == 8 and res[0]["white_fallback"] == "S:2"
    assert H.white_fallback(SimpleNamespace(white={}), a, ring, {0: dict(no_template=True)}) == {}


def test_structure_cascade_equals_full():
    """Structure statistics only below a <D>q threshold, then filled in: as computed in full."""
    from workbench.lib.background_gpu import Window
    from workbench.steps.hits import ring_map

    rng = np.random.default_rng(8)
    n = 96
    yy, xx = np.mgrid[:n, :n]
    bg = 2.0 * np.exp(-((yy - n / 2) ** 2 + (xx - n / 2) ** 2) / 900) + 0.4
    shots = rng.poisson(bg, (30, n, n)).astype(np.float32)
    shots[20:] += rng.poisson(
        1.5 * (np.hypot(yy - n / 2, xx - n / 2) % 12 < 3), (10, n, n)
    )  # rings
    mask = np.ones_like(shots, bool)
    rbin, abin = _geo(n)
    ring = ring_map((n / 2, n / 2), n=n, width=8, rmax=n // 2)
    w = Window(shots, mask, ring, device="cpu", c0=10.0, rbin=rbin, abin=abin)
    pool = np.zeros(30, bool)
    pool[:15] = True
    _, d, _ = w.stats(pool, corr=True)
    full = [w.corr.copy(), w.bump.copy(), w.streak.copy()]
    th = float(np.median(d))
    _, d2, _ = w.stats(pool, corr=True, corr_max_d=th)
    np.testing.assert_array_equal(d, d2)
    assert w.skipped.sum() == (d > th).sum() > 0 and np.isnan(w.bump[w.skipped]).all()
    w.fill_corr()
    for a, b in zip(full, (w.corr, w.bump, w.streak), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    assert not w.skipped.any()


def test_read_step5_labels(tmp_path):
    """The labels the GUI writes for step 5 (Non-hit) and older ones (Background, numbers)."""
    from workbench.steps.hits import read_step5_labels

    f = tmp_path / "labels_step5.csv"
    f.write_text(
        "series,run,shot,label\nS,1,0,Non-hit\nS,1,1,Single\nS,1,2,Multiple\nS,1,3,Background\n"
        "S,1,4,-1\nS,1,5,0\nS,1,6,Non-single\nS,1,7,unknown\n"
    )
    got = read_step5_labels(str(f))
    assert got == {("S", "1", str(i)): v for i, v in enumerate([-1, 1, 1, -1, -1, 1, 1])}
    assert read_step5_labels(str(tmp_path / "missing.csv")) == {}


def test_atomic_open(tmp_path):
    """A failed write keeps the earlier file whole; a finished one replaces it; no .tmp is left."""
    from workbench.lib.paths import atomic_open

    f = tmp_path / "out.json"
    f.write_text("old")
    with pytest.raises(RuntimeError):
        with atomic_open(str(f)) as fh:
            fh.write("half")
            raise RuntimeError("killed")
    assert f.read_text() == "old" and not (tmp_path / "out.json.tmp").exists()
    with atomic_open(str(f)) as fh:
        fh.write("new")
    assert f.read_text() == "new" and not (tmp_path / "out.json.tmp").exists()


def test_window_thresholds_stable_and_strict():
    """Thresholds from resampled windows: reproducible, <D>q as from all windows, duplicates counted
    once; with few distinct windows the all-window estimates."""
    from types import SimpleNamespace

    from workbench.steps.hits import seed_thresholds, window_thresholds

    rng = np.random.default_rng(9)

    def window():
        x = np.zeros((10, 4))
        x[:, 0] = np.exp(rng.normal(np.log(0.6), 0.05, 10))
        x[:, 1] = rng.normal(0.0, 0.002, 10)
        x[:, 2] = np.exp(rng.normal(np.log(3.0), 0.3, 10))
        x[:, 3] = np.exp(rng.normal(np.log(5.0), 0.4, 10))
        return {k: x for k in ("d", "c", "z", "s", "all")}

    ws = [window() for _ in range(60)]
    per = [(("run", i), w) for i, w in enumerate(ws)]
    a = SimpleNamespace(z=3.09, threshold_from="auto")
    allv = np.concatenate([w["d"][:, 0] for w in ws])
    full, _ = seed_thresholds({k: np.concatenate([w[k] for w in ws]) for k in ws[0]}, allv, a)
    th, used = window_thresholds(per, allv, a)
    assert th == window_thresholds(per, allv, a)[0]  # a fixed resampling seed
    assert th["d"] == full["d"] and used["distinct_windows"] == 60
    for n in ("c", "z", "s"):
        assert "window resamples p25" in used[n + "_estimates"] and np.isfinite(th[n])
    # a window shared by several runs counts once
    th2, used2 = window_thresholds(per + [(("run", 0), ws[0])] * 5, allv, a)
    assert used2["distinct_windows"] == 60
    # few distinct windows: the all-window estimates
    few = per[:30]
    th3, _ = window_thresholds(few, allv, a)
    ref, _ = seed_thresholds({k: np.concatenate([w[k] for _, w in few]) for k in ws[0]}, allv, a)
    assert th3 == ref
