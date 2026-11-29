"""Tests of the detector-code checker (``workbench.detectors.check``): CPU only, no beamtime data.

The bundled codes pass the interface and geometry layers; the template and deliberately broken
copies fail with a clear message; the real-run layer runs on a small synthetic raw run.
"""

import os

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("matplotlib")

from workbench.detectors import check as K  # noqa: E402

DETECTORS = os.path.dirname(K.__file__)


def _fails(rep):
    return {c["name"]: c["message"] for c in rep["checks"] if c["status"] == "FAIL"}


@pytest.mark.parametrize(
    "name, shape",
    [
        ("jf4m_palxfel_v1", (2129, 2129)),
        ("jf4m_palxfel_v2", (2129, 2129)),
        ("jf4m_palxfel_v3", (2204, 2120)),
    ],
)
def test_bundled_codes_pass(name, shape, tmp_path):
    rep = K.CheckDetector(name, out=str(tmp_path))
    assert rep["ok"], _fails(rep)
    assert rep["info"]["frame_shape"] == list(shape)
    assert os.path.isfile(tmp_path / "layout.png")
    layers = {c["layer"] for c in rep["checks"] if c["status"] == "PASS"}
    assert {"interface", "geometry"} <= layers
    # no raw data given: the real-run layer is skipped, not failed
    assert any(c["layer"] == "run" and c["status"] == "SKIP" for c in rep["checks"])


def test_template_fails_clearly():
    rep = K.CheckDetector("template")
    assert not rep["ok"]
    f = _fails(rep)
    for name in ("CHIPS", "DAQ_FLAG", "CROP"):
        assert "fill it in" in f[name]
    for name in ("assemble", "module_valid", "run_dir", "read_shot"):
        assert "not filled in yet" in f[name]
    assert any(c["layer"] == "geometry" and c["status"] == "SKIP" for c in rep["checks"])


def test_template_and_checker_are_not_detector_codes():
    assert "template" not in K.bundled() and "check" not in K.bundled()
    assert {"jf4m_palxfel_v1", "jf4m_palxfel_v2", "jf4m_palxfel_v3"} <= set(K.bundled())


def _broken_copy(tmp_path, old, new, name="broken.py"):
    src = open(os.path.join(DETECTORS, "jf4m_palxfel_v3.py")).read()
    assert src.count(old) == 1
    p = tmp_path / name
    p.write_text(src.replace(old, new))
    return str(p)


def test_overlapping_modules_fail(tmp_path):
    # module 1 placed on module 0
    p = _broken_copy(tmp_path, "    (40, 1080),\n", "    (0, 41),\n")
    rep = K.CheckDetector(p)
    assert not rep["ok"]
    f = _fails(rep)
    # the later module's block overwrites the earlier one: module 0's pixels are lost
    assert "overlap" in f["module 0 mapping"] and "not in the frame" in f["module 0 mapping"]
    assert "valid pixels" in f and "no-data flag" not in f


def test_masked_overlap_names_the_modules(tmp_path):
    # modules written only on their valid pixels: an overlap is seen pixel by pixel
    p = _broken_copy(
        tmp_path,
        "        out[r0 : r0 + 514, c0 : c0 + 1030] = _arrange(x, np.nan)\n",
        "        blk = _arrange(x, np.nan)\n"
        "        sub = out[r0 : r0 + 514, c0 : c0 + 1030]\n"
        "        sub[np.isfinite(blk)] = blk[np.isfinite(blk)]\n",
    )
    src = open(p).read().replace("    (40, 1080),\n", "    (20, 61),\n")
    open(p, "w").write(src)
    f = _fails(K.CheckDetector(p))
    assert "overlaps" in f and "modules 0+1" in f["overlaps"]


def test_ignored_daq_flag_fails(tmp_path):
    p = _broken_copy(
        tmp_path, "np.where(valid & (m != DAQ_FLAG), m, np.nan)", "np.where(valid, m, np.nan)"
    )
    rep = K.CheckDetector(p)
    assert "no-data flag" in _fails(rep) and "DAQ_FLAG" in _fails(rep)["no-data flag"]


def test_wrong_signature_fails(tmp_path):
    p = _broken_copy(tmp_path, "def read_shot(files: list, key: str)", "def read_shot(files: list)")
    rep = K.CheckDetector(p)
    assert "does not accept the steps' call" in _fails(rep)["read_shot"]


def test_missing_file():
    rep = K.CheckDetector("no_such_detector")
    assert not rep["ok"] and "not found" in _fails(rep)["file"]


def test_real_run_layer_on_a_synthetic_run(tmp_path):
    """A centrosymmetric speckle pattern split into v3's raw chip files: the run is read and the
    beam centre found where the pattern was put."""
    import h5py

    det = K.load_code(os.path.join(DETECTORS, "jf4m_palxfel_v3.py"))
    fshape, maps, _ = K._module_maps(det, (512, 1024), float(det.DAQ_FLAG))
    rng = np.random.default_rng(1)
    n, centre = 2048, (1100, 1050)  # |FFT|^2 of a real object: symmetric about (n/2, n/2)
    obj = np.zeros((n, n))
    obj[n // 2 - 24 : n // 2 + 24, n // 2 - 16 : n // 2 + 16] = rng.random((48, 32)) - 0.5
    pat = np.abs(np.fft.fftshift(np.fft.fft2(obj))) ** 2
    q2 = ((np.arange(n) - n // 2) ** 2)[:, None] + ((np.arange(n) - n // 2) ** 2)[None, :]
    pat *= np.exp(-q2 / (2 * 250.0**2))  # a central envelope, symmetric as well
    pat *= 20.0 / pat.max()
    frame = np.zeros(fshape)
    r0, c0 = centre[0] - n // 2, centre[1] - n // 2
    rr0, cc0 = max(r0, 0), max(c0, 0)
    rr1, cc1 = min(r0 + n, fshape[0]), min(c0 + n, fshape[1])
    frame[rr0:rr1, cc0:cc1] = pat[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0]
    run = tmp_path / "raw" / "S_00001_DIR" / "jungfrau9M_img"
    gain = 10.0
    for chip in range(10, 18):
        (run / f"jfchip_{chip:02d}").mkdir(parents=True)
    files = [h5py.File(run / f"jfchip_{c:02d}" / "001.h5", "w") for c in range(10, 18)]
    for s in range(4):
        ph = rng.poisson(frame)
        key = f"{1000 + s}_{5000 + 3 * s}"
        for m in range(8):
            mod = rng.normal(0, 0.3, (512, 1024)).astype(np.float32)
            fin = maps[m] >= 0
            mod.flat[maps[m][fin]] += gain * ph[fin]
            files[m].create_dataset(f"data/{key}", data=mod)
    for f in files:
        f.close()
    rep = K.CheckDetector(
        "jf4m_palxfel_v3", raw_dir=str(tmp_path / "raw"), series="S", run=1, shots=4,
        out=str(tmp_path / "out"),
    )  # fmt: skip
    assert rep["ok"], _fails(rep)
    info = rep["info"]
    assert abs(info["gain"] - gain) < 0.5
    assert np.allclose(info["beam_centre"], centre, atol=1.0)
    assert info["symmetry"] > 0.8
    assert os.path.isfile(tmp_path / "out" / "mean_frame.png")
    names = {c["name"] for c in rep["checks"] if c["layer"] == "run" and c["status"] == "PASS"}
    assert {"run_dir", "shot_keys", "pulse_id", "read_shot", "beam centre", "symmetry"} <= names
