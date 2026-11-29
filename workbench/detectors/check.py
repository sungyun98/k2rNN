"""Check a detector code before processing: its interface, its geometry and, optionally, one real run.

A detector code (``CDI_DETECTOR``, *Detector code* in the GUI) is a Python file that describes the
detector geometry and the raw-file layout (see ``workbench/detectors/template.py`` and the README,
"Detector codes"). This checker runs three layers and prints one PASS / FAIL / WARN line per check
(WARN: worth a look, not an error); the exit code is 0 only if no check fails.

interface
    Every name the processing steps use is present, the functions accept the calls the steps make
    (``inspect.signature``) and the constants have the expected types and values.
geometry (synthetic data, no raw files)
    ``assemble`` on synthetic module stacks: the frame's shape and dtype; a unique id per module
    pixel shows that every valid pixel lands in exactly one frame pixel (no overlap, nothing
    outside the frame, values unchanged), that invalid pixels (``module_valid``) and the no-data
    flag (``DAQ_FLAG``) become NaN; ``CROP``, ``crop_for_centre`` and ``crop_module_map`` agree
    with the assembled frame. -> ``<out>/layout.png`` (module index map: boundaries, module
    numbers, the raw pixel (0, 0) and the raw column direction of each module).
real run (``--raw-dir``, ``--series`` and ``--run``; read only)
    ``run_dir`` finds the run; ``positions``, ``chip_file`` and ``shot_keys`` enumerate its
    shots; the pulse ids are unique and increasing; ``--shots`` shots spread over the run are
    read with ``read_shot`` (dtype, value range, share of no-data pixels) and assembled; the beam
    centre is estimated as step 2b does (Friedel symmetry of the brightest shots around the
    ``CROP`` centre) and the symmetry of the mean frame about it is scored, overall and per module
    (a low score hints at a misplaced, flipped or rotated module). -> ``<out>/mean_frame.png``.

Usage (from the repository root; no GPU is used)::

    python -B -m workbench.detectors.check CODE [--raw-dir DIR --series NAME --run N]
        [--shots 8] [--out DIR] [--json FILE]

``CODE`` is a file path or the name of a bundled code (e.g. ``jf4m_palxfel_v3``). From Python::

    from workbench.detectors.check import CheckDetector
    report = CheckDetector("my_detector.py", raw_dir=..., series=..., run=..., out="check")
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import json
import os
import sys
import time
import traceback
import warnings

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # read-only access: no lock files
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
N_MODULES = 8  # modules per shot: steps 2a and 3a hold eight module offsets and histograms
CROP_W = 1024  # the 2 x 2 crop of the photon cache: 1024 x 1024 pixels -> the 512 x 512 model input
NOT_DETECTOR_CODES = ("check.py", "template.py", "__init__.py")  # files here that are not codes
SYMMETRY_WARN = 0.8  # the mean frame's Friedel correlation below this: WARN (good geometry: ~0.95)
MODULE_SYMMETRY_DROP = 0.3  # a module's correlation this far below the median of the modules: WARN

# name -> (kind, how the steps call it). Functions: a list of (args, kwargs) the steps pass; the
# placeholders are only bound to the signature (inspect.Signature.bind), never called here.
REQUIRED = {
    "CHIPS": ("constant", "the chips (files) opened per shot: a non-empty tuple"),
    "DAQ_FLAG": ("constant", "the raw value of the pixels without data: a number"),
    "CROP": ("constant", "(r0, c0, w): the default crop around the beam, w = 1024"),
    "module_valid": ("function", [((), {}), (("shape",), {})]),
    "assemble": ("function", [(("modules",), {})]),
    "crop_for_centre": (
        "function",
        [(("row", "col"), {}), (("row", "col"), {"w": 1024, "binning": 2})],
    ),
    "crop_module_map": ("function", [(("binning",), {}), (("binning", "crop"), {})]),
    "run_dir": ("function", [(("raw", "series", "run"), {})]),
    "positions": ("function", [(("d",), {})]),
    "chip_file": ("function", [(("d", "chip", "pos"), {})]),
    "shot_keys": ("function", [(("h5",), {})]),
    "pulse_id": ("function", [(("key",), {})]),
    "read_shot": ("function", [(("files", "key"), {})]),
}


# ---- the report -------------------------------------------------------------------------------
class Report:
    """PASS / FAIL / WARN / SKIP lines per layer, printed as they come."""

    def __init__(self, echo: bool = True):
        self.checks: list[dict] = []
        self.info: dict = {}
        self.images: dict = {}
        self.echo = echo
        self.layer = ""

    def add(self, status: str, name: str, message: str = "") -> bool:
        self.checks.append(
            {"layer": self.layer, "name": name, "status": status, "message": message}
        )
        if self.echo:
            print(f"{status:4s}  {name}" + (f": {message}" if message else ""), flush=True)
        return status != "FAIL"

    def ok(self, name, message=""):
        return self.add("PASS", name, message)

    def fail(self, name, message):
        return self.add("FAIL", name, message)

    def warn(self, name, message):
        return self.add("WARN", name, message)

    def skip(self, name, message):
        return self.add("SKIP", name, message)

    def start(self, layer: str, title: str):
        self.layer = layer
        if self.echo:
            print(f"\n== {title}", flush=True)

    def failed(self, layer: str | None = None) -> bool:
        return any(
            c["status"] == "FAIL" and (layer is None or c["layer"] == layer) for c in self.checks
        )


def _err(e: BaseException) -> str:
    """An exception as one line; NotImplementedError: the template's guidance."""
    if isinstance(e, NotImplementedError):
        return f"not filled in yet (NotImplementedError: {e})"
    tb = traceback.extract_tb(e.__traceback__)
    where = next((f" (line {f.lineno} of {os.path.basename(f.filename)})" for f in reversed(tb)
                  if "detectors" in f.filename and not f.filename.endswith("check.py")), "")  # fmt: skip
    return f"{type(e).__name__}: {e}{where}"


# ---- loading ----------------------------------------------------------------------------------
def code_file(code: str) -> str:
    """A detector code's file: a path, or the name of a bundled code in ``workbench/detectors``."""
    v = os.path.expanduser(str(code).strip())
    if os.sep not in v and not v.endswith(".py"):
        return os.path.join(HERE, v + ".py")
    return v


def load_code(path: str):
    """Import a detector code from its file under a private module name."""
    name = "cdi_detector_check_" + str(abs(hash(os.path.abspath(path))))
    spec = importlib.util.spec_from_file_location(name, path)
    det = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(det)
    return det


# ---- layer 1: interface -----------------------------------------------------------------------
def check_interface(det, R: Report) -> None:
    R.start("interface", "Interface: the names and calls the steps use")
    for name, (kind, spec) in REQUIRED.items():
        if not hasattr(det, name):
            what = spec if kind == "constant" else "a function"
            R.fail(name, f"missing: define {name} ({what}; see workbench/detectors/template.py)")
            continue
        obj = getattr(det, name)
        if kind == "function":
            if not callable(obj):
                R.fail(name, f"must be a function, not {type(obj).__name__}")
                continue
            try:
                sig = inspect.signature(obj)
            except (TypeError, ValueError) as e:
                R.warn(name, f"signature not readable ({e}); the calls are not checked")
                continue
            bad = []
            for args, kw in spec:
                try:
                    sig.bind(*args, **kw)
                except TypeError as e:
                    call = ", ".join(list(args) + [f"{k}={v!r}" for k, v in kw.items()])
                    bad.append(f"{name}({call}): {e}")
            try:
                src = inspect.getsource(obj)
            except (OSError, TypeError):
                src = ""
            if bad:
                R.fail(name, f"{name}{sig} does not accept the steps' call " + "; ".join(bad))
            elif "FILL IN" in src and "NotImplementedError" in src:
                R.fail(name, f"not filled in yet: replace the template's NotImplementedError "
                             f"in {name}{sig} (see its docstring)")  # fmt: skip
            else:
                R.ok(name, f"{name}{sig}")
        else:
            _check_constant(name, obj, R)


def _check_constant(name, v, R: Report) -> None:
    if v is None:
        R.fail(name, f"is None: fill it in ({REQUIRED[name][1]})")
        return
    if name == "CHIPS":
        try:
            ok = len(v) > 0 and not isinstance(v, (str, bytes))
        except TypeError:
            ok = False
        if ok:
            R.ok(name, f"{len(v)} chip file(s) per shot: {tuple(v)}")
        else:
            R.fail(name, f"must be a non-empty tuple of chip identifiers, not {v!r}")
    elif name == "DAQ_FLAG":
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
            R.ok(name, f"{float(v):g}")
        else:
            R.fail(name, f"must be a number (the raw value of pixels without data), not {v!r}")
    elif name == "CROP":
        try:
            r0, c0, w = v
            ok = all(isinstance(x, (int, np.integer)) for x in (r0, c0, w))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            R.fail(name, f"must be a tuple of three integers (r0, c0, w), not {v!r}")
        elif int(w) != CROP_W:
            R.fail(name, f"w = {w}: the photon cache crops {CROP_W} x {CROP_W} pixels (512 x 512 "
                         "bins at binning 2), so CROP must be (r0, c0, 1024)")  # fmt: skip
        else:
            R.ok(name, f"(r0, c0, w) = {tuple(int(x) for x in v)}")


def _failed_names(R: Report, names) -> list[str]:
    """The names among ``names`` whose interface check failed."""
    return [c["name"] for c in R.checks
            if c["layer"] == "interface" and c["status"] == "FAIL" and c["name"] in names]  # fmt: skip


# ---- layer 2: geometry ------------------------------------------------------------------------
def _module_maps(det, mshape, flag):
    """Per module alone: the raw pixel index (row * W + col) of every frame pixel (-1: none).

    Returns ``(frame shape, maps (N_MODULES, H, W) int64, problems)``; ``problems`` lists changed
    values. Indices are sent as exact float32 integers (split in two passes for huge modules),
    shifted away from the no-data flag; the other modules are NaN.
    """
    H, W = mshape
    n = H * W
    loc = np.arange(n, dtype=np.int64).reshape(H, W)
    parts = [(loc, 1)] if n < 2**23 else [(loc % 4096, 1), (loc // 4096, 4096)]
    maps, problems, fshape = None, [], None
    for m in range(N_MODULES):
        acc = None
        for part, scale in parts:
            top = int(part.max())
            off = 1 if not (1 <= flag <= top + 1) else int(np.floor(flag)) + 1
            stack = np.full((N_MODULES, H, W), np.nan, np.float32)  # NaN: no data in any code
            stack[m] = (part + off).astype(np.float32)
            fr = np.asarray(det.assemble(stack))
            if maps is None:
                fshape = fr.shape
                maps = np.full((N_MODULES, *fshape), -1, np.int32)
            fin = np.isfinite(fr)
            v = fr[fin].astype(np.float64) - off
            bad = (v != np.round(v)) | (v < 0) | (v > top)
            if bad.any():
                problems.append(f"module {m}: {int(bad.sum())} frame pixel(s) with values not "
                                "in the input (assemble must copy the module values unchanged)")  # fmt: skip
            vi = np.where(bad, 0, np.round(v)).astype(np.int64)
            tmp = np.full(fshape, -1, np.int64)
            tmp[fin] = vi * scale
            acc = tmp if acc is None else np.where((acc >= 0) & (tmp >= 0), acc + tmp, -1)
        maps[m] = acc
    return fshape, maps, problems


def _footprints(owner: np.ndarray):
    """Per module a closed footprint (its gaps of masked pixel lines filled) for the boundaries."""
    from scipy import ndimage

    out = []
    for m in range(N_MODULES):
        cov = owner == m
        if not cov.any():
            out.append(None)
            continue
        rr, cc = np.nonzero(cov)
        r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        sub = ndimage.binary_closing(np.pad(cov[r0:r1, c0:c1], 6), np.ones((9, 9), bool))[
            6:-6, 6:-6
        ]
        fp = np.zeros_like(cov)
        fp[r0:r1, c0:c1] = ndimage.binary_fill_holes(sub)
        out.append(fp)
    return out


def _reference_module_map(owner, crop, binning):
    """The module of every bin of a crop: m where all of its pixels are valid pixels of module m."""
    r0, c0, w = crop
    H, W = owner.shape
    pad = np.full((w, w), -1, np.int64)
    rr0, cc0, rr1, cc1 = max(r0, 0), max(c0, 0), min(r0 + w, H), min(c0 + w, W)
    if rr1 > rr0 and cc1 > cc0:
        pad[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = owner[rr0:rr1, cc0:cc1]
    b = binning
    c = pad.reshape(w // b, b, w // b, b)
    mn, mx = c.min((1, 3)), c.max((1, 3))
    return np.where((mn == mx) & (mn >= 0), mn, -1), (mx >= 0) & (mn != mx)


def check_geometry(det, R: Report, out: str | None) -> dict | None:
    """Layer 2; returns the geometry (owner map, footprints, frame shape) for layer 3."""
    R.start("geometry", "Geometry: synthetic module stacks (no data)")
    need = ("module_valid", "assemble", "DAQ_FLAG", "CROP", "crop_for_centre", "crop_module_map")
    bad = _failed_names(R, need)
    if bad:
        R.skip("geometry", f"fix {', '.join(bad)} first (interface checks above)")
        return None
    flag = float(det.DAQ_FLAG)
    # module_valid
    try:
        mv = np.asarray(det.module_valid())
    except Exception as e:  # noqa: BLE001
        R.fail("module_valid()", _err(e))
        return None
    if mv.ndim != 2 or mv.dtype != bool:
        R.fail("module_valid()", f"must return a 2-D bool array (one module), not {mv.dtype} {mv.shape}")  # fmt: skip
        return None
    mshape = mv.shape
    try:
        mv2 = np.asarray(det.module_valid(mshape))
        same = mv2.shape == mshape and np.array_equal(mv2, mv)
    except Exception as e:  # noqa: BLE001
        R.fail("module_valid(shape)", f"module_valid({mshape}): {_err(e)}")
        return None
    if not mv.any():
        R.fail("module_valid()", "no valid pixel")
        return None
    R.ok("module_valid()", f"module {mshape[0]} x {mshape[1]}, {mv.mean():.1%} valid pixels")
    if not same:
        R.fail("module_valid(shape)", f"module_valid({mshape}) differs from module_valid(): the "
                                      "steps call both, with the module shape of read_shot")  # fmt: skip
    # assemble: shape, dtype, all-ones stack
    try:
        ones = np.ones((N_MODULES, *mshape), np.float32)
        fr = np.asarray(det.assemble(ones))
    except Exception as e:  # noqa: BLE001
        R.fail("assemble", f"assemble(stack of {N_MODULES} x {mshape[0]} x {mshape[1]} float32): "
                           f"{_err(e)} (the steps hold {N_MODULES} modules per shot)")  # fmt: skip
        return None
    if fr.ndim != 2:
        R.fail("assemble", f"must return a 2-D frame, not shape {fr.shape}")
        return None
    if fr.dtype != np.float32:
        R.fail("assemble dtype", f"{fr.dtype}: return float32 (NaN where invalid)")
    else:
        R.ok("assemble shape and dtype", f"({N_MODULES}, {mshape[0]}, {mshape[1]}) -> "
                                         f"{fr.shape[0]} x {fr.shape[1]} float32")  # fmt: skip
    nfin = int(np.isfinite(fr).sum())
    want = N_MODULES * int(mv.sum())
    if nfin == want:
        R.ok("valid pixels", f"{nfin} finite frame pixels = {N_MODULES} x {int(mv.sum())} valid module pixels")  # fmt: skip
    else:
        R.fail("valid pixels", f"{nfin} finite frame pixels, expected {want} ({N_MODULES} x the "
                               f"{int(mv.sum())} valid pixels of module_valid); see the next checks")  # fmt: skip
    # unique ids: one module at a time
    try:
        fshape, maps, problems = _module_maps(det, mshape, flag)
    except Exception as e:  # noqa: BLE001
        R.fail("pixel mapping", _err(e))
        return None
    for p in problems:
        R.fail("pixel values", p)
    if not problems:
        R.ok("pixel values", "assemble copies the module values unchanged")
    cover = (maps >= 0).sum(0)
    owner = np.where(cover == 1, np.argmax(maps >= 0, axis=0), -1)
    owner = np.where(cover > 1, -2, owner)
    ok_map = True
    flat_valid = mv.ravel()
    for m in range(N_MODULES):
        idx = maps[m][maps[m] >= 0]
        u, cnt = np.unique(idx, return_counts=True)
        inval = int((~flat_valid[u]).sum())
        missing = int(flat_valid.sum() - flat_valid[u].sum())
        dup = int((cnt > 1).sum())
        msg = []
        if missing:
            msg.append(f"{missing} of its {int(flat_valid.sum())} valid pixels are not in the frame: placed "
                       "(partly) outside the frame, dropped, or overwritten by a module placed on top of it "
                       "(overlap, e.g. two modules at one position)")  # fmt: skip
        if dup:
            msg.append(f"{dup} pixels appear more than once in the frame")
        if inval:
            msg.append(f"{inval} invalid pixels (module_valid False) are not NaN")
        if msg:
            ok_map = R.fail(f"module {m} mapping", "; ".join(msg))
    nover = int((cover > 1).sum())
    if nover:
        pairs = sorted({tuple(np.nonzero(maps[:, r, c] >= 0)[0].tolist())
                        for r, c in zip(*np.nonzero(cover > 1))})[:6]  # fmt: skip
        ok_map = R.fail("overlaps", f"{nover} frame pixels receive pixels of several modules "
                                    f"(modules {', '.join('+'.join(map(str, p)) for p in pairs)}): "
                                    "check the module positions")  # fmt: skip
    if ok_map:
        R.ok("pixel mapping", "every valid module pixel lands in exactly one frame pixel, no "
                              "overlap, invalid pixels NaN")  # fmt: skip
    # the no-data flag and NaN
    rng = np.random.default_rng(0)
    test = np.ones((N_MODULES, *mshape), np.float32)
    sel = (rng.random(test.shape) < 0.01) & mv[None]
    nan_sel = (rng.random(test.shape) < 0.005) & mv[None] & ~sel
    test[sel], test[nan_sel] = flag, np.nan
    try:
        ft = np.asarray(det.assemble(test))
        one = (owner >= 0) & np.isfinite(fr)  # frame pixels of exactly one module pixel
        own = np.clip(owner, 0, None)
        loc = np.take_along_axis(maps, own[None], 0)[0].clip(0)
        src = (sel | nan_sel)[own, loc // mshape[1], loc % mshape[1]]
        kept = int((one & src & np.isfinite(ft)).sum())
        lost = int((one & ~src & ~np.isfinite(ft)).sum())
        if kept or lost:
            R.fail("no-data flag", f"{kept} pixels equal to DAQ_FLAG ({flag:g}) or NaN are not NaN in the frame, "
                                   f"{lost} other pixels became NaN: assemble must set exactly the pixels equal to "
                                   "DAQ_FLAG and NaN pixels to NaN (the steps mask pixels by setting them to DAQ_FLAG)")  # fmt: skip
        else:
            R.ok("no-data flag", f"pixels with DAQ_FLAG ({flag:g}) or NaN become NaN")
    except Exception as e:  # noqa: BLE001
        R.fail("no-data flag", _err(e))
    # CROP inside the frame, crop_for_centre, crop_module_map
    H, W = fshape
    r0, c0, w = (int(x) for x in det.CROP)
    if r0 < 0 or c0 < 0 or r0 + w > H or c0 + w > W:
        R.fail("CROP", f"({r0}, {c0}, {w}) leaves the {H} x {W} frame: put the crop around the beam inside the frame")  # fmt: skip
    else:
        share = float((owner[r0 : r0 + w, c0 : c0 + w] >= 0).mean())
        (R.ok if share > 0.5 else R.warn)("CROP", f"inside the frame, {share:.0%} valid pixels"
                                          + ("" if share > 0.5 else "; is it around the beam?"))  # fmt: skip
    cr, cc = r0 + w / 2, c0 + w / 2
    try:
        d0 = tuple(det.crop_for_centre(cr, cc))
        if len(d0) != 3 or int(d0[2]) != CROP_W:
            R.fail("crop_for_centre", f"crop_for_centre(row, col) returned {d0}: the defaults must give the 2 x 2 crop (w = {CROP_W}, binning = 2)")  # fmt: skip
        bad = []
        for b in (1, 2, 3, 4):
            for dr, dc in ((0.0, 0.0), (0.5, -0.5), (3.0, 7.5), (-10.5, 4.0)):
                row, col = cr + dr, cc + dc
                c = det.crop_for_centre(row, col, w=512 * b, binning=b)
                if len(c) != 3 or not all(isinstance(x, (int, np.integer)) for x in c):
                    bad.append(f"returned {c!r}, not three integers")
                    break
                j = 512 // 2
                pr, pc = c[0] + b * j + (b - 1) / 2, c[1] + b * j + (b - 1) / 2
                if c[2] != 512 * b or abs(pr - row) > 0.5 or abs(pc - col) > 0.5:
                    bad.append(f"binning {b}, centre ({row}, {col}) -> {tuple(int(x) for x in c)}: bin 256 at ({pr}, {pc})")  # fmt: skip
        if bad:
            R.fail("crop_for_centre", "the centre must fall on bin 256 of the binned crop to "
                                      "half a pixel; " + "; ".join(bad[:3]))  # fmt: skip
        else:
            R.ok("crop_for_centre", "puts the centre on bin 256 of the binned crop (binnings 1-4)")
    except Exception as e:  # noqa: BLE001
        R.fail("crop_for_centre", _err(e))
    for b in (2, 1, 3, 4):
        try:
            crop = (
                (r0, c0, w)
                if b == 2
                else tuple(int(x) for x in det.crop_for_centre(cr, cc, w=512 * b, binning=b))
            )
        except Exception:  # noqa: BLE001  (reported by the crop_for_centre check above)
            continue
        inside = crop[0] >= 0 and crop[1] >= 0 and crop[0] + crop[2] <= H and crop[1] + crop[2] <= W
        name = f"crop_module_map({b}, {crop})"
        try:
            mm = np.asarray(det.crop_module_map(b, crop))
        except Exception as e:  # noqa: BLE001
            (R.fail if inside else R.warn)(name, _err(e) + ("" if inside else "; the crop leaves the frame, so caches at this binning would fail"))  # fmt: skip
            continue
        ref, mixed = _reference_module_map(np.where(owner == -2, -1, owner), crop, b)
        if mm.shape != ref.shape or not np.issubdtype(mm.dtype, np.integer):
            R.fail(name, f"returned {mm.dtype} {mm.shape}: return integers of shape {ref.shape} (512 x 512)")  # fmt: skip
            continue
        wrong = int(((mm >= 0) & (ref >= 0) & (mm != ref)).sum() + ((mm >= 0) & mixed).sum())
        out_range = int(((mm < -1) | (mm >= N_MODULES)).sum())
        lost = int(((mm == -1) & (ref >= 0)).sum())
        if wrong or out_range:
            R.fail(name, f"{wrong} bins name another module than assemble puts there, {out_range} values outside -1..{N_MODULES - 1}")  # fmt: skip
        elif lost > 0.01 * ref.size:
            R.warn(name, f"{lost} bins of whole module pixels are marked -1 (gap): they are lost")
        else:
            R.ok(name, f"agrees with assemble ({int((mm >= 0).sum())} module bins, {int((mm < 0).sum())} gap bins)")  # fmt: skip
    geo = {"shape": fshape, "module_shape": mshape, "owner": owner, "maps": maps}
    try:
        geo["footprints"] = _footprints(owner)
    except Exception:  # noqa: BLE001  (scipy missing: no boundaries drawn)
        geo["footprints"] = [None] * N_MODULES
    R.info.update(frame_shape=list(fshape), module_shape=list(mshape), modules=N_MODULES,
                  crop=[r0, c0, w], valid_share=float((owner >= 0).mean()))  # fmt: skip
    if out:
        try:
            p = os.path.join(out, "layout.png")
            plot_layout(geo, (r0, c0, w), p)
            R.images["layout"] = p
            R.ok("layout.png", p)
        except Exception as e:  # noqa: BLE001
            R.warn("layout.png", _err(e))
    return geo


# ---- figures ----------------------------------------------------------------------------------
COLORS = ("#2563eb", "#d97706", "#16a34a", "#dc2626", "#9333ea", "#0891b2", "#be185d", "#4d7c0f",
          "#a16207", "#475569")  # fmt: skip


def _orientation(geo, m):
    """Frame positions of module m's raw pixel near (0, 0) and of a pixel further along its row."""
    H, W = geo["module_shape"]
    mp = geo["maps"][m]
    fin = mp >= 0
    if not fin.any():
        return None
    rr, cc = mp[fin] // W, mp[fin] % W
    fr, fc = np.nonzero(fin)
    i0 = np.argmin(rr + cc)
    row0 = rr[i0]
    on = rr == row0
    i1 = np.nonzero(on)[0][np.argmin(np.abs(cc[on] - (cc[i0] + W // 3)))]
    return (fr[i0], fc[i0]), (fr[i1], fc[i1])


def _draw_modules(ax, geo, colour="k", labels=True):
    for m, fp in enumerate(geo["footprints"]):
        if fp is not None:
            ax.contour(fp.astype(np.float32), levels=[0.5], colors=[colour], linewidths=0.8)
        if labels:
            o = _orientation(geo, m)
            if o is None:
                continue
            fin = geo["maps"][m] >= 0
            rr, cc = np.nonzero(fin)
            ax.text(cc.mean(), rr.mean(), str(m), ha="center", va="center", fontsize=15,
                    weight="bold", color="#111827",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))  # fmt: skip
            (r0, c0), (r1, c1) = o
            ax.plot([c0], [r0], "o", ms=6, color="#111827", mec="white")
            ax.annotate("", xy=(c1, r1), xytext=(c0, r0),
                        arrowprops=dict(arrowstyle="->", color="#111827", lw=1.5))  # fmt: skip


def plot_layout(geo, crop, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    owner = geo["owner"]
    H, W = owner.shape
    img = np.where(owner >= 0, owner + 2, np.where(owner == -2, 1, 0))
    cmap = ListedColormap(
        ["#f1f5f9", "#000000", *[COLORS[m % len(COLORS)] for m in range(N_MODULES)]]
    )
    fig, ax = plt.subplots(figsize=(8, 8 * H / W + 0.6), dpi=110)
    ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=N_MODULES + 1.5, interpolation="nearest", alpha=0.55)
    _draw_modules(ax, geo)
    r0, c0, w = crop
    ax.add_patch(
        plt.Rectangle((c0 - 0.5, r0 - 0.5), w, w, fill=False, ls="--", lw=1.2, ec="#111827")
    )
    ax.set_title(f"Module layout, {H} x {W} frame (dashed: CROP; dot: raw pixel (0, 0); arrow: raw columns)",
                 fontsize=9)  # fmt: skip
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_mean(geo, mean, crop, centre, nominal, score, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = mean.shape
    lo = np.nanpercentile(mean[np.isfinite(mean) & (mean > 0)], 50) if np.any(mean > 0) else 1e-3
    x = np.log10(np.clip(mean, lo, None))
    cm = plt.get_cmap("magma").with_extremes(bad="#94a3b8")
    fig, ax = plt.subplots(figsize=(8, 8 * H / W + 0.6), dpi=110)
    im = ax.imshow(x, cmap=cm, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="log10 mean photons per pixel")
    _draw_modules(ax, geo, colour="#22d3ee", labels=False)
    for m in range(N_MODULES):
        fin = geo["maps"][m] >= 0
        if fin.any():
            rr, cc = np.nonzero(fin)
            ax.text(
                cc.mean(), rr.mean(), str(m), ha="center", va="center", fontsize=12, color="#22d3ee"
            )
    r0, c0, w = crop
    ax.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), w, w, fill=False, ls="--", lw=1, ec="white"))
    ax.plot([nominal[1]], [nominal[0]], "x", ms=9, mew=1.2, color="white")
    if centre is not None:
        ax.plot([centre[1]], [centre[0]], "+", ms=22, mew=2, color="#4ade80")
    t = (
        f"Mean of the shots read (log scale); + beam centre {centre[0]:.1f}, {centre[1]:.1f}"
        if centre
        else "Mean of the shots read (log scale)"
    )
    ax.set_title(
        t + (f"; symmetry {score:.2f}" if score is not None else "") + "; x CROP centre", fontsize=9
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ---- layer 3: one real run --------------------------------------------------------------------
@contextlib.contextmanager
def _as_pipeline_detector(path, det):
    """``workbench.lib.paths.detector()`` is the checked code meanwhile (for workbench.lib.onsite)."""
    from workbench.lib import paths as P

    old = P.DETECTOR, P._DET
    P.DETECTOR, P._DET = path, det
    try:
        yield
    finally:
        P.DETECTOR, P._DET = old


def symmetry(img, centre, owner, window):
    """Pearson correlation of log(1 + img) with its 180-degree rotation about ``centre`` (half
    pixels), overall and per module, over the pixel pairs in ``window`` (r0, c0, w) both valid."""
    H, W = img.shape
    tr, tc = int(round(2 * centre[0])), int(round(2 * centre[1]))
    r0, c0, w = window
    rr, cc = np.mgrid[max(r0, 0) : min(r0 + w, H), max(c0, 0) : min(c0 + w, W)]
    mr, mc = tr - rr, tc - cc
    inside = (mr >= 0) & (mr < H) & (mc >= 0) & (mc < W)
    rr, cc, mr, mc = rr[inside], cc[inside], mr[inside], mc[inside]
    a, b = img[rr, cc], img[mr, mc]
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = np.log1p(np.clip(a, 0, None)), np.log1p(np.clip(b, 0, None))

    def corr(sel):
        if sel.sum() < 500:
            return None
        x, y = a[sel], b[sel]
        sx, sy = x.std(), y.std()
        return (
            float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))
            if sx > 0 and sy > 0
            else None
        )

    own = owner[rr, cc]
    per = {m: corr(ok & (own == m)) for m in range(N_MODULES)}
    return corr(ok), per


def check_run(det, path, geo, R: Report, raw, series, run, shots, out) -> None:
    R.start("run", f"Real run: {series} run {run} (read only)")
    if geo is None:
        R.skip("real run", "needs the geometry (assemble, module_valid) to work first")
        return
    need = ("run_dir", "positions", "chip_file", "shot_keys", "pulse_id", "read_shot", "CHIPS")
    bad = _failed_names(R, need)
    if bad:
        R.skip("real run", f"fix {', '.join(bad)} first (interface checks above)")
        return
    import h5py

    try:
        import hdf5plugin  # noqa: F401  (compressed raw data)
    except ImportError:
        pass
    from workbench.lib import onsite as O

    try:
        d = det.run_dir(raw, series, int(run))
    except Exception as e:  # noqa: BLE001
        R.fail("run_dir", _err(e))
        return
    if d is None or not os.path.isdir(str(d)):
        R.fail("run_dir", f"no run directory for series {series!r} run {run} under {raw!r} "
                          f"(returned {d!r}): check the directory pattern in run_dir and the series name of the run log")  # fmt: skip
        return
    R.ok("run_dir", str(d))
    try:
        pos = list(det.positions(d))
    except Exception as e:  # noqa: BLE001
        R.fail("positions", _err(e))
        return
    if not pos:
        R.fail("positions", f"no files (positions) found in {d}")
        return
    missing = []
    for p in pos:
        for c in det.CHIPS:
            f = det.chip_file(d, c, p)
            if not os.path.isfile(f):
                missing.append(f"chip {c}, position {p}: {f}")
    if missing:
        R.fail("chip_file", f"{len(missing)} file(s) missing, e.g. " + "; ".join(missing[:3]))
        return
    R.ok(
        "positions / chip_file",
        f"{len(pos)} position(s) x {len(det.CHIPS)} chip file(s), all present",
    )
    items, errs = [], []
    for p in pos:
        try:
            with h5py.File(det.chip_file(d, det.CHIPS[0], p), "r") as h:
                items += [(p, str(k)) for k in det.shot_keys(h)]
        except Exception as e:  # noqa: BLE001
            errs.append(f"{p}: {_err(e)}")
    if errs:
        R.fail("shot_keys", "; ".join(errs[:3]))
    if not items:
        R.fail("shot_keys", "no shots found")
        return
    keys = [k for _, k in items]
    if len(set(items)) != len(items):
        R.fail("shot_keys", "the same shot key appears twice in one file")
    else:
        R.ok("shot_keys", f"{len(items)} shots")
    try:
        pids = [det.pulse_id(k) for k in keys]
        num = (
            [int(str(x)) for x in pids]
            if all(str(x).strip().lstrip("-").isdigit() for x in pids)
            else None
        )
        seq = num if num is not None else [str(x) for x in pids]
        dup = len(seq) - len(set(seq))
        dec = sum(1 for a, b in zip(seq, seq[1:]) if b <= a)
        if dup:
            R.fail("pulse_id", f"{dup} repeated pulse id(s): pulse_id must identify each shot")
        elif dec:
            R.fail("pulse_id", f"{dec} place(s) where the pulse id does not increase: positions and "
                               "shot_keys must list the shots in acquisition order")  # fmt: skip
        else:
            R.ok("pulse_id", f"unique and increasing ({seq[0]} ... {seq[-1]})"
                 + ("" if num is not None else "; compared as text (not integers)"))  # fmt: skip
    except Exception as e:  # noqa: BLE001
        R.fail("pulse_id", _err(e))
    # read the shots (spread over the run)
    sel = np.unique(np.linspace(0, len(items) - 1, min(int(shots), len(items))).round().astype(int))
    pick = [items[i] for i in sel]
    with _as_pipeline_detector(path, det):
        try:
            t0 = time.time()
            frames = O.read_modules(d, pick)
            R.ok("read_shot", f"{len(frames)} shots read in {time.time() - t0:.1f} s (shots {', '.join(map(str, sel.tolist()))})")  # fmt: skip
        except Exception as e:  # noqa: BLE001
            R.fail("read_shot", _err(e))
            return
        mshape = tuple(geo["module_shape"])
        bad = [f"shot {s}: {np.asarray(f).dtype} {np.shape(f)}" for s, f in zip(sel, frames)
               if np.shape(f) != (N_MODULES, *mshape) or np.asarray(f).dtype != np.float32]  # fmt: skip
        if bad:
            R.fail("read_shot output", f"must be ({N_MODULES}, {mshape[0]}, {mshape[1]}) float32 "
                                       f"(module_valid's shape): " + "; ".join(bad[:3]))  # fmt: skip
            return
        mv = np.asarray(det.module_valid())
        st = np.stack(frames)
        flag = float(det.DAQ_FLAG)
        isflag, nonfin = st == flag, ~np.isfinite(st)
        good = mv[None, None] & ~isflag & ~nonfin
        vals = st[good]
        share_flag = float(isflag[:, :, mv].mean())
        R.info.update(raw_dtype=str(st.dtype), raw_min=float(vals.min()) if vals.size else None,
                      raw_max=float(vals.max()) if vals.size else None,
                      daq_flag_share=share_flag, nonfinite_share=float(nonfin[:, :, mv].mean()))  # fmt: skip
        R.ok("raw values", f"float32, valid values {vals.min():.4g} ... {vals.max():.4g} "
                           f"(median {np.median(vals[::97]):.4g}); DAQ_FLAG ({flag:g}) on {share_flag:.2%} "
                           f"and non-finite on {nonfin[:, :, mv].mean():.2%} of the valid pixels")  # fmt: skip
        per_mod_flag = isflag[:, :, mv].mean((0, 2))
        if share_flag > 0.5:
            R.warn(
                "raw values", f"most pixels carry DAQ_FLAG: is DAQ_FLAG ({flag:g}) the right value?"
            )
        for m in np.nonzero(per_mod_flag > 0.9)[0]:
            R.warn(
                f"module {m}",
                f"{per_mod_flag[m]:.0%} of its pixels carry DAQ_FLAG (no data from this module?)",
            )
        # photons as step 2b: the run's module offsets, its first photon peak, the bad-value cut
        try:
            off = O.module_offsets(frames)
            gain, s0 = O.estimate_gain(frames, off)
        except Exception as e:  # noqa: BLE001
            R.fail("photons", _err(e))
            return
        if not np.isfinite(gain) or gain <= 0:
            R.warn(
                "gain",
                "no photon peak found in the shots read; raw units minus the module offsets are used",
            )
            gain, s0 = 1.0, s0
        else:
            R.ok(
                "gain",
                f"{gain:.4g} raw per photon (first photon peak of the shots read), zero-photon sigma {s0:.3g}",
            )
        R.info.update(module_offsets=[float(x) for x in off], gain=float(gain))
        ph = [O.photon_frame(m, off, gain, 10 * s0) for m in frames]
    with warnings.catch_warnings():  # pixels without data in every shot: NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(np.stack(ph), 0) if ph else None
    r0, c0, w = (int(x) for x in det.CROP)
    nominal = (r0 + w // 2, c0 + w // 2)
    lit = [np.nansum(f > 0.5) for f in ph]
    order = np.argsort(lit)[::-1][: min(3, len(ph))]
    if R.echo:
        print(
            "....  estimating the beam centre (Friedel symmetry of the brightest shots) ...",
            flush=True,
        )
    h = w // 2
    cents = []
    for i in order:
        f = ph[i]
        x = np.full((w, w), np.nan, np.float32)
        H, W = f.shape
        a0, b0 = nominal[0] - h, nominal[1] - h
        ra, ca, rb, cb = max(a0, 0), max(b0, 0), min(a0 + w, H), min(b0 + w, W)
        x[ra - a0 : rb - a0, ca - b0 : cb - b0] = f[ra:rb, ca:cb]
        if np.isfinite(x).sum() < 1000:
            continue
        try:
            dr, dc = O.friedel_centre(np.log1p(np.clip(x, 0, None)))
            cents.append((nominal[0] + dr, nominal[1] + dc))
        except Exception as e:  # noqa: BLE001
            R.warn("beam centre", f"shot {sel[i]}: {_err(e)}")
    centre, score = None, None
    if not cents:
        R.fail("beam centre", "no shot gave a centre (no valid pixels around the CROP centre?)")
    else:
        v = np.array(cents)
        centre = (float(np.median(v[:, 0])), float(np.median(v[:, 1])))
        spread = float(np.max(np.hypot(v[:, 0] - centre[0], v[:, 1] - centre[1])))
        R.info.update(
            beam_centre=list(centre), beam_centre_shots=[list(map(float, c)) for c in cents]
        )
        msg = (f"({centre[0]:.1f}, {centre[1]:.1f}) in frame pixels, median of {len(cents)} brightest shot(s) "
               f"(largest distance {spread:.1f} px); CROP centre {nominal}")  # fmt: skip
        far = max(abs(centre[0] - nominal[0]), abs(centre[1] - nominal[1]))
        if far > w / 4:
            R.warn("beam centre", msg + f": {far:.0f} px from the CROP centre; centre CROP on the beam "
                                        "(or the geometry is wrong)")  # fmt: skip
        else:
            R.ok("beam centre", msg)
        score, per = symmetry(mean, centre, geo["owner"], (r0, c0, w))
        R.info.update(symmetry=score, symmetry_modules={str(k): v for k, v in per.items()})
        pm = {m: s for m, s in per.items() if s is not None}
        txt = ", ".join(f"{m}: {s:.2f}" for m, s in pm.items())
        if score is None:
            R.warn("symmetry", "too few pixel pairs about the centre to score the symmetry")
        elif score < SYMMETRY_WARN:
            R.warn("symmetry", f"{score:.2f} (Friedel correlation of the mean frame about the centre; "
                               f"below {SYMMETRY_WARN}: modules misplaced, flipped or rotated? Weak or few shots also lower it: "
                               f"read more with --shots) per module {txt}")  # fmt: skip
        else:
            R.ok(
                "symmetry",
                f"{score:.2f} (Friedel correlation of the mean frame about the centre); per module {txt}",
            )
        if len(pm) >= 3:
            med = float(np.median(list(pm.values())))
            for m, s in pm.items():
                if s < med - MODULE_SYMMETRY_DROP:
                    R.warn(f"module {m} symmetry", f"{s:.2f} against {med:.2f} for the modules' median: "
                                                   "check this module's position and orientation in assemble")  # fmt: skip
    if out and mean is not None:
        try:
            p = os.path.join(out, "mean_frame.png")
            plot_mean(geo, mean, (r0, c0, w), centre, nominal, score, p)
            R.images["mean_frame"] = p
            R.ok("mean_frame.png", p)
        except Exception as e:  # noqa: BLE001
            R.warn("mean_frame.png", _err(e))


# ---- entry points -----------------------------------------------------------------------------
def CheckDetector(code: str, raw_dir: str | None = None, series: str | None = None,
                  run: int | None = None, shots: int = 8, out: str | None = None,
                  echo: bool = False) -> dict:  # fmt: skip
    """Check a detector code.

    Parameters
    ----------
    code : str
        The detector code: a file path or the name of a bundled code.
    raw_dir : str or None
        The raw-data directories (several separated by ``os.pathsep``); with ``series`` and
        ``run``, the real-run layer runs (read only).
    series : str or None
        The run's series (the run log's series, as ``run_dir`` receives it).
    run : int or None
        The run number.
    shots : int
        Shots read from the run, spread over it.
    out : str or None
        Directory of ``layout.png`` and ``mean_frame.png`` (None: no images).
    echo : bool
        Print the lines as they come.

    Returns
    -------
    dict
        ``{"code", "ok", "checks": [{layer, name, status, message}], "info", "images"}``; ``ok``
        is True when no check failed.
    """
    R = Report(echo)
    path = code_file(code)
    R.start("interface", f"Detector code {path}")
    det = None
    if not os.path.isfile(path):
        R.fail("file", f"not found: {path} (a file path, or a bundled name: "
                       f"{', '.join(bundled())})")  # fmt: skip
    else:
        try:
            det = load_code(path)
            R.ok("import", os.path.basename(path))
        except Exception as e:  # noqa: BLE001
            R.fail("import", f"the file does not import: {_err(e)}")
    if det is not None:
        check_interface(det, R)
        geo = None
        try:
            geo = check_geometry(det, R, out)
        except Exception as e:  # noqa: BLE001
            R.fail("geometry", f"unexpected error: {_err(e)}")
        if raw_dir and series and run not in (None, ""):
            try:
                check_run(det, path, geo, R, raw_dir, series, int(run), shots, out)
            except Exception as e:  # noqa: BLE001
                R.fail("real run", f"unexpected error: {_err(e)}")
        else:
            R.start("run", "Real run")
            R.skip(
                "real run", "give the raw-data directory, a series and a run to read one real run"
            )
    n = {s: sum(c["status"] == s for c in R.checks) for s in ("PASS", "FAIL", "WARN", "SKIP")}
    ok = n["FAIL"] == 0
    if echo:
        print(f"\n{'OK' if ok else 'NOT OK'}: {n['PASS']} passed, {n['FAIL']} failed, "
              f"{n['WARN']} warning(s), {n['SKIP']} skipped", flush=True)  # fmt: skip
    return {
        "code": path,
        "ok": ok,
        "counts": n,
        "checks": R.checks,
        "info": R.info,
        "images": R.images,
    }


def bundled() -> list[str]:
    """The bundled detector codes' names (not this checker or the template)."""
    return sorted(
        f[:-3] for f in os.listdir(HERE) if f.endswith(".py") and f not in NOT_DETECTOR_CODES
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "code",
        help="the detector code: a file path or a bundled name (" + ", ".join(bundled()) + ")",
    )
    ap.add_argument(
        "--raw-dir",
        default=None,
        help="raw-data directories (os.pathsep-separated): with --series and --run, check one real run",
    )
    ap.add_argument("--series", default=None, help="the run's series (as in the run log)")
    ap.add_argument("--run", type=int, default=None, help="the run number")
    ap.add_argument("--shots", type=int, default=8, help="shots read from the run (default 8)")
    ap.add_argument(
        "--out",
        default="detector_check",
        help="directory of layout.png and mean_frame.png (default ./detector_check)",
    )
    ap.add_argument("--json", default=None, help="also write the report as JSON to this file")
    a = ap.parse_args(argv)
    if (a.series is None) != (a.run is None) or (a.raw_dir is None and a.series is not None):
        ap.error("the real-run check needs --raw-dir, --series and --run together")
    rep = CheckDetector(a.code, a.raw_dir, a.series, a.run, a.shots, a.out, echo=True)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        tmp = a.json + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rep, f, indent=1)
        os.replace(tmp, a.json)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
