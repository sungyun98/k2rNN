"""JUNGFRAU 4M at PAL-XFEL (CXI), detector code v3: 2025A-2026B, raw chips -> 2204 x 2120.

Detector code for CDI Workbench (``CDI_DETECTOR``, or "Detector code" in the GUI's Data
section). The PAL-XFEL JUNGFRAU 4M codes:

==================  ===========  =============================  ========================
file                period       raw files                      frame
==================  ===========  =============================  ========================
jf4m_palxfel_v1.py  2020A-2023B  one stacked file per position  pinwheel, 2129 x 2129
jf4m_palxfel_v2.py  2024A-2024B  one file per chip              pinwheel, 2129 x 2129
jf4m_palxfel_v3.py  2025A-2026B  one file per chip              two columns, 2204 x 2120
==================  ===========  =============================  ========================

A detector code provides ``CHIPS``, ``DAQ_FLAG``, ``CROP``, ``module_valid``, ``assemble``,
``crop_for_centre``, ``crop_module_map``, ``run_dir``, ``positions``, ``chip_file``, ``shot_keys``,
``pulse_id`` and ``read_shot``; another detector or facility provides the same names in its own
file.

Geometry: two columns of four unrotated 514 x 1030 modules, the right column 40 pixels lower than
the left (2204 x 2120), with the double pixels and the module borders masked.

Raw layout: ``<series>_<run:05d>_DIR`` (or ``<series>_scan<run:05d>_DIR``) / ``jungfrau9M_img`` /
``jfchip_NN`` / one HDF5 file per position, the shots in ``data/<timestamp>_<pulse id>``
(512 x 1024 float32 each). The 4M is chips 10-17 of the "9M" canvas (a 5M in chips 00-09) or chips
11-18 of the "9.5M" canvas (a 5M in 00-09, a 0.5M in 10). A run directory with ``jfchip_18`` is
read as 9.5M, so one file serves the whole period.

Invalid pixels (module borders, double pixels, raw value -200000 flagged by the DAQ) are NaN.
"""

import os

import numpy as np

DAQ_FLAG = -200000.0  # raw value of pixels flagged by the DAQ
SHAPE = (2204, 2120)
# 1024 x 1024 crop around the beam, between the module columns below modules 2-3
# (``crop_for_centre(1105, 1043)``); caches store their own crop
CROP = (592, 530, 1024)


def module_valid(shape=(512, 1024)) -> np.ndarray:
    """Valid pixels of one 512 x 1024 module: no 2-pixel border, no double pixels."""
    v = np.ones(shape, bool)
    v[:, :2] = v[:, -2:] = v[:2, :] = v[-2:, :] = False
    for c in (256, 512, 768):
        v[:, c - 1 : c + 1] = False
    v[255:257, :] = False
    return v


def _arrange(img: np.ndarray, fill: float) -> np.ndarray:
    """One 512 x 1024 module -> 514 x 1030 with the 2-pixel gaps between its 8 chips."""
    c = np.full((514, 1030), fill, dtype=img.dtype)
    for r0, rr in ((0, 0), (258, 256)):
        for k in range(4):
            c[r0 : r0 + 256, 258 * k : 258 * k + 256] = img[rr : rr + 256, 256 * k : 256 * k + 256]
    return c


# (first row, first column) of the 4M's modules 0..7 (514 x 1030 each, unrotated)
_PLACE = (
    (0, 41),
    (40, 1080),
    (550, 41),
    (590, 1080),
    (1100, 0),
    (1140, 1039),
    (1650, 0),
    (1690, 1039),
)


def assemble(modules: np.ndarray) -> np.ndarray:
    """(8, 512, 1024) raw 4M modules -> (2204, 2120) float32 frame, NaN where invalid."""
    valid = module_valid()
    out = np.full(SHAPE, np.nan, np.float32)
    for m, (r0, c0) in zip(modules, _PLACE):
        x = np.where(valid & (m != DAQ_FLAG), m, np.nan).astype(np.float32)
        out[r0 : r0 + 514, c0 : c0 + 1030] = _arrange(x, np.nan)
    return out


def crop_for_centre(
    row: float, col: float, w: int = 1024, binning: int = 2
) -> tuple[int, int, int]:
    """Crop (r0, c0, w) that puts the beam centre (frame pixel, half-pixel steps) at the centre of bin
    w / (2 binning) of the binned crop (index 256 of a 512 grid), as close as integer pixels allow."""
    j = w // binning // 2
    off = binning * j + (binning - 1) / 2
    return int(np.floor(row - off)), int(np.floor(col - off)), w


def crop_module_map(binning: int = 2, crop: tuple | None = None) -> np.ndarray:
    """Module index (0-7) of every bin of a crop (default ``CROP``) binned ``binning`` x ``binning``
    (-1 where the bin's pixels do not all belong to one module, e.g. on gaps)."""
    mods = np.stack([np.full((512, 1024), m + 1, np.float32) for m in range(8)])
    fr = np.nan_to_num(assemble(mods), nan=0.0)
    r0, c0, w = CROP if crop is None else crop
    c = fr[r0 : r0 + w, c0 : c0 + w].reshape(w // binning, binning, w // binning, binning)
    mn, mx = c.min((1, 3)), c.max((1, 3))
    return np.where((mn == mx) & (mn > 0), mn - 1, -1).astype(int)


# ---- raw-file layout: one file per chip and position -------------------------------------------------------
# the 4M's modules 0..7; ``chip_file`` maps them to jfchip_10..17 (9M) or 11..18 (9.5M)
CHIPS = tuple(range(8))
RUN_DIRS = ("{series}_{run:05d}_DIR", "{series}_scan{run:05d}_DIR")
DET_DIR = "jungfrau9M_img"
CHIP_DIR = "jfchip_{chip:02d}"


def first_chip(d: str) -> int:
    """The 4M's first chip in run directory ``d``: 11 for the 9.5M canvas (``jfchip_18`` present), else 10."""
    return 11 if os.path.isdir(os.path.join(d, DET_DIR, CHIP_DIR.format(chip=18))) else 10


def run_dir(raw: str, series: str, run: int) -> str | None:
    """The run's directory under the raw data directory (several separated by os.pathsep: the first that
    has it), or None."""
    for base in [x for x in raw.split(os.pathsep) if x]:
        for pat in RUN_DIRS:
            d = os.path.join(base, pat.format(series=series, run=run))
            if os.path.isdir(os.path.join(d, DET_DIR, CHIP_DIR.format(chip=first_chip(d)))):
                return d
    return None


def chip_file(d: str, chip: int, pos: str) -> str:
    """The file of the 4M's module ``chip`` (0-7) at position ``pos``."""
    return os.path.join(d, DET_DIR, CHIP_DIR.format(chip=first_chip(d) + chip), pos)


def positions(d: str) -> list[str]:
    """The run's files (positions) in acquisition order."""
    return sorted(os.listdir(os.path.dirname(chip_file(d, 0, "x"))))


def shot_keys(h5) -> list[str]:
    """The shots (dataset keys) of one open chip file, in acquisition order."""
    return list(h5["data"].keys())


def pulse_id(key: str) -> str:
    """The pulse id in a shot's dataset key (PAL-XFEL: <timestamp>_<pulse id>)."""
    return key.rsplit("_", 1)[-1]


def read_shot(files: list, key: str) -> np.ndarray:
    """(8, 512, 1024) float32 raw modules of one shot from the open chip files (one per module, ``CHIPS``)."""
    arrs = []
    for m, f in enumerate(files):
        if key not in f["data"]:
            raise KeyError(
                f"missing in {os.path.basename(os.path.dirname(f.filename))} (4M module {m})"
            )
        x = f["data"][key][()]
        if x.shape != (512, 1024):
            raise ValueError(f"4M module {m}: shape {x.shape}")
        arrs.append(x)
    return np.stack(arrs).astype(np.float32)
