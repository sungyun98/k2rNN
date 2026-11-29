"""JUNGFRAU 4M at PAL-XFEL (CXI), detector code v1: 2020A-2023B, stacked files -> 2129 x 2129.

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

Geometry: the "pinwheel" 4M (eight 514 x 1030 modules around a central hole) with the double
pixels and the module borders masked.

Raw layout: ``<series>_<run:05d>_DIR`` (or ``<series>_scan<run:05d>_DIR``) /
``jungfrau{5M,9M,4M}_img`` / one HDF5 file per position, one dataset per shot at the file root
(key ``<timestamp>_<pulse id>``): a (rows, 1024) float32 stack of every detector of the canvas.
The rows of the 4M follow from the stack height:

=====  ======================  =========
rows   canvas                  4M rows
=====  ======================  =========
4096   4M                      0:4096
5120   5M (4M + 1M)            0:4096
5632   5.5M (4M + 1M + 0.5M)   0:4096
9216   9M (5M + 4M)            5120:9216
9728   9.5M (5M + 0.5M + 4M)   5632:9728
=====  ======================  =========

Invalid pixels are NaN: module borders, double pixels and the pixels flagged by the DAQ (raw value
-1000 in the older data, -200000 in the newer; the old value is read as the new). Shots are
ordered by their timestamp.
"""

import os

import numpy as np

DAQ_FLAG = -200000.0  # raw value of pixels flagged by the DAQ
DAQ_FLAG_OLD = -1000.0  # the DAQ's flag in the older data (read as DAQ_FLAG)
SIZE = 2129
# central 1024 x 1024 crop around the pinwheel's hole; caches store their own crop
# (``crop_for_centre``)
CROP = (552, 553, 1024)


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


# (row slice, column slice, rot90 k) of the 4M's modules 0..7 in the 2129 x 2129 frame (pinwheel)
_PLACE = (
    ((1090, 2120), (552, 1066), 1),
    ((1090, 2120), (0, 514), 1),
    ((552, 1066), (9, 1039), 0),
    ((0, 514), (9, 1039), 0),
    ((9, 1039), (1063, 1577), -1),
    ((9, 1039), (1615, 2129), -1),
    ((1063, 1577), (1090, 2120), 2),
    ((1615, 2129), (1090, 2120), 2),
)


def assemble(modules: np.ndarray) -> np.ndarray:
    """(8, 512, 1024) raw 4M modules -> (2129, 2129) float32 frame, NaN where invalid."""
    valid = module_valid()
    out = np.full((SIZE, SIZE), np.nan, np.float32)
    for m, ((r0, r1), (c0, c1), k) in zip(modules, _PLACE):
        x = np.where(valid & (m != DAQ_FLAG), m, np.nan).astype(np.float32)
        out[r0:r1, c0:c1] = np.rot90(_arrange(x, np.nan), k)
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


# ---- raw-file layout: one stacked file per position --------------------------------------------------------
CHIPS = (0,)  # one file per position holds every module (``chip_file`` ignores the chip)
RUN_DIRS = ("{series}_{run:05d}_DIR", "{series}_scan{run:05d}_DIR")
# the first present in a run directory is used
DET_DIRS = ("jungfrau5M_img", "jungfrau9M_img", "jungfrau4M_img")
ROW0 = {4096: 0, 5120: 0, 5632: 0, 9216: 5120, 9728: 5632}  # stack height -> first row of the 4M


def _det_dir(d: str) -> str | None:
    return next((os.path.join(d, x) for x in DET_DIRS if os.path.isdir(os.path.join(d, x))), None)


def run_dir(raw: str, series: str, run: int) -> str | None:
    """The run's directory under the raw data directory (several separated by os.pathsep: the first that
    has it), or None."""
    for base in [x for x in raw.split(os.pathsep) if x]:
        for pat in RUN_DIRS:
            d = os.path.join(base, pat.format(series=series, run=run))
            if _det_dir(d):
                return d
    return None


def positions(d: str) -> list[str]:
    """The run's files (positions) in acquisition order."""
    return sorted(f for f in os.listdir(_det_dir(d)) if f.endswith(".h5"))


def chip_file(d: str, chip: int, pos: str) -> str:
    return os.path.join(_det_dir(d), pos)


def shot_keys(h5) -> list[str]:
    """The shots (dataset keys) of one open position file, in acquisition order (by timestamp)."""
    return sorted(h5.keys(), key=lambda k: float(k.split("_")[0]))


def pulse_id(key: str) -> str:
    """The pulse id in a shot's dataset key (PAL-XFEL: <timestamp>_<pulse id>)."""
    return key.rsplit("_", 1)[-1]


def read_shot(files: list, key: str) -> np.ndarray:
    """(8, 512, 1024) float32 raw 4M modules of one shot from the open position file."""
    f = files[0]
    if key not in f:
        raise KeyError(f"missing in {os.path.basename(f.filename)}")
    ds = f[key]
    if ds.shape[0] not in ROW0 or ds.shape[1] != 1024:
        raise ValueError(
            f"stack shape {ds.shape}: not one of the known canvases ({sorted(ROW0)} rows)"
        )
    r0 = ROW0[ds.shape[0]]
    x = ds[r0 : r0 + 4096].astype(np.float32).reshape(8, 512, 1024)
    x[x == DAQ_FLAG_OLD] = DAQ_FLAG
    return x
