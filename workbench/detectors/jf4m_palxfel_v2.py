"""JUNGFRAU 4M at PAL-XFEL (CXI), detector code v2: 2024A-2024B, raw chips -> 2129 x 2129.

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

Raw layout: ``<series>_<run:05d>_DIR`` (or ``<series>_scan<run:05d>_DIR``) / ``jungfrau9M_img`` /
``jfchip_NN`` / one HDF5 file per position, the shots in ``data/<timestamp>_<pulse id>``. The "9M"
canvas holds a 5M (not used) in chips 00-09 and the 4M in chips 10-17. Invalid pixels (module
borders, double pixels, raw value -200000 flagged by the DAQ) are NaN.
"""

import numpy as np

CHIPS_4M = tuple(range(10, 18))  # jfchip_10 .. jfchip_17 = rows 5120:9216 of the 9M stack
DAQ_FLAG = -200000.0  # raw value of pixels flagged by the DAQ
SIZE = 2129
# central 1024 x 1024 crop around the pinwheel's hole (rows 552:1576, columns 553:1577);
# caches store their own crop (``crop_for_centre``)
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


# (row slice, column slice, rot90 k) of modules 0..7 (= chips 10..17) in the 2129 x 2129 frame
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
    w / (2 binning) of the binned crop (index 256 of a 512 grid), as close as integer pixels allow: bin j
    covers pixels r0 + binning j ... + binning - 1, centred at r0 + binning j + (binning - 1) / 2."""
    j = w // binning // 2
    off = binning * j + (binning - 1) / 2
    return int(np.floor(row - off)), int(np.floor(col - off)), w


def crop_module_map(binning: int = 2, crop: tuple | None = None) -> np.ndarray:
    """Module index (0-7) of every bin of a crop (default ``CROP``) binned ``binning`` x
    ``binning`` (-1 where the bin's pixels do not all belong to one module, e.g. on gaps)."""
    mods = np.stack([np.full((512, 1024), m + 1, np.float32) for m in range(8)])
    fr = np.nan_to_num(assemble(mods), nan=0.0)
    r0, c0, w = CROP if crop is None else crop
    c = fr[r0 : r0 + w, c0 : c0 + w].reshape(w // binning, binning, w // binning, binning)
    mn, mx = c.min((1, 3)), c.max((1, 3))
    return np.where((mn == mx) & (mn > 0), mn - 1, -1).astype(int)


# ---- raw-file layout: one file per chip and position -------------------------------------------------------
CHIPS = CHIPS_4M
RUN_DIRS = ("{series}_{run:05d}_DIR", "{series}_scan{run:05d}_DIR")
CHIP_DIR = "jungfrau9M_img/jfchip_{chip:02d}"


def run_dir(raw: str, series: str, run: int) -> str | None:
    """The run's directory under the raw data directory (several separated by os.pathsep: the first that
    has it), or None."""
    import os

    for base in [x for x in raw.split(os.pathsep) if x]:
        for pat in RUN_DIRS:
            d = os.path.join(base, pat.format(series=series, run=run))
            if os.path.isdir(os.path.join(d, CHIP_DIR.format(chip=CHIPS[0]))):
                return d
    return None


def positions(d: str) -> list[str]:
    """The run's files (positions) in acquisition order."""
    import os

    return sorted(os.listdir(os.path.join(d, CHIP_DIR.format(chip=CHIPS[0]))))


def chip_file(d: str, chip: int, pos: str) -> str:
    import os

    return os.path.join(d, CHIP_DIR.format(chip=chip), pos)


def shot_keys(h5) -> list[str]:
    """The shots (dataset keys) of one open chip file, in acquisition order."""
    return list(h5["data"].keys())


def pulse_id(key: str) -> str:
    """The pulse id in a shot's dataset key (PAL-XFEL: <timestamp>_<pulse id>)."""
    return key.rsplit("_", 1)[-1]


def read_shot(files: list, key: str) -> np.ndarray:
    """(8, 512, 1024) float32 raw modules of one shot from the open chip files (one per chip of ``CHIPS``)."""
    arrs = []
    for c, f in zip(CHIPS, files):
        if key not in f["data"]:
            raise KeyError(f"missing in jfchip_{c:02d}")
        x = f["data"][key][()]
        if x.shape != (512, 1024):
            raise ValueError(f"jfchip_{c:02d}: shape {x.shape}")
        arrs.append(x)
    return np.stack(arrs).astype(np.float32)
