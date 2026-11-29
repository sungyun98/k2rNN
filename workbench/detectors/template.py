"""Template of a detector code for CDI Workbench: copy this file, fill it in, then check it.

A detector code tells the processing steps (1-3), the run viewer and Refine two things:

- the geometry: how the raw modules of one shot become one assembled frame (``module_valid``,
  ``assemble``) and where the beam lies in it (``CROP``, ``crop_for_centre``,
  ``crop_module_map``);
- the raw-file layout: how the runs, their files and their shots are found and read
  (``run_dir``, ``positions``, ``chip_file``, ``shot_keys``, ``pulse_id``, ``read_shot``,
  ``CHIPS``, ``DAQ_FLAG``).

Everything after the photon cache (step 3) is detector independent.

How to use this template
------------------------
1. Copy it outside the repository or next to it under a new name, e.g. ``my_detector.py``
   (this file itself is never offered as a detector code).
2. Fill in every place marked ``FILL IN``: the constants (now ``None``) and the functions (now
   raising ``NotImplementedError``). ``crop_for_centre`` and ``crop_module_map`` are generic and
   usually stay as they are.
3. Check it (no GPU, raw data only read)::

       python -B -m workbench.detectors.check my_detector.py
       python -B -m workbench.detectors.check my_detector.py --raw-dir RAW --series NAME --run N

   or press *Check* next to *Detector code* in the GUI. Look at ``layout.png`` and
   ``mean_frame.png``.
4. Choose the file as *Detector code* (``CDI_DETECTOR``) and run the steps.

Conventions
-----------
- A shot has 8 modules (steps 2a and 3a hold one offset and one histogram per module), each a
  2-D array of ``MODULE_SHAPE`` (rows, columns) in raw units (ADU, keV, ...: the gain of step 2a
  is found from the data).
- Module order: module m is ``read_shot(...)[m]`` and ``assemble(modules)[...]`` places it; the
  same order everywhere (``crop_module_map`` returns these indices).
- Raw orientation: row 0, column 0 of a module is its first stored pixel. ``assemble`` rotates /
  flips each module into place; the checker's ``layout.png`` shows the raw pixel (0, 0) of every
  module (dot) and its raw column direction (arrow).
- The assembled frame: a 2-D float32 array (rows = vertical, row 0 at the top as images are
  shown), one frame pixel per detector pixel (no interpolation), NaN where there is no valid
  pixel (gaps, masked pixels, the no-data flag).
- Frame coordinates: (row, column) in pixels of the assembled frame; a pixel's centre has integer
  coordinates; the beam centre is given in half-pixel steps.
- No-data flag: ``DAQ_FLAG`` is the raw value of pixels without data. The steps also mask pixels
  themselves by setting them to ``DAQ_FLAG`` before ``assemble``, so ``assemble`` must turn every
  pixel equal to ``DAQ_FLAG`` (and every NaN) into NaN.
- Read only: never write into the raw-data directories; open HDF5 files with mode ``"r"``.
"""

import os  # noqa: F401  (used by the raw-file layout once filled in)

import numpy as np

# ---- constants --------------------------------------------------------------------------------
# FILL IN: the raw value of pixels without data (e.g. -200000.0 for the PAL-XFEL JUNGFRAU DAQ).
# A float; ``assemble`` turns these pixels into NaN.
DAQ_FLAG = None

# FILL IN: the shape (rows, columns) of one raw module as ``read_shot`` returns it, e.g. (512, 1024).
MODULE_SHAPE = None

# FILL IN: the default 1024 x 1024 crop around the beam in the assembled frame, (r0, c0, 1024):
# rows r0 ... r0 + 1023 and columns c0 ... c0 + 1023 (integers). Step 2b searches the beam centre
# around its centre; once the beam centre is known the caches use their own crop
# (``crop_for_centre``). A good start: ``crop_for_centre(row, col)`` of the nominal beam position.
CROP = None

# FILL IN: the chips (files) opened per shot, in module order: ``chip_file(d, chip, pos)`` is
# called for every entry and ``read_shot`` receives the open files in this order. One file per
# module: e.g. ``tuple(range(8))``; one file holding all modules: e.g. ``(0,)``.
CHIPS = None


# ---- geometry ---------------------------------------------------------------------------------
def module_valid(shape=None) -> np.ndarray:
    """The valid pixels of one module.

    Parameters
    ----------
    shape : tuple of int or None
        ``(rows, columns)`` of a module (the steps pass ``read_shot``'s module shape); None:
        ``MODULE_SHAPE``.

    Returns
    -------
    numpy.ndarray
        ``bool`` array of ``shape``: False on pixels never to be used (module borders, double or
        large pixels at chip edges, known bad columns).

    Example (JUNGFRAU): no 2-pixel border, no double pixels at the chip edges::

        v = np.ones(shape, bool)
        v[:, :2] = v[:, -2:] = v[:2, :] = v[-2:, :] = False
        for c in (256, 512, 768):
            v[:, c - 1 : c + 1] = False
        v[255:257, :] = False
        return v
    """
    raise NotImplementedError("FILL IN module_valid: the valid pixels of one module (template.py)")


def assemble(modules: np.ndarray) -> np.ndarray:
    """Raw modules of one shot -> the assembled frame.

    Parameters
    ----------
    modules : numpy.ndarray
        ``(8, rows, columns)`` float32 raw values, module m in ``modules[m]`` (the order of
        ``read_shot``), pixels without data equal to ``DAQ_FLAG`` (or NaN).

    Returns
    -------
    numpy.ndarray
        ``(H, W)`` float32 frame, always the same shape: every valid pixel (``module_valid``) of
        every module copied unchanged to exactly one frame pixel (no overlaps, nothing outside
        the frame, no interpolation); NaN on gaps, on invalid pixels and where the module value
        is ``DAQ_FLAG`` or NaN.

    Example (unrotated modules at fixed corners ``PLACE[m] = (row, col)``)::

        valid = module_valid(modules.shape[1:])
        out = np.full(SHAPE, np.nan, np.float32)
        for m, (r0, c0) in enumerate(PLACE):
            x = np.where(valid & (modules[m] != DAQ_FLAG), modules[m], np.nan)
            out[r0 : r0 + x.shape[0], c0 : c0 + x.shape[1]] = x  # np.rot90 / flips as needed
        return out
    """
    raise NotImplementedError(
        "FILL IN assemble: place the 8 modules in the frame, NaN where invalid (template.py)"
    )


def crop_for_centre(
    row: float, col: float, w: int = 1024, binning: int = 2
) -> tuple[int, int, int]:
    """The crop ``(r0, c0, w)`` that puts a beam centre at the centre of its binned image.

    Generic: usually keep as it is. The crop is binned ``binning`` x ``binning`` into
    ``w / binning`` bins per axis; bin j covers the frame pixels ``r0 + binning j ... + binning -
    1``. The centre (frame pixels, half-pixel steps) lands on bin ``w / (2 binning)`` (bin 256 of
    the 512 x 512 model input), as close as integer pixels allow.

    Parameters
    ----------
    row, col : float
        The beam centre in frame pixels.
    w : int
        The crop's width in pixels (``512 * binning`` in the steps; default: the 2 x 2 crop).
    binning : int
        Pixels per bin and axis.

    Returns
    -------
    tuple of int
        ``(r0, c0, w)``; the crop may extend beyond the frame (those pixels count as invalid).
    """
    j = w // binning // 2
    off = binning * j + (binning - 1) / 2
    return int(np.floor(row - off)), int(np.floor(col - off)), int(w)


def crop_module_map(binning: int = 2, crop: tuple | None = None) -> np.ndarray:
    """The module of every bin of a crop binned ``binning`` x ``binning``.

    Generic: usually keep as it is (it uses ``assemble`` on modules filled with their index).

    Parameters
    ----------
    binning : int
        Pixels per bin and axis.
    crop : tuple or None
        ``(r0, c0, w)`` in frame pixels (default ``CROP``); parts outside the frame are gaps.

    Returns
    -------
    numpy.ndarray
        ``(w // binning, w // binning)`` int: the module index (0-7) where all pixels of the bin
        are valid pixels of one module, else -1 (gaps, masked pixels, module edges). The steps
        subtract each module's offset per bin with it.
    """
    shape = MODULE_SHAPE or module_valid().shape
    mods = np.stack([np.full(shape, m + 1, np.float32) for m in range(8)])
    fr = np.nan_to_num(assemble(mods), nan=0.0)
    r0, c0, w = CROP if crop is None else crop
    H, W = fr.shape
    c = np.zeros((w, w), np.float32)
    rr0, cc0, rr1, cc1 = max(r0, 0), max(c0, 0), min(r0 + w, H), min(c0 + w, W)
    if rr1 > rr0 and cc1 > cc0:
        c[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = fr[rr0:rr1, cc0:cc1]
    c = c.reshape(w // binning, binning, w // binning, binning)
    mn, mx = c.min((1, 3)), c.max((1, 3))
    return np.where((mn == mx) & (mn > 0), mn - 1, -1).astype(int)


# ---- raw-file layout --------------------------------------------------------------------------
# How the steps read a run (see workbench/steps/index_cache.py and workbench/lib/onsite.py):
#
#     d = run_dir(raw, series, run)                        # the run's directory
#     for pos in positions(d):                             # its files, in acquisition order
#         with h5py.File(chip_file(d, CHIPS[0], pos), "r") as h:
#             keys = shot_keys(h)                          # the shots of this file
#         files = [h5py.File(chip_file(d, c, pos), "r") for c in CHIPS]
#         for key in keys:
#             modules = read_shot(files, key)              # (8, rows, columns) float32
#             frame = assemble(modules)
#
# The shots of a run are numbered 0, 1, ... in this order; ``pulse_id(key)`` is stored in the
# index (step 1). ``series`` and ``run`` come from the run log (CSV, one row per run).


def run_dir(raw: str, series: str, run: int) -> str | None:
    """The directory of one run, or None if it is not there.

    Parameters
    ----------
    raw : str
        The raw-data directories, several separated by ``os.pathsep`` (``:``): take the first
        that has the run.
    series : str
        The run log's series (e.g. the prefix of the run's file names).
    run : int
        The run number.

    Returns
    -------
    str or None
        The run's directory (passed to ``positions`` and ``chip_file``), None when no raw
        directory has it (reported as DIR_NOT_EXIST).

    Example (``<raw>/<series>_<run:05d>_DIR``)::

        for base in [x for x in raw.split(os.pathsep) if x]:
            d = os.path.join(base, f"{series}_{run:05d}_DIR")
            if os.path.isdir(d):
                return d
        return None
    """
    raise NotImplementedError("FILL IN run_dir: find a run's directory (template.py)")


def positions(d: str) -> list[str]:
    """The run's files (positions, scan points, ...) in acquisition order.

    Parameters
    ----------
    d : str
        The run's directory (``run_dir``).

    Returns
    -------
    list of str
        Names passed to ``chip_file`` as ``pos``, e.g. the sorted HDF5 file names of the first
        chip's directory; one entry for a run stored in one file.
    """
    raise NotImplementedError("FILL IN positions: a run's files in acquisition order (template.py)")


def chip_file(d: str, chip, pos: str) -> str:
    """The HDF5 file of one chip at one position.

    Parameters
    ----------
    d : str
        The run's directory.
    chip
        One entry of ``CHIPS``.
    pos : str
        One entry of ``positions(d)``.

    Returns
    -------
    str
        The file's path (opened read only with h5py). With one file for all modules, ignore
        ``chip``.
    """
    raise NotImplementedError("FILL IN chip_file: the file of a chip at a position (template.py)")


def shot_keys(h5) -> list[str]:
    """The shots of one open file, in acquisition order.

    Parameters
    ----------
    h5 : h5py.File
        The file ``chip_file(d, CHIPS[0], pos)``, open read only.

    Returns
    -------
    list of str
        One key per shot, passed to ``read_shot`` and ``pulse_id`` (e.g. the dataset names of a
        group ``list(h5["data"].keys())``, sorted by time if the file does not keep the order).
    """
    raise NotImplementedError("FILL IN shot_keys: the shots of a file (template.py)")


def pulse_id(key: str) -> str:
    """The pulse (train, event) id of a shot.

    Parameters
    ----------
    key : str
        One entry of ``shot_keys``.

    Returns
    -------
    str
        An id unique within the run and increasing with time (e.g. ``key.rsplit("_", 1)[-1]``
        for keys ``<timestamp>_<pulse id>``); stored in the index of step 1.
    """
    raise NotImplementedError("FILL IN pulse_id: the pulse id of a shot key (template.py)")


def read_shot(files: list, key: str) -> np.ndarray:
    """The raw modules of one shot.

    Parameters
    ----------
    files : list of h5py.File
        The open files ``chip_file(d, c, pos)`` for c in ``CHIPS``, in that order (read only).
    key : str
        One entry of ``shot_keys``.

    Returns
    -------
    numpy.ndarray
        ``(8, rows, columns)`` float32 raw values in module order (``MODULE_SHAPE`` per module),
        pixels without data equal to ``DAQ_FLAG``. Raise ``KeyError`` when a file lacks the shot
        and ``ValueError`` on an unexpected shape (the shot is then reported and skipped).

    Example (one file per module, shots in ``data/<key>``)::

        arrs = [f["data"][key][()] for f in files]
        return np.stack(arrs).astype(np.float32)
    """
    raise NotImplementedError("FILL IN read_shot: the 8 raw modules of a shot (template.py)")
