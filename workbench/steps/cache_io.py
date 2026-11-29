"""Reading the photon cache of steps 3a / 3b (used by steps 5 and 6, the GUI and the run viewer).

A cache file holds per shot the crop around the beam centre binned b x b: ``crop2`` for b = 2
(always stored; attrs ``crop_r0``, ``crop_c0``, ``crop_w``) and ``crop<b>`` for the other
binnings asked for (attrs ``crop<b>_r0``, ...). The images are bin sums of raw values (int32 at
1 / scale raw unit, the scale in the attrs) with the valid-pixel count per bin (``<crop>_n``).
Photons per bin = (bin sum - b^2 x the run's module offset) / gain, on the bins whose b^2 pixels
are all valid.
"""

from __future__ import annotations

import os

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py  # noqa: E402

try:  # the Bitshuffle-LZ4 filter of the cache
    import hdf5plugin  # noqa: F401
except ImportError:
    pass
import numpy as np  # noqa: E402

_MMAPS: dict = {}


def _keys(b: int) -> tuple[str, str]:
    """(dataset, attrs prefix) of binning b."""
    return ("crop2", "crop") if int(b) == 2 else (f"crop{int(b)}", f"crop{int(b)}")


def binnings(path: str) -> list[int]:
    """The binnings stored in a cache file."""
    with h5py.File(path, "r") as f:
        return sorted(b for b in (1, 2, 3, 4) if _keys(b)[0] in f)


def crop_of(path: str, binning: int = 2) -> tuple[int, int, int]:
    """``(r0, c0, w)`` in frame pixels of a cache file's crop of this binning."""
    ak = _keys(binning)[1]
    with h5py.File(path, "r") as f:
        return int(f.attrs[f"{ak}_r0"]), int(f.attrs[f"{ak}_c0"]), int(f.attrs[f"{ak}_w"])


def module_map(binning: int, crop: tuple) -> np.ndarray:
    """Module index of every bin of a crop (-1 on gaps), cached."""
    from workbench.lib.paths import detector

    k = (int(binning), tuple(crop))
    if k not in _MMAPS:
        _MMAPS[k] = detector().crop_module_map(int(binning), tuple(crop))
    return _MMAPS[k]


def _decode(f, key: str, v: np.ndarray) -> np.ndarray:
    """Stored images -> raw bin sums: int32 fixed point / scale (FP64 for large counts)."""
    scale = float(f.attrs.get(f"{key}_scale", 1.0))
    if np.issubdtype(v.dtype, np.integer):
        return v.astype(np.float64) / scale
    return v.astype(np.float32)


def read_shots(path: str, gain: float, binning: int = 2, want: set | None = None):
    """Read the readable shots of one cached run.

    Parameters
    ----------
    path : str
        Cache file.
    gain : float
        Raw units per photon (step 4).
    binning : int
        The binning to read (must be in the file).
    want : set of str or None
        Only these shot numbers (as str); all if None.

    Returns
    -------
    tuple
        ``(photons (n, 512, 512) float32, valid bins (n, 512, 512) bool,
        [(series, run, shot)])``.
    """
    b = int(binning)
    key, ak = _keys(b)
    with h5py.File(path, "r") as f:
        if key not in f:
            raise KeyError(
                f"{os.path.basename(path)} has no {b} x {b} binning (step 3a with this binning first)"
            )
        ok, shots = f["ok"][()], f["shot"][()]
        idx = [i for i in range(len(shots)) if ok[i] and (want is None or str(shots[i]) in want)]
        # one shot at a time: h5py list indexing is much slower than single reads of these chunks
        if idx:
            c = _decode(f, key, np.stack([f[key][i] for i in idx]))
            n = np.stack([f[f"{key}_n"][i] for i in idx])
        else:
            c, n = np.zeros((0, 512, 512), np.float32), np.zeros((0, 512, 512), np.uint8)
        off = np.asarray(f.attrs["module_offset"], float)
        series, run = str(f.attrs["series"]), int(f.attrs["run"])
        crop = (int(f.attrs[f"{ak}_r0"]), int(f.attrs[f"{ak}_c0"]), int(f.attrs[f"{ak}_w"]))
    mmap = module_map(b, crop)
    off_bin = np.where(mmap >= 0, np.nan_to_num(off)[np.clip(mmap, 0, len(off) - 1)], 0.0)
    off_bin = off_bin.astype(np.float32)
    mask = (n == b * b) & (mmap >= 0)[None]
    img = np.where(mask, (c - b * b * off_bin[None]) / gain, 0.0).astype(np.float32)
    return img, mask, [(series, run, int(shots[i])) for i in idx]


def beam_in_bins(path: str, binning: int = 2) -> tuple[float, float]:
    """The beam centre of a cache file in bin coordinates of its b x b crop.

    Bin j covers the frame pixels ``r0 + b j ... r0 + b j + b - 1``, centred at
    ``r0 + b j + (b - 1) / 2``.
    """
    b = int(binning)
    r0, c0, _ = crop_of(path, b)
    with h5py.File(path, "r") as f:
        beam = np.asarray(f.attrs["beam_centre"], float)
    return float((beam[0] - r0 - (b - 1) / 2) / b), float((beam[1] - c0 - (b - 1) / 2) / b)
