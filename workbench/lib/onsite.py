"""Reading runs straight from the raw files (read only), for the run viewer and step 2b.

No index or cache is needed:

- shots of a run: the detector code's layout (``paths.detector()``: ``run_dir``, ``positions``,
  ``chip_file``, ``shot_keys``);
- module offsets of the run: per module the zero peak of the valid values of the shots read (the
  same estimate as the calibration pre-pass);
- gain: given (step 4's gain, else the provisional gain of the calibration of step 2a) or
  estimated from the run (the first photon peak of the zero-aligned values);
- photons per pixel = (raw - offset) / gain; masked: invalid pixels, the DAQ flag, the bad-value
  cut (raw - offset < -cut) and, if given, a constant saturation threshold (raw);
- the binned crop of ``w`` x ``w`` bins around a centre (``crop_for_centre``), a bin valid only if
  all its pixels are;
- automatic centre: the Friedel symmetry of log(1 + photons) in a window around a nominal centre,
  the median over the brightest shots (`friedel_centre`; as step 2b).
"""

from __future__ import annotations

import json
import os

import h5py
import numpy as np

from workbench.lib import paths as P
from workbench.lib.hist import first_photon_peak, peak


def friedel_centre(x: np.ndarray) -> tuple[float, float]:
    """Symmetry centre of an image under a 180-degree rotation.

    Parameters
    ----------
    x : numpy.ndarray
        Image ``(H, W)``, NaN where masked.

    Returns
    -------
    tuple of float
        ``(row, col)`` of the centre relative to the array centre ``n // 2`` (half-pixel steps).
    """
    from skimage.registration import phase_cross_correlation

    xt = np.rot90(x, 2)
    shift = phase_cross_correlation(
        np.nan_to_num(x),
        np.nan_to_num(xt),
        reference_mask=np.isfinite(x),
        moving_mask=np.isfinite(xt),
    )[0]
    n = np.array(x.shape)
    return tuple(((n - 1) / 2 + shift / 2 - n // 2).tolist())


def run_shots(series: str, run: int, raw: str | None = None) -> tuple[str, list[tuple[str, str]]]:
    """The run directory and its shots ``[(position, key)]`` in acquisition order."""
    det = P.detector()
    base = raw or P.raw_dirs()
    d = det.run_dir(base, series, int(run))
    if d is None:
        raise FileNotFoundError(f"no run directory for {series} run {run} under {base}")
    out = []
    for pos in det.positions(d):
        with h5py.File(det.chip_file(d, det.CHIPS[0], pos), "r") as h:
            out += [(pos, k) for k in det.shot_keys(h)]
    return d, out


def read_modules(d: str, items: list[tuple[str, str]]) -> list[np.ndarray]:
    """Raw modules ``(n_modules, H, W)`` float32 of the given shots ``[(position, key)]``."""
    det = P.detector()
    by_pos: dict = {}
    for i, (pos, key) in enumerate(items):
        by_pos.setdefault(pos, []).append((i, key))
    out = [None] * len(items)
    for pos, ks in by_pos.items():
        files = [h5py.File(det.chip_file(d, c, pos), "r") for c in det.CHIPS]
        try:
            for i, key in ks:
                out[i] = det.read_shot(files, key)
        finally:
            for f in files:
                f.close()
    return out


def valid_pixels(mods: np.ndarray) -> np.ndarray:
    """Valid pixels of raw modules: no border or double pixel, no DAQ flag, finite."""
    det = P.detector()
    return det.module_valid(mods.shape[1:]) & (mods != det.DAQ_FLAG) & np.isfinite(mods)


def module_offsets(frames: list[np.ndarray]) -> np.ndarray:
    """Per module the zero peak of the valid values pooled over the given shots.

    As the cache: a parabola on the log histogram around its maximum, bins ``sigma0 / 4`` around
    the median. NaN for a module with fewer than 1000 valid values.
    """
    nm = frames[0].shape[0]
    vals = [[] for _ in range(nm)]
    for mods in frames:
        v = valid_pixels(mods)
        for m in range(nm):
            vals[m].append(mods[m][v[m]])
    out = np.full(nm, np.nan)
    for m in range(nm):
        x = np.concatenate(vals[m]) if vals[m] else np.zeros(0)
        if x.size < 1000:
            continue
        med = float(np.median(x[::4]))
        s0 = float(1.4826 * np.median(np.abs(x[::4] - med)))
        e = np.arange(med - 4 * s0, med + 4 * s0 + s0 / 8, s0 / 4)
        h, _ = np.histogram(x, bins=e)
        out[m] = peak(0.5 * (e[1:] + e[:-1]), h.astype(np.float64), med - 2 * s0, med + 2 * s0)[0]
    return out


def estimate_gain(frames: list[np.ndarray], offset: np.ndarray) -> tuple[float, float]:
    """``(gain raw / photon, zero-photon sigma raw)`` from the first photon peak of a run."""
    al = []
    for mods in frames:
        v = valid_pixels(mods)
        for m in range(mods.shape[0]):
            al.append((mods[m][v[m]] - offset[m])[::4])
    a = np.concatenate(al)
    sig0 = float(1.4826 * np.median(np.abs(a - np.median(a))))
    return float(first_photon_peak(a, sig0)), sig0


def photon_frame(mods, offset, gain, cut=None, saturation=None) -> np.ndarray:
    """Assembled frame in photons, NaN where masked (``cut``, ``saturation``: raw units)."""
    det = P.detector()
    keep = valid_pixels(mods) & np.isfinite(offset)[:, None, None]
    if cut is not None:
        keep &= mods - np.nan_to_num(offset)[:, None, None] >= -cut
    if saturation is not None:
        keep &= mods < saturation
    ph = (mods - np.nan_to_num(offset)[:, None, None]) / gain
    return det.assemble(np.where(keep, ph, det.DAQ_FLAG))


def binned_crop(frame: np.ndarray, centre: tuple[float, float], binning: int = 2, w: int = 512):
    """Binned crop of a frame around a centre.

    Parameters
    ----------
    frame : numpy.ndarray
        Frame in photons, NaN where masked.
    centre : tuple of float
        ``(row, col)`` in frame pixels, placed at bin ``w // 2`` as in the cache.
    binning : int
        Pixels per bin and axis.
    w : int
        Bins per axis.

    Returns
    -------
    tuple of numpy.ndarray
        ``(photons per bin (w, w) float32, valid bins (w, w))``; pixels outside the frame count
        as invalid.
    """
    det = P.detector()
    r0, c0, n = det.crop_for_centre(centre[0], centre[1], w=w * binning, binning=binning)
    H, W = frame.shape
    c = np.full((n, n), np.nan, np.float32)
    rr0, cc0 = max(r0, 0), max(c0, 0)
    rr1, cc1 = min(r0 + n, H), min(c0 + n, W)
    if rr1 > rr0 and cc1 > cc0:
        c[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = frame[rr0:rr1, cc0:cc1]
    fin = np.isfinite(c)
    z = np.where(fin, c, 0.0).astype(np.float64)
    s = z.reshape(w, binning, w, binning).sum((1, 3))
    ok = fin.reshape(w, binning, w, binning).all((1, 3))
    return np.where(ok, s, 0.0).astype(np.float32), ok


def auto_centre(
    frames_ph: list[np.ndarray], nominal: tuple[float, float], win: int = 1024, top: int = 3
):
    """Median Friedel centre of the ``top`` brightest frames in a ``win`` window.

    Returns
    -------
    tuple
        ``((row, col), [(row, col) of each frame used])``; the brightness is the number of pixels
        above 0.5 photon.
    """
    lit = [np.nansum(f > 0.5) for f in frames_ph]
    order = np.argsort(lit)[::-1][:top]
    h = win // 2
    cr, cc = int(round(nominal[0])), int(round(nominal[1]))
    rows = []
    for i in order:
        f = frames_ph[i]
        x = np.full((win, win), np.nan, np.float32)
        H, W = f.shape
        r0, c0 = cr - h, cc - h
        rr0, cc0, rr1, cc1 = max(r0, 0), max(c0, 0), min(r0 + win, H), min(c0 + win, W)
        x[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = f[rr0:rr1, cc0:cc1]
        dr, dc = friedel_centre(np.log1p(np.clip(x, 0, None)))
        rows.append((cr + dr, cc + dc))
    v = np.array(rows)
    return (float(np.median(v[:, 0])), float(np.median(v[:, 1]))), [
        tuple(map(float, r)) for r in rows
    ]


def default_gain_and_cut():
    """The pipeline's gain and bad-value cut, if its calibration (step 2a) exists.

    Returns
    -------
    tuple
        ``(gain, cut)`` in raw units: step 4's gain, else the calibration's provisional gain;
        ``cut = k_cut * sigma_cut``. ``(None, None)`` without a calibration.
    """
    if not os.path.exists(P.calibration_file()):
        return None, None
    with open(P.calibration_file()) as f:
        cfg = json.load(f)
    g = cfg.get("gain_provisional")
    pf = os.path.join(P.photon_dir(), "photon.json")
    if os.path.exists(pf):
        with open(pf) as f:
            g = json.load(f).get("gain_raw_per_ph", g)
    return g, cfg.get("k_cut", 10.0) * cfg["sigma_cut"]
