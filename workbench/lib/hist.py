"""Value-histogram helpers.

Peak fits shared by the calibration and the photon cache (steps 2a, 3) and the photon statistics
(step 4), and the search for the first photon peak that calibrates the histograms automatically.
"""

from __future__ import annotations

import numpy as np


def peak(x: np.ndarray, h: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    """Position and Gaussian width of the highest peak of a histogram in ``[lo, hi]``.

    A parabola is fitted to ``log(h + 1)`` over the 5 bins around the maximum.

    Parameters
    ----------
    x : numpy.ndarray
        Bin centres.
    h : numpy.ndarray
        Bin counts.
    lo, hi : float
        Range searched for the maximum.

    Returns
    -------
    tuple of float
        ``(position, width)``; the highest bin and a NaN width when the fitted vertex leaves those
        bins, ``(nan, nan)`` when the range is empty.
    """
    sel = (x >= lo) & (x <= hi)
    if not sel.any() or h[sel].max() <= 0:
        return np.nan, np.nan
    i = int(np.flatnonzero(sel)[np.argmax(h[sel])])
    i0, i1 = max(i - 2, 0), min(i + 3, len(h))
    a, b, _ = np.polyfit(x[i0:i1], np.log(h[i0:i1] + 1.0), 2)
    v = -b / (2 * a) if a < 0 else np.nan
    if not (np.isfinite(v) and x[i0] <= v <= x[i1 - 1]):
        return float(x[i]), np.nan
    return float(v), float(np.sqrt(-1 / (2 * a)))


def first_photon_peak(v: np.ndarray, sigma0: float, max_sigmas: float = 400.0) -> float:
    """Position of the first photon peak of values aligned on their zero peak (at 0).

    The first local maximum above ``5 sigma0`` of the smoothed histogram (bins ``sigma0 / 4``)
    that stands at least twice above the lowest point before it, refined by `peak`.

    Parameters
    ----------
    v : numpy.ndarray
        Zero-aligned detector values (raw units).
    sigma0 : float
        Width of the zero-photon peak (raw units).
    max_sigmas : float
        Upper end of the search in units of ``sigma0``.

    Returns
    -------
    float
        The peak position (the gain in raw units per photon), NaN if there is none (photon
        counting not resolved).
    """
    bw = sigma0 / 4
    edges = np.arange(5 * sigma0, max_sigmas * sigma0 + bw, bw)
    h, _ = np.histogram(v, bins=edges)
    x = 0.5 * (edges[1:] + edges[:-1])
    s = np.convolve(h, np.ones(5) / 5, "same")
    lowest = np.inf
    for i in range(2, len(s) - 2):
        lowest = min(lowest, s[i])
        if s[i] >= s[i - 1] and s[i] >= s[i + 1] and s[i] > 2 * max(lowest, 1.0):
            pos, _ = peak(x, h.astype(np.float64), x[i] - 4 * bw, x[i] + 4 * bw)
            return pos
    return np.nan
