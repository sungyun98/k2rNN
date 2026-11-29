"""Real-space helpers for the reconstructions.

The 64 x 64 output of k2rNN is periodic in its window (the FFC layers mix circularly), so an
object can come out split across the window edges. `mincut_roll` rolls the window so that its
edges run along the emptiest row and column, joining the parts. A roll of the window content is a
translation of the object on the 512 x 512 grid only if the object was not split, so it changes
the predicted pattern exactly when the output was split (step 6 fits both placements and keeps
the better one). `li_support` gives the default support of the optional refinement.
"""

from __future__ import annotations

import numpy as np


def mincut_shift(x: np.ndarray, band: int = 1, tol: float = 1e-3) -> np.ndarray:
    """Shifts that put the window edges on the emptiest row and column.

    Per axis, the line sums are summed over a circular band of ``2 band + 1`` lines; among the
    lines within ``tol`` x the total of the minimum, the middle of the longest circular run is
    moved to the edge (index 0), so parts split by the window are joined along the emptiest lines
    and the object is centred between them. O(N n^2).

    Parameters
    ----------
    x : numpy.ndarray
        Non-negative images ``(N, n, n)``.
    band : int
        Half-width of the band of summed lines.
    tol : float
        Tolerance of the minimum, relative to the image total.

    Returns
    -------
    numpy.ndarray
        Integer shifts ``(N, 2)`` for ``np.roll`` over the axes (0, 1).
    """
    x = np.asarray(x, np.float64)
    n = x.shape[-1]
    out = np.zeros((len(x), 2), int)
    for ax_i, p in enumerate((x.sum(2), x.sum(1))):  # row sums (axis 0), column sums (axis 1)
        pb = sum(np.roll(p, k, axis=1) for k in range(-band, band + 1))
        for i, v in enumerate(pb):
            tot = v.sum()
            if tot <= 0:
                continue
            low = v <= v.min() + tol * tot
            if low.all():
                continue
            start = int(np.argmin(low))  # a non-low line: runs are read circularly from there
            runs, run = [], 0
            for k in range(1, n + 1):
                j = (start + k) % n
                if low[j]:
                    run += 1
                if run and (not low[j] or k == n):
                    end = j if low[j] else (j - 1) % n
                    runs.append((run, (end - (run - 1) // 2) % n))
                    run = 0
            # the longest run; ties -> the one whose middle is nearest the current edge (idempotent)
            _, mid = max(runs, key=lambda r: (r[0], -min(r[1], n - r[1])))
            out[i, ax_i] = (n - mid) % n
    return out


def mincut_roll(x: np.ndarray, clamp: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Roll images into the min-cut placement.

    Parameters
    ----------
    x : numpy.ndarray
        Images ``(N, n, n)``.
    clamp : bool
        Choose the shifts on ``max(x, 0)``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(rolled images, shifts (N, 2))`` (`mincut_shift`).
    """
    x = np.asarray(x)
    s = mincut_shift(np.clip(x, 0, None) if clamp else x)
    return np.stack([np.roll(im, tuple(si), (0, 1)) for im, si in zip(x, s, strict=True)]), s


def li_support(x: np.ndarray) -> np.ndarray:
    """Supports by Li's minimum cross-entropy threshold of ``max(x, 0)``.

    Parameters
    ----------
    x : numpy.ndarray
        Reconstructions ``(N, n, n)``.

    Returns
    -------
    numpy.ndarray
        Boolean supports ``(N, n, n)`` (scikit-image ``threshold_li``; empty for a zero image).
    """
    from skimage.filters import threshold_li

    x = np.clip(np.asarray(x, np.float64), 0, None)
    return np.stack(
        [im > threshold_li(im) if im.max() > 0 else np.zeros_like(im, bool) for im in x]
    )


def main_region(x: np.ndarray) -> np.ndarray:
    """Masks of the main object of each image.

    The region inside the outer contour of the connected component (8-connectivity) of the Li
    support (`li_support`) that carries the most intensity, with its holes filled: the shape of a
    single particle is its main contour; islands outside it and holes or islands inside it do not
    count. The images are expected in the min-cut placement (the object not split by the window).

    Parameters
    ----------
    x : numpy.ndarray
        Reconstructions ``(N, n, n)``.

    Returns
    -------
    numpy.ndarray
        Boolean masks ``(N, n, n)``.
    """
    from scipy import ndimage as ndi

    x = np.clip(np.asarray(x, np.float64), 0, None)
    if not len(x):
        return np.zeros(x.shape, bool)
    st = np.ones((3, 3), bool)
    out = []
    for im, m in zip(x, li_support(x), strict=True):
        lb, k = ndi.label(m, structure=st)
        if k > 1:
            mass = ndi.sum(im, lb, index=np.arange(1, k + 1))
            m = lb == 1 + int(np.argmax(mass))
        out.append(ndi.binary_fill_holes(m))
    return np.stack(out) if out else np.zeros(x.shape, bool)


def resample_binning(
    img: np.ndarray, b: float, b0: float, b_band: float | None = None, n_out: int = 64
) -> np.ndarray:
    """Resample a real-space image reconstructed at detector binning ``b`` to binning ``b0``.

    The pattern spans a fixed number of bins, so its q range grows with the binning and the
    real-space pixel shrinks as ``1 / b``: an image at binning ``b`` holds the spatial frequencies
    up to ``b / 2`` (in cycles per pixel of binning 1). The resampling is exact and band-limited
    (no interpolation kernel): the image's Fourier transform (a DFT at any frequency, the object
    being zero outside its window) on a frequency grid whose period covers the whole source window
    (no wrap-around), kept up to ``min(b, b0, b_band) / 2`` and transformed back on the ``b0``
    grid; then the ``n_out`` window around the centre of mass (densities as the source; negative
    ringing clipped).

    Parameters
    ----------
    img : numpy.ndarray
        Image ``(n, n)`` at binning ``b``.
    b, b0 : float
        Source and target binnings.
    b_band : float or None
        Band limit as a binning (default ``min(b, b0)``).
    n_out : int
        Output window size.

    Returns
    -------
    numpy.ndarray
        ``(n_out, n_out)`` float32.
    """
    x = np.clip(np.asarray(img, np.float64), 0, None)
    n = x.shape[0]
    q_c = min(b, b0, b_band if b_band is not None else min(b, b0)) / 2
    if b == b0 and q_c >= b / 2:
        return x.astype(np.float32)
    ds, dd = 1.0 / b, 1.0 / b0  # pixel sizes (binning 1 = 1)
    n2 = max(n_out, int(np.ceil(n * ds / dd)))  # the output grid covers the source window
    xs = (np.arange(n) - (n - 1) / 2) * ds  # source and output pixel centres, both centred
    xd = (np.arange(n2) - (n2 - 1) / 2) * dd
    m = np.arange(-(n2 // 2), n2 - n2 // 2)
    f = m / (n2 * dd)
    f = f[np.abs(f) <= q_c * (1 + 1e-9)]
    if len(f) % 2 == 0:  # an unpaired edge frequency would make the kernel complex: left out
        f = f[np.abs(f) < np.abs(f).max()]
    # A[j, i] = (ds / (n2 dd)) sum_f exp(2 pi i f (xd_j - xs_i)): forward DFT, inverse on xd
    a = (ds / (n2 * dd)) * np.cos(
        2 * np.pi * f[None, None, :] * (xd[:, None, None] - xs[None, :, None])
    ).sum(-1)
    z = np.clip(a @ x @ a.T, 0, None)
    if n2 == n_out:
        return z.astype(np.float32)
    tot = z.sum()
    cy, cx = ((np.indices(z.shape) * z).sum((1, 2)) / tot) if tot > 0 else (n2 / 2, n2 / 2)
    r0, c0 = (int(np.clip(round(v - n_out / 2), 0, n2 - n_out)) for v in (cy, cx))
    return z[r0 : r0 + n_out, c0 : c0 + n_out].astype(np.float32)
