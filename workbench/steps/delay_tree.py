"""The delay tree of the labelled single-particle reconstructions: per fluence, the singles of every
delay grouped by shape class and aspect, linked across neighbouring delays by optimal transport, and their population
statistics against a baseline, for the inspection of gradual, possibly orientation-dependent shape changes.

Input (a processing ``--name``, steps 6-7):
- singles = the hits labelled Single in ``--labels`` (the GUI writes the manual and the reference singles, the manual
  labels taking precedence). Columns of every fluence's tree: "intact" (fluence 0, no pump; the same singles in every
  fluence), "≤0" (the pumped delays <= 0 pooled), then the positive delays;
- images: step 6's model outputs (view.npy); the chosen finals (``--finals``, the GUI's export: Fourier-resampled
  to the processing's binning and min-cut placed; no band limiting) replace them, and their real-space embeddings are
  made again as step 6 makes them (``reembed``, cached in emb_cache.npz; without the VLM
  step 6's embeddings are kept);
- descriptors (model-free, from the min-cut image and its main object: the Li support's main component, holes filled,
  ``realspace.main_region``; ``descriptors``): area, aspect ratio
  sqrt(lambda_max / lambda_min) and long-axis angle of the intensity-weighted second moments (mod 180 deg: the twin
  image gives the same values); ``symmetry``: |s_k| (k = 3-6; 5 and 6 for the plots only) of the support whitened by
  its second moments (the stretch removed) and the folded base orientation psi_k (k = 3, 4);
- embeddings (``--features``): real space (L2 + z-score + PCA >= 90 %; default), the pattern embedding (``--pattern-prep``)
  or both (each block at unit total variance, weighted sqrt(1 - ``--w2``) and sqrt(``--w2``)); the GUI sets them from
  "Tree: pattern-embedding weight".

Classes (common to all fluences: from every single once):
- the polygon orders (``polygon_order``, ``--polygon`` auto / none / 3 / 4; k = 3, 4 tested): k passes if the density of
  log |s_k| has a valley stable in >= 80 % of 200 bootstrap resamples between two modes, the upper one >= POLY_LEVEL[k]
  (3: 0.31, 4: 0.19: the lower quartile of half-rounded k-gons at radius 11 px), the valley <= 0.7 x the lower mode's
  density, >= 5 % of the singles below it and >= 10 singles and 10 % above it; or >= 90 % of the singles at >=
  POLY_LEVEL[k] (all polygons, cut POLY_LEVEL[k] / 2); or as a minority (``minority_cut``: a mode >= the level with a dip
  to <= 50 % of it below, in >= 80 % of the resamples; >= 5 singles and 2 % above). Even k is tested and assigned on the
  singles below the isotropic cut only (a whitened rod looks square). Every passing order counts (``orders``; "order" is
  the one with the most singles above its cut, e.g. for the population's |s_k|); ``poly_labels`` gives each single its
  order, the higher fold where two cuts overlap;
- ``shape_classes``: "round" (shown as isotropic; aspect < ``--round-aspect``, 1.1) and the elongated singles in
  orientation sectors of their long axis (``orientation_classes``: k sectors centred on equally spaced axis directions,
  k the largest <= ``--max-sectors`` with a median >= ``--min-cell`` singles per delay and sector, or ``--sectors``);
  with polygon orders the polygons form their own family, per order: regular ones (below the isotropic cut) in sectors
  of psi_k (folded by the twin image and the mirror about the horizontal; triangles ◀▶ / intermediate / ▲▼), stretched
  ones (odd k) in sectors of their stretch axis;
- the tiles (the classes shown and commented) are the major family's (most singles: elongated or polygon), each with
  the isotropic lane below.

Per fluence and class: nodes = (delay, aspect bin; ``class_tree``), the bins cut at the stable valleys of the density of
log(aspect) (``aspect_cuts``, ``--aspect-cuts``; the isotropic and regular classes have one lane); one image per node.
Flows (``flows``): between consecutive delays the nodes of all classes are matched by unbalanced entropic optimal
transport (``sinkhorn``, tau 0.3, eps 0.05; masses = node shares, cost = 1 - cosine of the centroids). A particle keeps
its in-plane angle, so transport is banned between sectors except to and from isotropic, between regular and stretched
polygons of the same order, and between stretched polygons and elongated singles of overlapping axis ranges. Per node its parents
(>= 20 % of its mass), the node-to-node links (the tree's curves), the class-to-class masses (the Sankey diagram); every
isotropic node is checked against the other classes' nodes at the neighbouring delays (linked at >= 20 %).
Population (``population``; the shape of a single at its delay does not tell its origin): against the baseline
(``--baseline``: intact, ≤0 or both) per delay the class shares (Wilson 95 %), the minimum changed share between
isotropic and the other classes with its signed 95 % interval and noise level, and threshold-free the Kolmogorov-
Smirnov shift of the aspect, the support area and (with polygon orders) the main order's |s_k| distributions with their
noise levels and densities (``dist_shift``, ``kdes``); the same per orientation sector of the major family against the
same sector's baseline (``sector_shift``; the isotropic singles weighted by the sector's share; |s_k| over the main order's
sectors only). Check: the similarity of the delay
means vs the delay difference (gradual change -> nearby delays more similar).
Intact: the intact singles over the class-defining descriptors with their classes, the class boundaries and
kernel densities, once per tree (``intact_distributions``: the no-order singles' aspect and long-axis angle and
|s3|-|s6| of every single; per found order its aspect, psi_k and stretch axis); ``intact_only`` when no pumped single is
labelled.
-> <processing>/delay_tree/{tree.json, tree_<fluence>.png, delay_similarity_<fluence>.png, emb_cache.npz}; the GUI adds
the node images, the figures for the VLM and the comments (comments.json).

Usage::

    python -B -m workbench.steps.delay_tree --name main --labels <singles.csv> [--finals <finals.npz>]
"""

import argparse
import collections
import csv
import json
import os

import numpy as np

from workbench.lib import paths as P


def descriptors(x: np.ndarray):
    """(N, n, n) min-cut images -> area, aspect, angle (deg, (-90, 90], major axis from the column axis): the
    intensity-weighted second moments over the main object (``realspace.main_region``: the Li support's main
    component, holes filled: islands outside it and holes inside it do not count)."""
    from workbench.lib.realspace import main_region

    x = np.clip(np.asarray(x, np.float64), 0, None)
    s = main_region(x)
    n = x.shape[-1]
    yy, xx = np.mgrid[:n, :n]
    out = np.zeros((len(x), 3))
    for i, (im, m) in enumerate(zip(x, s)):
        w = im * m
        t = w.sum()
        if t <= 0:
            out[i] = (0.0, 1.0, 0.0)
            continue
        cy, cx = (w * yy).sum() / t, (w * xx).sum() / t
        a, b = (w * (xx - cx) ** 2).sum() / t, (w * (yy - cy) ** 2).sum() / t
        c = (w * (xx - cx) * (yy - cy)).sum() / t
        ev = np.linalg.eigvalsh([[a, c], [c, b]])
        out[i] = (
            m.mean(),
            np.sqrt(ev[1] / max(ev[0], 1e-12)),
            0.5 * np.degrees(np.arctan2(2 * c, a - b)),
        )
    return out


POLY_LEVEL = {
    3: 0.31,
    4: 0.19,
    5: 0.12,
    6: 0.09,
}  # the upper mode of |s_k| of a polygon order at least:
# down to half-rounded k-gons, at the lower quartile of half-rounded ones at radius 11 px (200 draws, random orientation and
# sub-pixel position, blur 0.8 px; median 0.326 / 0.198 / 0.135 / 0.100, at 22 px 0.351 / 0.211 / 0.150 / 0.114): a margin
# of ~0.01-0.015 below the median, so that a half-rounded population's mode stays above it (the per-single cut is the
# valley below the mode). Sharp ones: 0.62 / 0.39 / 0.27 / 0.21. Noise modes of measured nanorods: k = 3 0.15,
# k = 4 0.02 below aspect 1.1. k = 5, 6: plotted only, not tested (the nanorods' isotropic singles' 90th
# percentiles 0.18 / 0.29)
POLY_NAMES = {3: "triangle", 4: "square"}


def symmetry(x: np.ndarray) -> dict:
    """(N, n, n) min-cut images -> the k-fold symmetry of each single's shape with its stretch removed: the
    intensity-weighted main object (``realspace.main_region``, as ``descriptors``) whitened by its second moments (a stretched polygon -> the regular
    one; the second-moment aspect of a regular polygon is 1, of a stretched one its stretch), then the angular moments
    m_k = sum w r^k e^{ik phi} / sum w r^k, k = 3, 4: s_k = |m_k| (0 for every centrosymmetric shape when k is odd:
    discs, ellipses, rods; a regular triangle ~0.6, a square ~0.4); the base orientation psi_k (deg) folded by the twin
    image (a 180-deg rotation: m_k -> (-1)^k m_k) and by the mirror about the image horizontal (the pump polarisation's
    symmetry; m_k -> conj m_k): [0, 90 / k] for odd k (triangles: 0 = an apex horizontal, 30 = an apex vertical),
    [0, 180 / k] for even k (squares: 0 = a vertex horizontal, 45 = an edge horizontal); for k = 3 the triangle's angle
    to the stretch axis in [0, 30] (0 = stretched along an apex: tall isosceles; 30 = along a base: flat).
    also |s5| and |s6| (the same moments; for the plots only, no psi).
    -> {"s3", "psi3", "rel3", "s4", "psi4", "s5", "s6"}: arrays (N,)."""
    from workbench.lib.realspace import main_region

    x = np.clip(np.asarray(x, np.float64), 0, None)
    sup = main_region(x)
    n = x.shape[-1]
    yy, xx = np.mgrid[:n, :n]
    X, Y = xx.astype(float), -yy.astype(float)  # y up
    out = {k: np.zeros(len(x)) for k in ("s3", "psi3", "rel3", "s4", "psi4", "s5", "s6")}
    for i, (im, m) in enumerate(zip(x, sup)):
        w = im * m
        t = w.sum()
        if t <= 0:
            continue
        cx, cy = (w * X).sum() / t, (w * Y).sum() / t
        u, v = X - cx, Y - cy
        C = (
            np.array(
                [[(w * u * u).sum(), (w * u * v).sum()], [(w * u * v).sum(), (w * v * v).sum()]]
            )
            / t
        )
        ev, V_ = np.linalg.eigh(C)
        if ev[0] <= 1e-12:
            continue
        W = V_ @ np.diag(ev**-0.5) @ V_.T
        z = (W[0, 0] * u + W[0, 1] * v) + 1j * (W[1, 0] * u + W[1, 1] * v)
        r, ph = np.abs(z), np.angle(z)
        axis = np.degrees(np.arctan2(V_[1, 1], V_[0, 1]))  # the stretch (major) axis
        for k in (3, 4):
            mk = (w * r**k * np.exp(1j * k * ph)).sum() / max((w * r**k).sum(), 1e-300)
            a_ = np.degrees(np.angle(mk))
            per = 180.0 if k % 2 else 360.0
            out[f"s{k}"][i] = abs(mk)
            out[f"psi{k}"][i] = abs((a_ + per / 2) % per - per / 2) / k
            if k == 3:
                out["rel3"][i] = abs((a_ - 3 * axis + 90) % 180 - 90) / 3
        for k in (5, 6):  # for the plots only (no order test: a sharp pentagon 0.27, hexagon 0.20)
            out[f"s{k}"][i] = abs(
                (w * r**k * np.exp(1j * k * ph)).sum() / max((w * r**k).sum(), 1e-300)
            )
    return out


def stable_valleys(la: np.ndarray, n_boot: int = 200):
    """The modes and valleys of the kernel density (Gaussian, Scott's bandwidth) of the values ``la`` and, per valley,
    the share of ``n_boot`` bootstrap resamples with a valley between the same two neighbouring modes and the median of
    those resampled valleys (``aspect_cuts`` also for |s_k|). -> (modes, valleys, stability, medians)."""
    from scipy.stats import gaussian_kde

    g = np.linspace(la.min(), la.max(), 400)

    def extrema(x):
        y = gaussian_kde(x)(g)
        return (
            [g[i] for i in range(1, 399) if y[i] >= y[i - 1] and y[i] > y[i + 1]],
            [g[i] for i in range(1, 399) if y[i] <= y[i - 1] and y[i] < y[i + 1]],
        )

    mx, vl = extrema(la)
    rng = np.random.default_rng(0)
    boots = [extrema(rng.choice(la, len(la)))[1] for _ in range(n_boot)]
    stab, med = [], []
    for v in vl:
        lo_, hi_ = (
            max([m for m in mx if m < v], default=g[0]),
            min([m for m in mx if m > v], default=g[-1]),
        )
        w = [
            min((x for x in b if lo_ < x < hi_), key=lambda x: abs(x - v))
            for b in boots
            if any(lo_ < x < hi_ for x in b)
        ]
        stab.append(len(w) / n_boot)
        med.append(float(np.median(w)) if w else float("nan"))
    return mx, vl, stab, med


def minority_cut(lv: np.ndarray, level: float, n_boot: int = 200):
    """A polygon minority in log |s_k| (polygons mixed with other shapes, where ``polygon_order``'s
    nearest-mode valleys fail, e.g. an intermediate mode of rods and squares between the noise and the polygons): the
    densest mode U at >= ``level``, the density minimum between U and the nearest mode below it, at most 0.5 x U's
    density, in >= 80 % of ``n_boot`` bootstrap resamples (each with its own U, minimum and depth). -> (cut, stability,
    U) or None."""
    from scipy.stats import gaussian_kde

    g = np.linspace(lv.min(), lv.max(), 400)

    def one(x):
        y = gaussian_kde(x)(g)
        mx = [i for i in range(1, 399) if y[i] >= y[i - 1] and y[i] > y[i + 1]]
        up = [i for i in mx if g[i] >= np.log(level)]
        if not up:
            return None
        u = max(up, key=lambda i: y[i])
        lo = max([i for i in mx if i < u], default=None)
        if lo is None:
            return None
        m = lo + int(np.argmin(y[lo : u + 1]))
        return (float(g[m]), float(g[u])) if y[m] <= 0.5 * y[u] else None

    r0 = one(lv)
    if r0 is None:
        return None
    rng = np.random.default_rng(0)
    bs = [one(rng.choice(lv, len(lv))) for _ in range(n_boot)]
    ok = [
        b for b in bs if b is not None and abs(b[1] - r0[1]) < np.log(2)
    ]  # the same upper mode (within a factor 2)
    st = len(ok) / n_boot
    return (
        (float(np.exp(np.median([b[0] for b in ok]))), st, float(np.exp(r0[1])))
        if st >= 0.8
        else None
    )


def polygon_order(
    sym: dict, aspect: np.ndarray, spec="auto", n_boot: int = 200, round_aspect: float = 1.1
) -> dict:
    """The data set's polygon orders (tested k = 3, 4, or ``spec``; "none": none). Per k the values |s_k| (every
    single for odd k; for even k the singles below the isotropic cut ``round_aspect``, the only ones that can be
    classified as such: a slightly elongated single whitens to a square, e.g. a second noise mode at 0.15 of measured nanorods
    with aspect 1.1-1.3); k passes if the density of log |s_k| has a valley reproduced in >= 80 % of the bootstrap resamples
    (``stable_valleys``) between two modes, the upper one >= ``POLY_LEVEL[k]``, the valley at most 0.7 x the lower mode's
    density, >= 5 % of the singles below it (the lowest such valley: the cut, the median resampled valley), and at least
    10 singles and 10 % of them above the cut; or, with no lower population, >= 90 % of the singles at >= ``POLY_LEVEL[k]``
    (the cut then half of it); or as a minority (``minority_cut``) with >= 5 singles and 2 % above its
    cut. Every passing k is an order (several, e.g. triangles and squares mixed; a single above both cuts is
    given the higher fold); "order" / "cut" (back-compatible): the order with the most singles above its cut. A given
    k without either takes the cut ``POLY_LEVEL[k]``.
    -> {order (None: no polygons), cut, orders [{k, cut, how, above}], tests, how}."""
    spec = str(spec or "auto").strip().lower()
    if spec in ("none", "0"):
        return {"order": None, "orders": [], "how": "none (given)"}
    ks = [int(spec)] if spec != "auto" else [3, 4]
    tests = {}
    for k in ks:
        use = np.ones(len(aspect), bool) if k % 2 else np.asarray(aspect) < round_aspect
        v = np.clip(np.asarray(sym[f"s{k}"])[use], 1e-4, None)
        r = {"k": k, "n": int(len(v))}
        if len(v) >= 10 and np.log(v).std() > 1e-6:
            from scipy.stats import gaussian_kde

            mx, vl, stab, med = stable_valleys(np.log(v), n_boot)
            r.update(
                modes=[round(float(np.exp(m)), 3) for m in mx],
                valleys=[round(float(np.exp(x)), 3) for x in vl],
                valley_stability=[round(x, 2) for x in stab],
            )
            dens = gaussian_kde(np.log(v))
            for v_, st, md in zip(vl, stab, med):
                up = min([m for m in mx if m > v_], default=None)
                lo = max([m for m in mx if m < v_], default=None)
                # a real two-population dip: a mode on each side, the valley <= 0.7 x the lower of the two
                # densities, and >= 5 % of the singles below the cut (a skewed one-population tail has "stable" valleys)
                if (
                    st >= 0.8
                    and up is not None
                    and lo is not None
                    and np.exp(up) >= POLY_LEVEL[k]
                    and dens(v_)[0] <= 0.7 * min(dens(lo)[0], dens(up)[0])
                    and (v < np.exp(md)).sum() >= max(5, 0.05 * len(v))
                ):
                    r["cut"], r["how"] = round(float(np.exp(md)), 3), "valley"
                    break
            if (
                "cut" not in r and (v >= POLY_LEVEL[k]).mean() >= 0.9
            ):  # polygons only: no lower population
                r["cut"], r["all_polygons"], r["how"] = (
                    round(POLY_LEVEL[k] / 2, 3),
                    True,
                    "all polygons",
                )
            if "cut" not in r:  # a minority of polygons among other shapes
                mc = minority_cut(np.log(v), POLY_LEVEL[k], n_boot)
                if mc and (v >= mc[0]).sum() >= max(5, 0.02 * len(v)):
                    r["cut"], r["how"], r["minority"] = (
                        round(mc[0], 3),
                        "minority",
                        {"stability": round(mc[1], 2), "mode": round(mc[2], 3)},
                    )
        if "cut" not in r and spec != "auto":
            r["cut"], r["how"] = POLY_LEVEL[k], "given"
        r["above"] = int((v >= r["cut"]).sum()) if "cut" in r else 0
        r["passes"] = "cut" in r and (
            spec != "auto" or r.get("how") == "minority" or r["above"] >= max(10, 0.1 * len(v))
        )
        tests[str(k)] = r
    ok = [r for r in tests.values() if r["passes"]]
    if not ok:
        return {"order": None, "orders": [], "tests": tests, "how": "auto: no polygon order"}
    b = max(ok, key=lambda r: r["above"])
    how = "given" if spec != "auto" else "auto"
    return {
        "order": b["k"],
        "cut": b["cut"],
        "orders": [
            {"k": r["k"], "cut": r["cut"], "how": r.get("how"), "above": r["above"]}
            for r in sorted(ok, key=lambda r: r["k"])
        ],
        "tests": tests,
        "how": how,
    }


def poly_sector_names(k: int, ks: int) -> tuple[list[str], list[float]]:
    """The names and boundaries (deg) of ks sectors of a regular k-gon's folded orientation psi_k (``symmetry``)."""
    R = 90.0 / k if k % 2 else 180.0 / k
    e = [x * R / 90.0 for x in sector_edges(ks)]
    if ks <= 1:
        return [f"{POLY_NAMES[k]} (all orientations)"], e
    ends = {
        3: ("apex horizontal ◀▶", "apex vertical ▲▼"),
        4: ("vertex horizontal ◇", "edge horizontal □"),
    }[k]
    names = []
    for j in range(ks):
        c = R / (ks - 1) * j
        lab = (
            ends[0]
            if j == 0
            else ends[1]
            if j == ks - 1
            else "intermediate"
            if ks == 3
            else f"{c:g}°"
        )
        names.append(f"{POLY_NAMES[k]}, {lab} ({e[j]:g}–{e[j + 1]:g}°)")
    return names, e


def auto_sectors(el: np.ndarray, delays: np.ndarray, max_sectors: int, min_cell: int) -> int:
    """The largest k in 1..max_sectors with on average >= min_cell singles of ``el`` per sector (the median over the
    delays with at least min_cell of them, divided by k)."""
    ne = [int(np.sum(el & (delays == d))) for d in np.unique(delays)]
    ne = [x for x in ne if x >= min_cell]
    for kk in range(max_sectors, 1, -1):
        if ne and np.median(ne) / kk >= min_cell:
            return kk
    return 1


def poly_labels(sym, asp, poly: dict, round_aspect) -> np.ndarray:
    """Each single's polygon order (0: none): |s_k| >= the order's cut (even k: only below the isotropic cut);
    a single above the cuts of several orders gets the highest fold."""
    out = np.zeros(len(asp), int)
    for o in sorted(
        poly.get("orders")
        or ([{"k": poly["order"], "cut": poly["cut"]}] if poly.get("order") else []),
        key=lambda o: o["k"],
    ):
        k = o["k"]
        out[(np.asarray(sym[f"s{k}"]) >= o["cut"]) & ((k % 2 == 1) | (asp < round_aspect))] = k
    return out


def shape_classes(
    desc, sym, delays, poly: dict, round_aspect, sectors: dict, max_sectors=3, min_cell=3
):
    """The classes of the singles: without a polygon order (``polygon_order``) exactly ``orientation_classes``
    (isotropic = "round", elongated sectors by the long axis); with orders (several, e.g. triangles and squares)
    the singles of each order (``poly_labels``: the higher fold where they overlap) are polygons: regular ones (aspect
    < ``round_aspect``) in sectors of their folded base orientation psi_k, stretched ones (odd k only) in sectors of
    their stretch axis; the rest as before. ``sectors``: {"elongated", "regular<k>", "stretched<k>"} (or "regular",
    "stretched" for every order): a number or "auto" (per family and order, ``auto_sectors``).
    -> (labels, info {round_aspect, sectors, edges, classes, families, kinds, orders, about, polygon, sectors_by_family,
    axes, edges_by_kind})."""
    asp = desc[:, 1]
    pl = poly_labels(sym, asp, poly, round_aspect)
    ks = sorted({int(x) for x in pl if x})
    names_k = " or ".join(f"{POLY_NAMES[k]}s" for k in ks)
    lab, info = orientation_classes(
        desc,
        delays,
        round_aspect,
        sectors.get("elongated", "auto"),
        max_sectors,
        min_cell,
        use=pl == 0,
    )
    lab = lab.astype(object)
    fam = {c: "isotropic" if c == "round" else "elongated" for c in info["classes"]}
    kinds, order = dict(fam), {}
    about = {
        c: (
            f"isotropic singles (aspect < {round_aspect:g}"
            + (
                f" and not {names_k}: spheres, rods seen along their axis, other shapes)"
                if ks
                else ": spheres, regular polygons, rods seen along their axis)"
            )
        )
        if c == "round"
        else f"elongated singles (rods or rectangles) whose long axis is {c.split(' (')[1].rstrip(')') if ' (' in c else 'at any angle'} from the horizontal"
        for c in info["classes"]
    }
    byfam = {"elongated": info["sectors"]}
    els = [c for c in info["classes"] if c != "round"]
    axes = {
        c: (info["edges"][j], info["edges"][j + 1]) for j, c in enumerate(els)
    }  # the long axis's range (deg)
    ebk = {"elongated": info["edges"]}
    el = asp >= round_aspect
    for k in ks:
        sk = lambda nm: sectors.get(f"{nm}{k}", sectors.get(nm, "auto"))  # noqa: E731
        reg = (pl == k) & ~el
        kr = (
            auto_sectors(reg, delays, max_sectors, min_cell)
            if sk("regular") == "auto"
            else int(sk("regular"))
        )
        names, e = poly_sector_names(k, kr)
        jj = np.clip(np.searchsorted(e, np.asarray(sym[f"psi{k}"]), side="right") - 1, 0, kr - 1)
        lab[reg] = np.array(names, dtype=object)[jj[reg]]
        byfam[f"regular{k}"] = kr
        ebk[f"regular{k}"] = [
            x * 90.0 / (90.0 / k if k % 2 else 180.0 / k) for x in e
        ]  # on a 0-90 scale
        for j, c in enumerate(names):
            info["classes"].append(c)
            fam[c], kinds[c], order[c] = "polygon", "regular", k
            about[c] = (
                f"regular {POLY_NAMES[k]}s ({k}-fold symmetric, aspect < {round_aspect:g}) whose orientation, folded by "
                f"the twin image and the mirror about the horizontal, is {e[j]:g}–{e[j + 1]:g}°"
                + (
                    " (0 = an apex horizontal ◀ ▶, 30 = an apex vertical ▲ ▼)"
                    if k == 3
                    else " (0 = a vertex horizontal ◇, 45 = an edge horizontal □)"
                )
            )
        if k % 2:
            st = (pl == k) & el
            ks_ = (
                auto_sectors(st, delays, max_sectors, min_cell)
                if sk("stretched") == "auto"
                else int(sk("stretched"))
            )
            sn = sector_names(ks_)
            jj = np.clip(
                np.searchsorted(sector_edges(ks_), np.abs(desc[:, 2]), side="right") - 1, 0, ks_ - 1
            )
            lab[st] = np.array([f"stretched {POLY_NAMES[k]}, {x}" for x in sn], dtype=object)[
                jj[st]
            ]
            byfam[f"stretched{k}"] = ks_
            se = sector_edges(ks_)
            ebk[f"stretched{k}"] = se
            for j, x in enumerate(sn):
                c = f"stretched {POLY_NAMES[k]}, {x}"
                axes[c] = (se[j], se[j + 1])
                info["classes"].append(c)
                fam[c], kinds[c], order[c] = "polygon", "stretched", k
                about[c] = (
                    f"stretched {POLY_NAMES[k]}s ({k}-fold symmetric once the stretch is removed, aspect ≥ {round_aspect:g}) "
                    f"whose stretch axis is {x.split(' (')[1].rstrip(')') if ' (' in x else 'at any angle'} from the horizontal; "
                    "shape angle 0 = tall isosceles (stretched along an apex), 30 = flat (along a base)"
                )
    info.update(
        families=fam,
        kinds=kinds,
        orders=order,
        about=about,
        polygon=poly,
        sectors_by_family=byfam,
        axes=axes,
        edges_by_kind=ebk,
        poly_orders=ks,
    )
    return lab.astype(str), info


def sec_edges(info: dict, family: str):
    """The sector boundaries (0-90 scale) of a family's tiles for the isotropic singles' weights in ``sector_shift``
    : the elongated sectors', a polygon family's regular ones when it has no stretched classes and one order;
     else None (its kinds or orders differ: equal weights)."""
    cs = [c for c in info["classes"] if info["families"][c] == family]
    kinds = {info["kinds"][c] for c in cs}
    ords = {info.get("orders", {}).get(c) for c in cs}
    if len(kinds) != 1 or len(ords) != 1:
        return None
    kd, o = kinds.pop(), ords.pop()
    return info["edges_by_kind"].get(kd if o is None else f"{kd}{o}")


def sector_edges(k: int) -> list[float]:
    """The boundaries (deg, over 0-90) of k orientation sectors centred on the axis directions 0, 90 / (k - 1), ...,
    90 deg (k >= 2; k = 1: one sector): the horizontal and vertical sectors are half as wide as the others in |theta|
    (+theta and -theta are folded together), e.g. k = 3: 0, 22.5, 67.5, 90."""
    if k <= 1:
        return [0.0, 90.0]
    step = 90.0 / (k - 1)
    return [0.0] + [step * (j + 0.5) for j in range(k - 1)] + [90.0]


def sector_names(k: int) -> list[str]:
    e = sector_edges(k)
    if k == 1:
        return ["elongated (all angles)"]
    special = {0.0: "horizontal", 90.0: "vertical", 45.0: "diagonal"}
    return [
        f"{special.get(round(90.0 / (k - 1) * j, 6), f'{90.0 / (k - 1) * j:g}°')} axis ({e[j]:g}–{e[j + 1]:g}°)"
        for j in range(k)
    ]


def orientation_classes(
    desc: np.ndarray,
    delays: np.ndarray,
    round_aspect=1.1,
    sectors="auto",
    max_sectors=3,
    min_cell=3,
    use=None,
):
    """Orientation classes from the reconstructions alone (no labels used).
    - round: aspect < ``round_aspect`` (near-isotropic: the orientation is not defined; note that a rod seen along its
      axis looks round too, the reconstructions being 2D projections);
    - elongated: theta = |angle of the real-space major axis from the image horizontal| in [0, 90] deg (+theta and
      -theta folded), in k sectors centred on equally spaced axis directions (``sector_edges``); k the largest in
      1..``max_sectors`` with on average >= ``min_cell`` singles per sector (the median over the delays with at least
      ``min_cell`` elongated singles of their elongated singles / k; spherical samples elongate only at some
      delays and possibly in one direction, the pump polarisation, so empty sectors must not force k = 1), or
      ``sectors``.
    ``use``: the singles that may be elongated (not the polygons; the others "round", relabelled by the caller).
    -> (class per single, info {round_aspect, sectors, edges, classes})."""
    thr = float(round_aspect)
    theta = np.abs(desc[:, 2])
    el = (desc[:, 1] >= thr) & (np.ones(len(desc), bool) if use is None else np.asarray(use, bool))

    def assign(t, k):
        return np.clip(np.searchsorted(sector_edges(k), t, side="right") - 1, 0, k - 1)

    if sectors == "auto":
        k = auto_sectors(el, delays, max_sectors, min_cell)
    else:
        k = int(sectors)
    names = sector_names(k)
    lab = np.where(el, np.array(names, dtype=object)[assign(theta, k)], "round")
    return lab.astype(str), {
        "round_aspect": thr,
        "sectors": k,
        "edges": sector_edges(k),
        "classes": ["round", *names],
    }


NOPUMP = -1e9  # the intact singles (fluence 0, no pump): the first column of every tree
LE0 = (
    -1e8
)  # the pumped singles at delays <= 0 (before or at the pump's arrival), pooled: the second column
BASELINES = {"intact": {NOPUMP}, "le0": {LE0}, "both": {NOPUMP, LE0}}


def dlabel(d):
    return "intact" if d == NOPUMP else "≤0" if d == LE0 else d


def dtext(d) -> str:
    x = dlabel(d)
    return x if isinstance(x, str) else f"{x:g}"


def aspect_cuts(aspect: np.ndarray, round_aspect: float, spec="auto", n_boot: int = 200) -> dict:
    """The aspect-ratio cuts of the nodes above the round cut. ``spec`` a list "1.6, 2.4", or "auto": the
    valleys of the kernel density (Gaussian, Scott's bandwidth) of log(aspect) over the fluence's elongated singles
    (all delays pooled) that are reproducible: a resample has a valley between the same two neighbouring modes in at
    least 80 % of ``n_boot`` bootstrap resamples (a bootstrap test of the dip: a shallow but reproducible dip counts, a
    noise wiggle does not); the cut at the median of the resampled valleys; none for a single mode.
    -> {cuts, modes, valleys, valley_stability, how}."""
    if spec not in (None, "", "auto"):
        cuts = sorted(
            {round(float(x), 3) for x in str(spec).replace(";", ",").split(",") if x.strip()}
        )
        return {"cuts": [c for c in cuts if c > round_aspect], "how": "given"}
    la = np.log(aspect[aspect >= round_aspect])
    if len(la) < 10 or la.std() < 1e-6:
        return {"cuts": [], "modes": [], "valleys": [], "how": "auto: too few elongated singles"}
    mx, vl, stab, med = stable_valleys(la, n_boot)
    cuts = [round(float(np.exp(m)), 2) for st, m in zip(stab, med) if st >= 0.8]
    return {
        "cuts": cuts,
        "modes": [round(float(np.exp(m)), 2) for m in mx],
        "valleys": [round(float(np.exp(v)), 2) for v in vl],
        "valley_stability": [round(st, 2) for st in stab],
        "how": "auto: stable density valleys",
    }


def bin_names(round_aspect: float, cuts: list) -> list[str]:
    e = [round_aspect, *cuts]
    return [f"{lo:g}–{hi:g}" for lo, hi in zip(e, e[1:])] + [f"≥ {e[-1]:g}"]


def class_tree(Zn, ci, dl, delays, keys_of, desc, ref_singles, a, edges_aspect=None, extra=None):
    """Nodes = (delay, aspect bin) of a class (was k-means per delay): the singles of the delay whose aspect is in
    the bin (``edges_aspect`` [round cut, cuts..., inf]; None: one bin, the round class); size, centroid, medoid hit,
    median descriptors (no display sub-groups); the links across all classes: ``flows``.
    -> nodes, centroids {id: c}."""
    nodes, cents = [], {}
    nb = 1 if edges_aspect is None else len(edges_aspect) - 1
    for d in delays:
        di = ci[dl[ci] == d]
        if len(di) == 0:
            continue  # a delay without singles of this class: the next delay links to the last one present
        b_of = (
            np.zeros(len(di), int)
            if edges_aspect is None
            else np.clip(np.searchsorted(edges_aspect, desc[di, 1], side="right") - 1, 0, nb - 1)
        )
        for b in range(nb):
            m = di[b_of == b]
            if not len(m):
                continue
            cen = Zn[m].mean(0)
            cen /= max(np.linalg.norm(cen), 1e-12)
            med = m[int(np.argmax(Zn[m] @ cen))]
            node = {
                "id": len(nodes),
                "delay": d,
                "bin": b,
                "n": int(len(m)),
                "medoid": list(keys_of(med)),
                "area": float(np.median(desc[m, 0])),
                "aspect": float(np.median(desc[m, 1])),
                "theta": float(np.median(np.abs(desc[m, 2]))),
                "reference_singles": int(sum(keys_of(j) in ref_singles for j in m)),
                "members": [list(keys_of(j)) for j in m],
            }
            node.update(
                {nm: float(np.median(arr[m])) for nm, arr in (extra or {}).items()}
            )  # e.g. the polygon's symmetry
            nodes.append(node)
            cents[node["id"]] = cen
    return nodes, cents


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval of a share k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, mid - half)), float(min(1.0, mid + half))


def dist_shift(
    vals,
    dl,
    delays,
    base,
    rng,
    n_boot: int = 2000,
    min_n: int = 10,
    words=("less elongated", "more elongated"),
) -> list[dict]:
    """Threshold-free change of a descriptor's distribution per delay (rods round gradually, so a single round cut
    misses most of it): the median (bootstrap 95 %) and the Kolmogorov-Smirnov distance D of the delay's distribution
    from the baseline's = max over all thresholds t of |share(x < t) - baseline share(x < t)|, i.e. the largest minimum
    changed share over every cut (direction ``words``: towards smaller / larger values; the t of the maximum); its noise
    level = the 95th percentile of D for n and n0 drawn from the baseline itself. A pumped delay > 0 with fewer than ``min_n`` singles
    is flagged ("few"; tree_stats_check part a: a moderate shift is mostly missed and D is biased upward) and gets a
    "pooled" D over it and its nearest pumped delays > 0 outside the baseline until at least ``min_n`` singles."""
    vals = np.asarray(vals, float)
    a0 = np.sort(vals[base])
    base_d = set(np.asarray(dl)[base].tolist())
    grid = np.unique(np.concatenate([vals, [np.inf]]))

    def ks(x, y):
        fx = np.searchsorted(np.sort(x), grid, side="left") / len(x)
        fy = np.searchsorted(np.sort(y), grid, side="left") / len(y)
        d = fx - fy
        j = int(np.argmax(np.abs(d)))
        return float(abs(d[j])), float(grid[j]), float(d[j])

    def shift(x):
        D, t, sgn = ks(x, a0)
        nl = np.quantile(
            [ks(rng.choice(a0, len(x)), rng.choice(a0, len(a0)))[0] for _ in range(n_boot // 4)],
            0.95,
        )
        return {
            "ks": D,
            "ks_threshold": t,
            "ks_direction": words[0] if sgn > 0 else words[1] if sgn < 0 else "",
            "ks_noise95": float(nl),
            "ks_significant": bool(D > nl),
        }

    out = []
    for d in delays:
        x = vals[dl == d]
        if not len(x) or not len(a0):
            out.append({"delay": dlabel(d), "n": int(len(x))})
            continue
        med = [np.median(rng.choice(x, len(x))) for _ in range(n_boot // 4)]
        out.append(
            {
                "delay": dlabel(d),
                "n": int(len(x)),
                "median": float(np.median(x)),
                "median_ci": [float(np.quantile(med, 0.025)), float(np.quantile(med, 0.975))],
                **shift(x),
            }
        )
    pumped = [i for i, d in enumerate(delays) if d > 0 and d not in base_d]
    for i in pumped:
        if out[i]["n"] >= min_n or not len(a0):
            continue
        out[i]["few"] = True
        take, j = [i], 1
        while sum(out[k]["n"] for k in take) < min_n and (i - j in pumped or i + j in pumped):
            take += [k for k in (i + j, i - j) if k in pumped]
            j += 1
        m = np.isin(dl, [delays[k] for k in take])
        if len(take) > 1 and m.sum():
            out[i]["pooled"] = {
                "delays": [dlabel(delays[k]) for k in sorted(take)],
                "n": int(m.sum()),
                **shift(vals[m]),
            }
    return out


def aspect_shift(aspect, dl, delays, base, rng, n_boot: int = 2000, min_n: int = 10) -> list[dict]:
    """``dist_shift`` of the aspect ratio (the median as "median_aspect")."""
    out = dist_shift(aspect, dl, delays, base, rng, n_boot, min_n)
    for r in out:
        if "median" in r:
            r["median_aspect"] = r.pop("median")
    return out


def value_density(v, g, log: bool, floor: float | None = None, ends: tuple | None = None):
    """the Gaussian kernel density (Scott's bandwidth) of the values ``v`` at the points ``g``, as a
    density of the values (per unit of v; None below 3 values). ``log`` (the aspect, the area, |s_k|: positive, a ratio
    or a size): estimated on log v and back-transformed, p(v) = p(log v) / v (transformation KDE; Wand, Marron & Ruppert
    1991), reflected at log(floor) for a floor > 0 (the aspect's 1); else (the angles) on the values themselves,
    reflected at both ``ends`` of their range or at ``floor``. Shared by the GUI's tree and the article notebook."""
    from scipy.stats import gaussian_kde

    v, g = np.asarray(v, float), np.asarray(g, float)
    v = v[np.isfinite(v) & (v > 0)] if log else v[np.isfinite(v)]
    if len(v) < 3:
        return None
    t, tg = (np.log(v), np.log(np.clip(g, 1e-300, None))) if log else (v, g)
    if np.std(t) < 1e-9:
        return None
    f = (np.log(floor) if floor is not None and floor > 0 else None) if log else floor
    e = None if log else ends
    h = gaussian_kde(t).factor * np.std(t, ddof=1)  # the bandwidth of the data themselves
    if e is not None:
        r, w = np.concatenate([t, 2 * e[0] - t, 2 * e[1] - t]), 3
    elif f is not None:
        r, w = np.concatenate([t, 2 * f - t]), 2
    else:
        r, w = t, 1
    d = w * gaussian_kde(r, bw_method=h / np.std(r, ddof=1))(tg)
    return np.where(g > 0, d / np.clip(g, 1e-300, None), 0.0) if log else d


def density_grid(lo: float, hi: float, n: int, log: bool, vmin: float | None = None) -> np.ndarray:
    """The points of a stored density over [lo, hi]: geometric for a log-value density (from the smallest value / 1.5
    where lo <= 0), else linear."""
    if not log or hi <= 0:  # no positive range: linear (value_density then has no positive values)
        return np.linspace(lo, hi, n)
    lo = lo if lo > 0 else (vmin or hi * 1e-3) / 1.5
    return np.geomspace(lo, hi, n)


def intact_distributions(
    desc, sym, lab, poly: dict, info: dict, cuts: list, round_aspect: float, n_grid: int = 120
) -> dict:
    """The intact singles over the descriptors that define the classes: per panel the values and the
    classes of its singles, the class boundaries and a Gaussian kernel density (Scott's bandwidth) on a grid, for a
    histogram stacked by class with the density on top. Two rows: the singles of no polygon order (the
    aspect ratio, the isotropic cut and the aspect-bin cuts; the long-axis angle 0-90 deg of the elongated
    ones, the sector boundaries) and |s3|, |s4| (and |s5|, |s6|, plotted only) of every single (the level of
    an order's upper mode, the found or the candidate cut; an even order is still decided and assigned from the singles
    below the isotropic cut, ``polygon_order``); then per found order its singles' aspect (the second-moment stretch),
    the regular ones' orientation psi_k and the stretched ones' stretch axis (their sectors). Every axis linear;
    the densities (``value_density``): the angles' of the values, reflected at the ends of their range;
    the aspect's and |s_k|'s of the log values (back-transformed), the aspect's reflected at 1. Stored as densities of
    the values (``scale`` "lin"; ``kde`` the estimation space; older trees stored log-value densities, "log")."""

    lab = np.asarray(lab, dtype=object)

    def panel(
        key, label, v, m, kde, lo, hi, marks, floor=None
    ):  # kde: "log" or "lin"; floor: a hard lower bound (the aspect's 1, |s_k|'s 0)
        v, cl = np.asarray(v, float)[m], lab[m]
        ok = np.isfinite(v)
        v, cl = v[ok], cl[ok]
        out = {
            "key": key,
            "label": label,
            "scale": "lin",
            "kde": kde,
            "n": int(len(v)),
            "values": [round(float(x), 4) for x in v],
            "classes": [str(c) for c in cl],
            "marks": marks,
            "grid": [],
            "density": [],
        }
        if not len(v):
            return out
        if (
            lo is None
        ):  # the range: the values' with a margin, the marks inside, not below the bound
            lo_, hi_ = float(v.min()), float(v.max())
            for mk in marks:
                lo_, hi_ = min(lo_, mk["x"]), max(hi_, mk["x"])
            pad = 0.1 * max(hi_ - lo_, 0.05 * max(abs(hi_), 1e-3))
            lo, hi = lo_ - pad, hi_ + pad
            if floor is not None:
                lo = max(lo, float(floor))
        out.update(lo=float(lo), hi=float(hi))
        log = kde == "log"
        g = density_grid(lo, hi, n_grid, log, float(v[v > 0].min()) if (v > 0).any() else None)
        d = value_density(v, g, log, floor=floor, ends=None if floor is not None else (lo, hi))
        if d is not None:
            out.update(grid=[float(f"{x:.6g}") for x in g], density=[float(f"{y:.5g}") for y in d])
        return out

    # row 0 the singles of no polygon order (their aspect, the elongated ones' long-axis angle) and
    # |s3|-|s6| (always: a polygon minority or two orders mixed show there); row 1 every found order (its aspect, the
    # regular ones' orientation psi_k, the stretched ones' stretch axis), none if no order was found
    asp, theta = desc[:, 1], np.abs(desc[:, 2])
    kinds, ords, se = info.get("kinds", {}), info.get("orders", {}), info.get("edges_by_kind", {})
    korder = np.array([ords.get(c, 0) for c in lab])
    tests = poly.get("tests") or {}
    found = {
        o["k"]: o
        for o in (
            poly.get("orders")
            or ([{"k": poly["order"], "cut": poly["cut"]}] if poly.get("order") else [])
        )
    }
    panels = []
    nopoly = korder == 0
    panels.append(
        panel(
            "aspect",
            "aspect ratio (long / short axis)"
            + (" of the singles of no polygon order" if found else ""),
            asp,
            nopoly,
            "log",
            None,
            None,
            [{"x": float(round_aspect), "label": f"isotropic cut {round_aspect:g}"}]
            + [{"x": float(c), "label": f"aspect bin cut {c:g}"} for c in cuts],
            floor=1.0,
        )
        | {"row": 0}
    )
    panels.append(
        panel(
            "theta",
            "long-axis angle from the horizontal (deg; elongated singles)",
            theta,
            nopoly & (asp >= round_aspect),
            "lin",
            0.0,
            90.0,
            [
                {"x": float(x), "label": f"sector boundary {x:g}°"}
                for x in (se.get("elongated") or info.get("edges") or [])[1:-1]
            ],
        )
        | {"row": 0}
    )
    for kk in (3, 4, 5, 6):
        t = tests.get(str(kk)) or {}
        mk = [
            {
                "x": float(POLY_LEVEL[kk]),
                "label": f"level of an order's upper mode {POLY_LEVEL[kk]:g}"
                + (" (plotted only: no order test for k > 4)" if kk > 4 else ""),
            }
        ]
        if kk in found:
            mk.append(
                {
                    "x": float(found[kk]["cut"]),
                    "label": f"polygon cut {found[kk]['cut']:g} (order {kk} found"
                    + (f", {found[kk]['how']}" if found[kk].get("how") else "")
                    + ")",
                }
            )
        elif t.get("cut") is not None:
            mk.append(
                {
                    "x": float(t["cut"]),
                    "label": f"candidate cut {t['cut']:g} (no order: {t.get('above', 0)} singles above"
                    + ("" if kk % 2 else " among those below the isotropic cut")
                    + ")",
                }
            )
        # every single plotted for both k; an even order is still decided and assigned from the singles
        # below the isotropic cut only (a whitened rod looks square: measured nanorods have a median |s4| of 0.23), so rods stay elongated
        sv = np.clip(np.asarray(sym[f"s{kk}"], float), 1e-4, None)
        pn = panel(
            f"symmetry{kk}",
            f"{kk}-fold symmetry |s{kk}| (stretch removed; lower = rounder"
            + (
                "; a square order is decided and assigned below the isotropic cut only: a rod looks square once "
                "unstretched"
                if kk == 4
                else "; plotted only, no order test"
                if kk > 4
                else ""
            )
            + ")",
            sv,
            np.ones(len(asp), bool),
            "log",
            None,
            None,
            mk,
            floor=0.0,
        )
        pn["regular"] = [
            bool(x) for x in (asp[np.isfinite(sv) & (sv > 0)] < round_aspect)
        ]  # per value: below the isotropic cut
        panels.append(pn | {"row": 0})
    for k in sorted(
        found
    ):  # the second row: every found order's own panels (none for an order not found, e.g. k > 4)
        R = 90.0 / k if k % 2 else 180.0 / k
        mine = korder == k
        panels.append(
            panel(
                f"aspect{k}",
                f"{POLY_NAMES[k]}s' aspect (second moments: the stretch; regular below the isotropic cut)",
                asp,
                mine,
                "log",
                None,
                None,
                [{"x": float(round_aspect), "label": f"isotropic cut {round_aspect:g}"}]
                + (
                    [{"x": float(c), "label": f"aspect bin cut {c:g}"} for c in cuts]
                    if k % 2
                    else []
                ),  # stretched ones: aspect lanes
                floor=1.0,
            )
            | {"row": 1}
        )
        reg = mine & np.array([kinds.get(c) == "regular" for c in lab])
        e = [x * R / 90.0 for x in (se.get(f"regular{k}") or [0.0, 90.0])]
        panels.append(
            panel(
                f"orientation{k}",
                f"regular {POLY_NAMES[k]}s' orientation psi{k} (deg, 0-{R:g})",
                sym[f"psi{k}"],
                reg,
                "lin",
                0.0,
                R,
                [{"x": float(round(x, 3)), "label": f"sector boundary {x:g}°"} for x in e[1:-1]],
            )
            | {"row": 1}
        )
        st = mine & np.array([kinds.get(c) == "stretched" for c in lab])
        if st.any():
            panels.append(
                panel(
                    f"axis{k}",
                    f"stretched {POLY_NAMES[k]}s' stretch axis from the horizontal (deg)",
                    theta,
                    st,
                    "lin",
                    0.0,
                    90.0,
                    [
                        {"x": float(x), "label": f"sector boundary {x:g}°"}
                        for x in (se.get(f"stretched{k}") or [0.0, 90.0])[1:-1]
                    ],
                )
                | {"row": 1}
            )
    return {
        "n": int(len(lab)),
        "classes": sorted({str(c) for c in lab}, key=list(info["classes"]).index),
        "panels": panels,
        "counts": dict(collections.Counter(str(c) for c in lab)),
    }


def kdes(vals, dl, delays, base, n_grid: int = 80, bound: float = 0.0) -> dict:
    """Kernel densities per delay and for the baseline (the distributions themselves, beside their KS distances;
    Scott's bandwidth per column: wide for few singles), on one grid: ``value_density`` of the log values, back-
    transformed (the aspect, the area and |s_k|, as the intact panels), reflected at ``bound`` > 0 (the
    aspect's 1); stored as densities of the values (``scale`` "lin"; older trees "log", log-value densities).
    None below 3 singles."""
    v = np.asarray(vals, float)
    v = np.where(np.isfinite(v) & (v > 0), v, np.nan)  # an empty image (area 0) left out
    if not np.isfinite(v).any():
        return {
            "grid": [],
            "scale": "lin",
            "kde": "log",
            "baseline": None,
            "by_delay": [None for _ in delays],
            "n": [int((dl == d).sum()) for d in delays],
        }
    lo, hi = np.exp(np.nanquantile(np.log(v), [0.005, 0.995]))
    pad = np.exp(0.15 * max(np.log(hi / lo), 1e-3))  # the margin in log units
    g = np.geomspace(max(lo / pad, bound) if bound > 0 else lo / pad, hi * pad, n_grid)

    def k(x):
        d = value_density(x, g, True, floor=bound if bound > 0 else None)
        return None if d is None else [float(f"{y:.4g}") for y in d]

    return {
        "grid": [float(f"{x:.6g}") for x in g],
        "scale": "lin",
        "kde": "log",
        "baseline": k(v[base]),
        "by_delay": [k(v[dl == d]) for d in delays],
        "n": [int((dl == d).sum()) for d in delays],
    }


def sector_shift(
    vals,
    dl,
    delays,
    base,
    ocls,
    classes,
    edges,
    rng,
    n_boot: int = 2000,
    min_n: int = 10,
    words=("less elongated", "more elongated"),
    sector_classes=None,
) -> dict:
    """The change of a descriptor by in-plane orientation (e.g. along the pump polarisation, also for spherical
    samples that elongate). Per sector c and delay: the singles compatible with c = its elongated singles (weight 1)
    and the round ones (orientation undefined; weight f_c = the sector's share of the baseline's singles of the sectors,
    or by the sectors' widths below 30 of them, e.g. spherical particles), against the same selection of the baseline
    (was the whole baseline, which a class selection biases, e.g. polygons regular below the isotropic cut); the
    KS distance of the weighted cumulative distributions and its noise level (the same statistic for n singles drawn
    with their classes from the baseline, the baseline resampled too); per row also the sector's baseline median; weighted median; effective n = (sum w)^2 / sum w^2, below ``min_n`` flagged "few" and
    pooled over the nearest pumped delays > 0. -> {sector: [row per delay]}."""
    vals, ocls, dl = np.asarray(vals, float), np.asarray(ocls), np.asarray(dl)
    secs = [c for c in (sector_classes or classes) if c != "round"]  # the major family's sectors
    bi = np.where(base)[0]
    if not len(bi) or not secs:
        return {}
    el0 = base & np.isin(ocls, secs)
    if el0.sum() >= 30:
        f = {c: float((ocls[el0] == c).mean()) for c in secs}
    else:
        w_ = np.diff(edges) / 90.0 if edges is not None else []
        f = (
            {c: float(w_[j]) for j, c in enumerate(secs)}
            if len(w_) == len(secs)
            else {c: 1 / len(secs) for c in secs}
        )
    grid = np.unique(np.concatenate([vals, [np.inf]]))

    def cdf(x, w):
        o = np.argsort(x)
        cw = np.concatenate([[0.0], np.cumsum(w[o])]) / w.sum()
        return cw[np.searchsorted(x[o], grid, side="left")]

    def compat(idx, c):
        idx = idx[(ocls[idx] == c) | (ocls[idx] == "round")]
        return idx, np.where(ocls[idx] == c, 1.0, f[c])

    base_d = set(dl[base].tolist())

    def wmedian(j, w):
        o = np.argsort(vals[j])
        mid = (
            np.cumsum(w[o]) - w[o] / 2
        ) / w.sum()  # each value at the middle of its weight (np.median for equal weights)
        return float(np.interp(0.5, mid, vals[j][o]))

    def stat(idx, c):
        # against the sector's own baseline (the baseline singles compatible with c, the same weights): a
        # selection by the class (e.g. regular polygons below the isotropic cut, stretched ones above) is in both
        j, w = compat(idx, c)
        jb, wb = compat(bi, c)
        if not len(j) or w.sum() <= 0 or not len(jb) or wb.sum() <= 0:
            return None
        d = cdf(vals[j], w) - cdf(vals[jb], wb)
        k = int(np.argmax(np.abs(d)))
        nl = []
        for _ in range(n_boot // 4):
            jj, ww = compat(rng.choice(bi, len(idx)), c)
            j0, w0 = compat(rng.choice(bi, len(bi)), c)
            nl.append(
                float(np.max(np.abs(cdf(vals[jj], ww) - cdf(vals[j0], w0))))
                if len(jj) and ww.sum() > 0 and w0.sum() > 0
                else 0.0
            )
        noise = float(np.quantile(nl, 0.95))
        return {
            "n": int((ocls[j] == c).sum()),
            "n_round": int((ocls[j] == "round").sum()),
            "n_eff": round(float(w.sum() ** 2 / (w**2).sum()), 1),
            "median": wmedian(j, w),
            "baseline_median": wmedian(jb, wb),
            "ks": float(abs(d[k])),
            "ks_threshold": float(grid[k]),
            "ks_direction": words[0] if d[k] > 0 else words[1] if d[k] < 0 else "",
            "ks_noise95": noise,
            "ks_significant": bool(abs(d[k]) > noise),
        }

    out = {}
    pumped = [i for i, d in enumerate(delays) if d > 0 and d not in base_d]
    for c in secs:
        rows = []
        for d in delays:
            r = stat(np.where(dl == d)[0], c)
            rows.append({"delay": dlabel(d), **(r or {"n": 0})})
        for i in pumped:
            if rows[i].get("n_eff", 0) >= min_n or "ks" not in rows[i]:
                continue
            rows[i]["few"] = True
            take, j = [i], 1
            while sum(rows[k].get("n_eff", 0) for k in take) < min_n and (
                i - j in pumped or i + j in pumped
            ):
                take += [k for k in (i + j, i - j) if k in pumped]
                j += 1
            if len(take) > 1:
                r = stat(np.where(np.isin(dl, [delays[k] for k in take]))[0], c)
                if r:
                    rows[i]["pooled"] = {"delays": [dlabel(delays[k]) for k in sorted(take)], **r}
        out[c] = rows
    return out


def population(
    dl,
    ocls,
    delays,
    baseline,
    classes: list,
    n_boot: int = 2000,
    aspect=None,
    area=None,
    edges=None,
    symmetry=None,
    sector_classes=None,
    symmetry_use=None,
    symmetry_sectors=None,
) -> dict:
    """The class shares per delay against the baseline (``baseline`` in BASELINES: the intact singles, the delays <= 0
    or both; the shares before the pump acts; no origin assumed) and the minimum changed share on the shape level (round
    vs elongated: the orientation sectors are a random projection): |round share - baseline round share| = the smallest
    fraction of particles that must have changed shape, in either direction (rods to round, spheres to elongated); 95 %
    intervals: Wilson for the shares, a binomial bootstrap for the change; its noise level with the baseline's round
    share. the aspect and the size (support area, pixels of the processing's binning) distributions: their KS
    shifts (``dist_shift``) and densities (``kdes``); both by orientation sector (``sector_shift``; the major
    family's). with a polygon order also its symmetry |s_k| (a polygon rounding off: decreasing)."""
    rng = np.random.default_rng(1)
    ocls = np.asarray(ocls)
    bset = BASELINES[baseline]
    base = np.isin(dl, list(bset))
    n0 = int(base.sum())
    c0 = np.array([int((ocls[base] == c).sum()) for c in classes])
    rows = []
    for d in delays:
        m = dl == d
        n = int(m.sum())
        cnt = np.array([int((ocls[m] == c).sum()) for c in classes])
        kr, kr0 = (
            (int(cnt[classes.index("round")]), int(c0[classes.index("round")]))
            if "round" in classes
            else (0, 0)
        )
        q, q0 = kr / max(n, 1), kr0 / max(n0, 1)
        tv = abs(q - q0) if n and n0 else float("nan")
        lo = hi = noise = float("nan")
        if n and n0:
            # the shares drawn from their Jeffreys posteriors (a share 0 / 12 is not known to be 0: the noise level
            # would be 0 and any change significant)
            qs, q0s = (
                rng.beta(kr + 0.5, n - kr + 0.5, n_boot),
                rng.beta(kr0 + 0.5, n0 - kr0 + 0.5, n_boot),
            )
            lo, hi = (
                float(x) for x in np.quantile(qs - q0s, [0.025, 0.975])
            )  # the signed change's 95 % interval
            nl = np.abs(rng.binomial(n, q0s) / n - rng.binomial(n0, q0s) / n0)
            noise = float(np.quantile(nl, 0.95))
        rows.append(
            {
                "delay": dlabel(d),
                "n": n,
                "in_baseline": bool(d in bset),
                "shares": {
                    c: {
                        "k": int(k),
                        "share": float(k / n) if n else float("nan"),
                        "ci": wilson(int(k), n),
                    }
                    for c, k in zip(classes, cnt)
                },
                "round": kr,
                "changed": tv,
                "change_ci": [lo, hi],
                "noise95": noise,
                "significant": bool(tv > noise),
                "direction": ""
                if not (n and n0)
                else "to isotropic"
                if q > q0
                else "to elongated"
                if q < q0
                else "",
            }
        )
    out = {
        "baseline_kind": baseline,
        "baseline_columns": [dlabel(d) for d in delays if d in bset],
        "classes": list(classes),
        "baseline": {
            "n": n0,
            "shares": {
                c: {"k": int(k), "share": float(k / max(n0, 1)), "ci": wilson(int(k), n0)}
                for c, k in zip(classes, c0)
            },
        },
        "by_delay": rows,
    }
    if n0 == 0:
        return out
    if aspect is not None:  # the threshold-free change (main statistic)
        aspect = np.asarray(aspect, float)
        for r, sh in zip(rows, aspect_shift(aspect, dl, delays, base, rng, n_boot)):
            r.update({k: v for k, v in sh.items() if k not in ("delay", "n")})
        out["baseline"]["median_aspect"] = float(np.median(aspect[base]))
        out["kde_aspect"] = kdes(aspect, dl, delays, base, bound=1.0)
        out["by_sector"] = sector_shift(
            aspect,
            dl,
            delays,
            base,
            ocls,
            classes,
            edges,
            rng,
            n_boot,
            sector_classes=sector_classes,
        )
    if area is not None:  # the size
        area = np.asarray(area, float)
        for r, sh in zip(
            rows, dist_shift(area, dl, delays, base, rng, n_boot, words=("smaller", "larger"))
        ):
            r["size"] = {k: v for k, v in sh.items() if k not in ("delay", "n")}
        out["baseline"]["median_area"] = float(np.median(area[base]))
        out["kde_area"] = kdes(area, dl, delays, base)
        out["by_sector_size"] = sector_shift(
            area,
            dl,
            delays,
            base,
            ocls,
            classes,
            edges,
            rng,
            n_boot,
            words=("smaller", "larger"),
            sector_classes=sector_classes,
        )
    if (
        symmetry is not None
    ):  # the polygon order's symmetry |s_k| (``symmetry_use``: the singles it holds for)
        mu = np.ones(len(dl), bool) if symmetry_use is None else np.asarray(symmetry_use, bool)
        sym, dl_s, base_s, ocls_s = (
            np.clip(np.asarray(symmetry, float)[mu], 1e-4, None),
            np.asarray(dl)[mu],
            base[mu],
            ocls[mu],
        )
        for r, sh in zip(
            rows,
            dist_shift(
                sym, dl_s, delays, base_s, rng, n_boot, words=("less polygonal", "more polygonal")
            ),
        ):
            r["symmetry"] = {
                k: v for k, v in sh.items() if k != "delay"
            }  # its own n (``symmetry_use``: fewer singles)
        out["baseline"]["median_symmetry"] = (
            float(np.median(sym[base_s])) if base_s.any() else float("nan")
        )
        out["kde_symmetry"] = kdes(sym, dl_s, delays, base_s)
        if symmetry_sectors:  # only the main order's sectors (another order's or an elongated sector's |s_k| means nothing)
            out["by_sector_symmetry"] = sector_shift(
                sym,
                dl_s,
                delays,
                base_s,
                ocls_s,
                classes,
                edges,
                rng,
                n_boot,
                words=("less polygonal", "more polygonal"),
                sector_classes=symmetry_sectors,
            )
    return out


def reembed(imgs: np.ndarray, rd: str, out: str, dim: int) -> tuple[np.ndarray, dict]:
    """The real-space embedding of the images the tree uses where they differ from step 6's (the refined finals,
    Fourier-resampled to the processing's binning and min-cut placed at export), made as step 6 makes it: the min-cut
    placement (``realspace.mincut_roll``; a no-op for the exported finals), clamped at 0, / max, the VLM's vision
    encoder (``reconstruct.VisionEncoder``) in step 6's precision where this GPU has it natively (else FP32); an empty
    image -> zeros (as step 6). Cached in <delay_tree>/emb_cache.npz by the image's hash and the
    precision. -> (embeddings (N, d), info)."""
    import hashlib

    from workbench.lib.realspace import mincut_roll

    x, _ = mincut_roll(np.asarray(imgs, np.float32), clamp=True)
    x = np.clip(x, 0, None)
    mx = x.reshape(len(x), -1).max(1)
    empty = mx <= 0
    x[~empty] /= mx[~empty, None, None]
    want = (
        json.load(open(f"{out}/recon_summary.json")).get("vision_prec")
        if os.path.exists(f"{out}/recon_summary.json")
        else None
    ) or "fp32"
    import torch

    if not torch.cuda.is_available():
        prec = "fp32"
    elif (
        want == "auto"
    ):  # step 6's rule (workbench.lib.gpu.resolve): BF16 only on native-BF16 GPUs, else FP32
        from workbench.lib.gpu import resolve

        prec = resolve("auto", "vision", 0)
    else:
        prec = want if want == "fp32" or torch.cuda.get_device_capability(0)[0] >= 8 else "fp32"
    hs = [hashlib.sha1(im.tobytes() + prec.encode()).hexdigest() for im in x]
    cf = os.path.join(rd, "emb_cache.npz")
    cache = dict(np.load(cf)) if os.path.exists(cf) else {}
    miss = [i for i, h in enumerate(hs) if h not in cache and not empty[i]]
    if miss:
        from workbench.steps.reconstruct import VisionEncoder

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        enc = VisionEncoder(
            dev, {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[prec]
        )
        for j in range(0, len(miss), 32):
            part = miss[j : j + 32]
            for i, e in zip(part, enc(x[part])):
                cache[hs[i]] = e.astype(np.float32)
    keep = {
        h: cache[h] for i, h in enumerate(hs) if not empty[i]
    }  # only the current images (the cache does not grow)
    if miss or len(keep) != len(cache):
        np.savez(cf + ".tmp.npz", **keep)
        os.replace(cf + ".tmp.npz", cf)
    cache = keep
    emb = np.stack([np.zeros(dim, np.float32) if empty[i] else cache[h] for i, h in enumerate(hs)])
    print(
        f"real-space embedding of {len(x)} images re-made ({len(miss)} encoded, {len(x) - len(miss) - int(empty.sum())} cached, "
        f"{int(empty.sum())} empty; {prec}, step 6: {want})",
        flush=True,
    )
    return emb, {
        "real": "step 6, re-made for the tree's images",
        "reembedded": int(len(x)),
        "encoded": len(miss),
        "precision": prec,
        "step6_precision": want,
    }


def sinkhorn(a_, b_, C, eps: float = 0.05, it: int = 2000, tau: float | None = None) -> np.ndarray:
    """Entropic optimal transport plan between masses a_ and b_ (each summing to 1) for the cost C; ``tau``: unbalanced
    (Chizat et al. 2018: the marginals held by a KL penalty of weight tau instead of exactly, so mass is not forced
    onto dissimilar nodes; what is not moved counts as appearing / vanishing). The cost is used as given: for the
    unbalanced plan a constant offset is not neutral (balanced: shifted to its minimum, the same plan)."""
    K = np.exp(-(C - C.min()) / eps) if tau is None else np.exp(-np.asarray(C, float) / eps)
    fi = 1.0 if tau is None else tau / (tau + eps)
    u, v = np.ones_like(a_), np.ones_like(b_)
    for _ in range(it):
        u = (a_ / np.maximum(K @ v, 1e-300)) ** fi
        v = (b_ / np.maximum(K.T @ u, 1e-300)) ** fi
    return u[:, None] * K * v[None, :]


def flows(
    classes: dict, cents: dict, delays, tau: float = 0.3, kinds=None, axes=None, orders=None
) -> tuple[list[dict], list[dict]]:
    """Between consecutive delays with nodes: the transport plan over the nodes of all classes (across the classes,
    so a round tree can branch into elongated ones, e.g. spheres stretched along the pump polarisation; masses = the
    nodes' shares of their delay's singles, cost = 1 - cosine of the centroids). Unbalanced (``sinkhorn`` with
    ``tau``): every shot is a different particle and the shares fluctuate, so mass is not forced onto dissimilar nodes;
    no transport between different orientation sectors (a particle keeps its in-plane angle; only round <-> elongated
    changes the class; and regular <-> stretched polygons of the same order, ``kinds``, ``orders``, and stretched polygons <-> elongated singles of
    overlapping axis ranges, ``axes``). Shares relative to the nodes' own masses (the rest: not matched). Per node its inflow (>= 5 %)
    and its parents (the previous nodes giving >= 20 % of its mass; the largest if none); per step the class shares of
    both delays, the class-to-class shares of each class's mass (``class_flow``) and the plan summed by class pair
    (``class_mass``: a Sankey diagram); the node-to-node links with plan mass >= 0.005. Every round node is checked against every node of the
    non-round classes at the previous and the next delay: "links" with the similarity and the transport share
    (from: the round node's mass coming from it; to: the round node's mass going to it), connected at >= 20 %.
    -> (steps, links)."""
    out, prev, pairs, links = [], None, [], []
    for d in delays:
        cur = [(cl, n_) for cl, x in classes.items() for n_ in x["nodes"] if n_["delay"] == d]
        if not cur:
            continue
        if prev:
            a_ = np.array([n_["n"] for _, n_ in prev], float)
            b_ = np.array([n_["n"] for _, n_ in cur], float)
            S = np.array(
                [
                    [float(cents[(c0, p_["id"])] @ cents[(c1, q_["id"])]) for c1, q_ in cur]
                    for c0, p_ in prev
                ]
            )
            kd, ax, od = kinds or {}, axes or {}, orders or {}

            def allowed(
                c0, c1
            ):  # a particle keeps its in-plane angle (so a stretched polygon may become elongated)
                if c0 == c1 or "round" in (c0, c1):
                    return True
                if {kd.get(c0), kd.get(c1)} == {
                    "regular",
                    "stretched",
                }:  # of the same order (no triangle -> square)
                    return od.get(c0) == od.get(c1)
                if {kd.get(c0), kd.get(c1)} == {"stretched", "elongated"} and c0 in ax and c1 in ax:
                    return (
                        ax[c0][0] < ax[c1][1] and ax[c1][0] < ax[c0][1]
                    )  # overlapping axis ranges
                return False

            ban = np.array([[not allowed(c0, c1) for c1, _ in cur] for c0, _ in prev])
            a_, b_ = a_ / a_.sum(), b_ / b_.sum()
            Pl = sinkhorn(a_, b_, np.where(ban, 50.0, 1 - S), tau=tau)
            Pl[ban] = 0.0
            pairs.append((prev, cur, Pl, S, a_, b_))
            share = np.minimum(
                Pl / b_[None, :], 1.0
            )  # the share of each current node's mass from each previous node
            sh_out = np.minimum(
                Pl / a_[:, None], 1.0
            )  # the share of each previous node's mass going to each current node
            cls_mass = collections.defaultdict(lambda: collections.defaultdict(float))
            for j, (c1, q_) in enumerate(cur):
                o = np.argsort(-share[:, j])
                q_["parents"] = [
                    {
                        "class": prev[i][0],
                        "id": prev[i][1]["id"],
                        "share": round(float(share[i, j]), 3),
                        "similarity": round(float(S[i, j]), 3),
                    }
                    for i in o
                    if share[i, j] >= 0.2 or (i == o[0] and share[i, j] > 0)
                ]
                for i, (c0, p_) in enumerate(prev):
                    cls_mass[c0][c1] += float(Pl[i, j])
                    if (
                        Pl[i, j] >= 0.005 or share[i, j] >= 0.2 or sh_out[i, j] >= 0.2
                    ):  # a small node's main links too
                        links.append(
                            {
                                "from": [c0, p_["id"]],
                                "to": [c1, q_["id"]],
                                "mass": round(float(Pl[i, j]), 4),
                                "share_in": round(float(share[i, j]), 3),
                                "share_out": round(float(sh_out[i, j]), 3),
                                "similarity": round(float(S[i, j]), 3),
                            }
                        )
            cf = {}
            for c1 in dict.fromkeys(
                c for c, _ in cur
            ):  # per current class: the shares of its mass from each class
                t = sum(
                    float(b_[j]) for j, (c, _) in enumerate(cur) if c == c1
                )  # the class's share at this delay
                cf[c1] = (
                    {
                        c0: round(min(cls_mass[c0][c1] / t, 1.0), 3)
                        for c0 in cls_mass
                        if cls_mass[c0][c1] > 0
                    }
                    if t
                    else {}
                )
            fs, ts = collections.defaultdict(float), collections.defaultdict(float)
            for i, (c0, _) in enumerate(prev):
                fs[c0] += float(a_[i])
            for j, (c1, _) in enumerate(cur):
                ts[c1] += float(b_[j])
            out.append(
                {
                    "from": dlabel(prev[0][1]["delay"]),
                    "to": dlabel(d),
                    "class_flow": cf,
                    "from_shares": {c: round(v, 4) for c, v in fs.items()},
                    "to_shares": {c: round(v, 4) for c, v in ts.items()},
                    "class_mass": {
                        c0: {c1: round(v, 4) for c1, v in row.items()}
                        for c0, row in cls_mass.items()
                    },
                }
            )
        prev = cur
    for (
        pv,
        cu,
        Pl,
        S,
        a_,
        b_,
    ) in pairs:  # the round nodes' links to the non-round nodes of the neighbouring delays
        sh_in = np.minimum(Pl / b_[None, :], 1.0)  # [i, j]: the share of cur j's mass from prev i
        sh_out = np.minimum(
            Pl / a_[:, None], 1.0
        )  # [i, j]: the share of prev i's mass going to cur j
        for j, (c1, q_) in enumerate(cu):
            if c1 == "round":
                q_.setdefault("links", []).extend(
                    {
                        "side": "previous",
                        "class": c0,
                        "id": p_["id"],
                        "delay": dlabel(p_["delay"]),
                        "similarity": round(float(S[i, j]), 3),
                        "share": round(float(sh_in[i, j]), 3),
                        "connected": bool(sh_in[i, j] >= 0.2),
                    }
                    for i, (c0, p_) in enumerate(pv)
                    if c0 != "round"
                )
        for i, (c0, p_) in enumerate(pv):
            if c0 == "round":
                p_.setdefault("links", []).extend(
                    {
                        "side": "next",
                        "class": c1,
                        "id": q_["id"],
                        "delay": dlabel(q_["delay"]),
                        "similarity": round(float(S[i, j]), 3),
                        "share": round(float(sh_out[i, j]), 3),
                        "connected": bool(sh_out[i, j] >= 0.2),
                    }
                    for j, (c1, q_) in enumerate(cu)
                    if c1 != "round"
                )
    return out, links


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from workbench.steps.grouping import features, fused_features

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main", help="the processing name: <data>/processing/<name>")
    ap.add_argument(
        "--labels",
        required=True,
        help="CSV (series, run, shot, label): the hits labelled Single are used",
    )
    ap.add_argument(
        "--finals", default=None, help="npz (keys, images) of the chosen final (refined) images"
    )
    ap.add_argument(
        "--aspect-cuts",
        default="auto",
        help="aspect cuts of the nodes above the round cut, e.g. '1.6, 2.4'; auto: the valleys of the density",
    )
    ap.add_argument(
        "--round-aspect",
        type=float,
        default=1.1,
        help="aspect below which a single counts as isotropic (the class key stays round; 1.1)",
    )
    ap.add_argument(
        "--sectors", default="auto", help="orientation sectors (1-6; auto: by the data volume)"
    )
    ap.add_argument("--max-sectors", type=int, default=3)
    ap.add_argument(
        "--polygon",
        default="auto",
        choices=["auto", "none", "3", "4"],
        help="the polygon orders: auto (3 and / or 4, from the data), none, 3 or 4",
    )
    ap.add_argument(
        "--min-cell",
        type=int,
        default=3,
        help="auto sectors: the median singles per (delay, sector) at least (3; long delays have few)",
    )
    ap.add_argument("--features", default="real", choices=["real", "pattern", "both"])
    ap.add_argument("--w2", type=float, default=0.25, help="pattern weight for --features both")
    ap.add_argument(
        "--pattern-prep",
        default="z",
        choices=["z", "l2z"],
        help="scaling of the pattern embedding (as step 7 and the recommendations)",
    )
    ap.add_argument(
        "--baseline",
        default="intact",
        choices=list(BASELINES),
        help="the population baseline: the intact singles (no pump), the delays <= 0 or both",
    )
    a = ap.parse_args()
    out = P.processing_dir(a.name)
    rd = os.path.join(out, "delay_tree")
    os.makedirs(rd, exist_ok=True)
    for f in os.listdir(
        rd
    ):  # the outputs of an earlier call (other classes / fluences) would be mixed in
        if f.startswith(("tree_", "delay_similarity_")):
            os.remove(os.path.join(rd, f))
    q = list(csv.DictReader(open(f"{out}/quality.csv")))
    keys = [(r["series"], r["run"], r["shot"]) for r in q]
    cond = P.run_conditions()
    ref_singles = {}  # the reference singles, a check of the classes only
    for r in P.reference_rows():
        if r["label"].startswith("Single"):
            ref_singles[(r["series"], r["run"], r["shot"])] = r["source"]
    ul = {
        (r["series"], r["run"], r["shot"]): str(r["label"]).strip().lower() in ("1", "single")
        for r in csv.DictReader(open(a.labels, encoding="utf-8-sig"))
    }
    sel = np.array([ul.get(k, False) for k in keys])
    if sel.sum() == 0:
        raise SystemExit(
            "no hits labelled single yet: label singles in the Hits tab (or add reference labels) first"
        )
    print(f"[progress] 0/1 singles: {sel.sum()} of {len(keys)} hits", flush=True)
    idx = np.where(sel)[0]
    V = np.load(f"{out}/view.npy", mmap_mode="r")
    resolution = None
    changed = set()  # the hits whose image here differs from step 6's (the refined finals)
    if a.finals and os.path.exists(
        a.finals
    ):  # the chosen final (refined) images replace the model outputs
        fz = np.load(a.finals)
        if len(fz["keys"]):
            V = np.array(V, np.float32)
            pos = {k: i for i, k in enumerate(keys)}
            for k, img in zip(fz["keys"], fz["images"]):
                kt = tuple(str(k).split("|"))
                if kt in pos:
                    V[pos[kt]] = img
                    changed.add(pos[kt])
            print(f"final (refined) images used for {len(fz['keys'])} hits", flush=True)
            if (
                "binning" in fz and "b0" in fz
            ):  # finals of other binnings (resampled to the b0 grid at export)
                b0, fb = int(fz["b0"]), [int(x) for x in fz["binning"]]
                # every image at the processing's binning, min-cut placed (the export); no band limiting
                # to the smallest binning among the finals any more: a final of a smaller binning (a smaller q range)
                # keeps its lower real-space resolution
                fb = [
                    bb
                    for k, bb in zip(fz["keys"], fb)
                    if tuple(str(k).split("|")) in pos and sel[pos[tuple(str(k).split("|"))]]
                ]
                resolution = {
                    "processing_binning": b0,
                    "finals_by_binning": dict(collections.Counter(map(str, fb))),
                }
    Xr = np.load(f"{out}/emb_realspace.npy")
    Xp = np.load(f"{out}/emb_pattern.npy") if a.features != "real" else None
    emb_info = {"real": "step 6 (the model outputs)"}
    ch = np.array(sorted(i for i in changed if sel[i]), int)
    sf = f"{out}/recon_summary.json"
    kind = json.load(open(sf)).get("realspace_embedding", "vlm") if os.path.exists(sf) else "vlm"
    if kind != "vlm":  # step 6 without the VLM: k2rNN's pattern embedding, not made from images
        emb_info = {"real": "step 6 (k2rNN's pattern embedding; no VLM)"}
        if len(ch):
            print(
                f"{len(ch)} refined finals keep step 6's embedding (no VLM to embed images)",
                flush=True,
            )
    elif a.features != "pattern" and len(ch):  # the real-space embedding of the tree's images
        Xr = np.array(Xr)
        Xr[ch], emb_info = reembed(V[ch], rd, out, Xr.shape[1])
        emb_info["why"] = "refined finals"
    desc = descriptors(V[idx])
    sym = symmetry(V[idx])  # the k-fold symmetry with the stretch removed
    result = {
        "processing": a.name,
        "singles": int(sel.sum()),
        "features": a.features,
        "w2": a.w2 if a.features == "both" else None,
        "pattern_prep": a.pattern_prep if a.features != "real" else None,
        "embeddings": emb_info,
        "window": int(V.shape[-1]),
        "fluences": {},
    }
    if resolution:
        result["resolution"] = resolution
    fls = sorted({cond[keys[i]][0] for i in idx})
    ref = np.array([i for i in range(len(idx)) if cond[keys[idx[i]]][0] == 0], int)  # no pump
    if len(ref) and any(f > 0 for f in fls):
        fls = [f for f in fls if f > 0]
    result["intact_only"] = fls == [
        0
    ]  # only intact singles labelled: one tree of one column (no pumped delays)
    # the sectors and the aspect cuts are common to all fluences (the same intact singles are in every fluence's
    # tree, and the trees compare): from every single once, the delay columns of all fluences
    use = [i for i in range(len(idx)) if cond[keys[idx[i]]][0] in fls or cond[keys[idx[i]]][0] == 0]
    col = np.array(
        [
            "intact"
            if cond[keys[idx[i]]][0] == 0
            else f"{cond[keys[idx[i]]][0]:g}|"
            + ("≤0" if cond[keys[idx[i]]][1] <= 0 else f"{cond[keys[idx[i]]][1]:g}")
            for i in use
        ]
    )
    sub = lambda ix: {k_: v_[ix] for k_, v_ in sym.items()}  # noqa: E731
    poly = polygon_order(
        sub(use), desc[use, 1], a.polygon, round_aspect=a.round_aspect
    )  # one polygon order for all fluences
    spec = {"elongated": a.sectors, "regular": a.sectors, "stretched": a.sectors}
    lab_all, oall = shape_classes(
        desc[use], sub(use), col, poly, a.round_aspect, spec, a.max_sectors, a.min_cell
    )
    cuts_all = aspect_cuts(desc[use, 1], a.round_aspect, a.aspect_cuts)
    fam_n = collections.Counter(
        oall["families"][c] for c in lab_all if oall["families"][c] != "isotropic"
    )
    major = (
        fam_n.most_common(1)[0][0] if fam_n else "isotropic"
    )  # the tiles of the major family only
    print(
        f"polygon orders: {poly.get('orders')} ({poly['how']}; tests {poly.get('tests')}); families {dict(fam_n)}, major {major}",
        flush=True,
    )
    if len(fls) > 1:
        print(
            f"all {len(fls)} fluences: sectors {oall['sectors_by_family']}, aspect cuts {cuts_all['cuts']}",
            flush=True,
        )
    it = np.array(
        [j for j in range(len(use)) if col[j] == "intact"], int
    )  # the intact singles' class descriptors
    if len(it):
        ui = np.asarray(use)[it]
        result["intact"] = intact_distributions(
            desc[ui], sub(ui), lab_all[it], poly, oall, cuts_all["cuts"], a.round_aspect
        )
        print(f"intact: {len(it)} singles, classes {result['intact']['counts']}", flush=True)
    for fn, fl in enumerate(fls, 1):
        fi = np.array([i for i in range(len(idx)) if cond[keys[idx[i]]][0] == fl])
        if fl > 0 and len(ref):
            fi = np.concatenate([ref, fi])
        delay_of = {
            i: (
                NOPUMP
                if cond[keys[idx[i]]][0] == 0
                else LE0
                if cond[keys[idx[i]]][1] <= 0
                else cond[keys[idx[i]]][1]
            )
            for i in fi
        }  # intact, delays <= 0 pooled, then the positive delays
        delays = sorted({delay_of[i] for i in fi})
        g = idx[fi]
        if a.features == "real":
            Z, nc = features(Xr[g], "l2z")
        elif a.features == "pattern":
            Z, nc = features(Xp[g], a.pattern_prep)
        else:
            Z, nc = fused_features(Xr[g], Xp[g], "l2z", a.pattern_prep, a.w2)
        Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-12)
        dl = np.array([delay_of[i] for i in fi])
        dsc = desc[fi]
        ocls, oinfo = shape_classes(
            dsc,
            sub(fi),
            dl,
            poly,
            a.round_aspect,
            oall["sectors_by_family"],
            a.max_sectors,
            a.min_cell,
        )
        oinfo["sectors_from"] = "all fluences" if a.sectors == "auto" else "given"
        sk = sub(fi)[f"s{poly['order']}"] if poly.get("order") else None
        chk = collections.Counter(
            (ref_singles[keys[i]], c)
            for i, c in zip(g, ocls, strict=True)
            if keys[i] in ref_singles
        )
        print(
            f"fluence {fl:g}: classes {oinfo}; reference singles by class (check only): {dict(sorted(chk.items()))}",
            flush=True,
        )
        mu = np.stack([Zn[dl == d].mean(0) for d in delays])
        mu /= np.linalg.norm(mu, axis=1, keepdims=True)
        S = mu @ mu.T
        gap = [
            np.mean(
                [
                    S[i, j]
                    for i in range(len(delays))
                    for j in range(len(delays))
                    if abs(i - j) == st
                ]
            )
            for st in range(1, len(delays))
        ]
        fres = {
            "delays": delays,
            "pca": nc,
            "delay_similarity": S.tolist(),
            "similarity_by_step": gap,
            "orientation": oinfo,
            "classes": {},
        }
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(S, cmap="viridis")
        ax.set_xticks(range(len(delays)), [dtext(d) for d in delays], fontsize=7, rotation=90)
        ax.set_yticks(range(len(delays)), [dtext(d) for d in delays], fontsize=7)
        ax.set_title(
            f"fluence {fl:g}: cosine of the delay means (singles, {a.features} embeddings)",
            fontsize=8,
        )
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(f"{rd}/delay_similarity_{fl:g}.png", dpi=110)
        plt.close(fig)
        cuts = {**cuts_all, "from": "all fluences"}
        edges_aspect = [a.round_aspect, *cuts["cuts"], np.inf]
        fres["aspect_bins"] = {**cuts, "names": bin_names(a.round_aspect, cuts["cuts"])}
        print(f"fluence {fl:g}: aspect bins {fres['aspect_bins']}", flush=True)
        bands, cents = [], {}
        kinds = oinfo["kinds"]
        for cl in oinfo["classes"]:
            ci = np.where(ocls == cl)[0]
            if len(ci) == 0:
                continue
            one = kinds[cl] in ("isotropic", "regular")  # one lane: no aspect bins
            kc = oinfo["orders"].get(cl)  # the class's own polygon order
            ex = (
                None
                if not kc
                else (
                    {
                        "symmetry": sub(fi)[f"s{kc}"],
                        **(
                            {"shape_angle": sub(fi)["rel3"]}
                            if kinds[cl] == "stretched"
                            else {"orientation": sub(fi)[f"psi{kc}"]}
                        ),
                    }
                )
            )
            nodes, cc = class_tree(
                Zn,
                ci,
                dl,
                delays,
                lambda j: keys[g[j]],
                dsc,
                ref_singles,
                a,
                None if one else edges_aspect,
                ex,
            )
            fres["classes"][cl] = {"n": int(len(ci)), "nodes": nodes}
            if poly.get("order"):  # the lanes' labels, the class's family
                fres["classes"][cl].update(
                    family=oinfo["families"][cl],
                    kind=kinds[cl],
                    about=oinfo["about"][cl],
                    order=kc,
                    lanes=[f"isotropic (< {a.round_aspect:g})"]
                    if kinds[cl] == "isotropic"
                    else [f"regular (< {a.round_aspect:g})"]
                    if one
                    else [f"aspect {x}" for x in fres["aspect_bins"]["names"]],
                )
            cents.update({(cl, i): c_ for i, c_ in cc.items()})
            bands.append((cl, len(ci), nodes, 1 if one else len(edges_aspect) - 1))
            print(f"fluence {fl:g} class {cl}: {len(ci)} singles, {len(nodes)} nodes", flush=True)
        fres["flows"], fres["links"] = flows(
            fres["classes"],
            cents,
            delays,
            kinds=kinds,
            axes=oinfo.get("axes"),
            orders=oinfo.get("orders"),
        )
        if poly.get("order"):
            fres["polygon"] = poly
            fres["major_family"] = major
            fres["tiles"] = (
                [c for c in fres["classes"] if oinfo["families"][c] == major]
                or [c for c in fres["classes"] if c != "round"]
                or ["round"]
            )  # no empty tree
        # merged figure (a row per aspect bin, the links across all classes): one band per class (round
        # first, then the orientation sectors), the delays shared
        H = sum(nb for *_, nb in bands) + 0.6 * len(bands)
        fig, ax = plt.subplots(figsize=(1.25 * len(delays) + 2.2, 1.25 * H + 1))
        ax.set_xlim(-1.9, len(delays) - 0.4)
        ax.set_ylim(-0.7, H)
        kidx = {tuple(k_): i for i, k_ in enumerate(keys)}
        top, pos = H, {}
        for cl, ncl, nodes, nb in bands:
            top -= 0.6
            pos.update(
                {(cl, n_["id"]): (delays.index(n_["delay"]), top - 0.5 - n_["bin"]) for n_ in nodes}
            )
            ax.axhline(top + 0.25, color="0.85", lw=0.8, zorder=0)
            ax.text(
                -1.85,
                top - nb / 2,
                f"{('isotropic' if cl == 'round' else cl).replace(' axis (', chr(10) + 'axis (')}\n{ncl} singles",
                fontsize=7,
                va="center",
            )
            for n_ in nodes:
                x0, y0 = pos[(cl, n_["id"])]
                img = np.asarray(V[kidx[tuple(n_["medoid"])]], np.float32)
                ax.imshow(
                    np.clip(img, 0, None),
                    cmap="gray",
                    extent=(x0 - 0.38, x0 + 0.38, y0 - 0.38, y0 + 0.38),
                    zorder=2,
                )
                ax.text(x0, y0 - 0.47, f"n{n_['n']}", ha="center", fontsize=5.5)
            if nb > 1:
                for b, nm in enumerate(fres["aspect_bins"]["names"]):
                    ax.text(
                        len(delays) - 0.45,
                        top - 0.5 - b,
                        nm,
                        fontsize=5.5,
                        va="center",
                        color="0.4",
                    )
            top -= nb
        for ln in fres["links"]:
            if ln["share_in"] >= 0.2 or ln["mass"] >= 0.05:  # 5 % (was 3 %)
                (x0, y0), (x1, y1) = pos[tuple(ln["from"])], pos[tuple(ln["to"])]
                t = np.linspace(0, 1, 30)
                ax.plot(
                    x0 + (x1 - x0) * t,
                    y0 + (y1 - y0) * (3 * t**2 - 2 * t**3),
                    "-",
                    color="C0",
                    alpha=0.4,
                    lw=0.5 + 40 * ln["mass"],
                    zorder=1,
                    solid_capstyle="butt",
                )
        ax.set_xticks(range(len(delays)), [dtext(d) for d in delays], fontsize=7)
        ax.set_yticks([])
        ax.set_title(
            f"fluence {fl:g}: delay tree of the singles by class and aspect bin (medoid images; curves = optimal "
            f"transport between consecutive delays, width ~ transported share; {a.features} embeddings)",
            fontsize=8,
        )
        fig.tight_layout()
        fig.savefig(f"{rd}/tree_{fl:g}.png", dpi=110)
        plt.close(fig)
        fres["population"] = population(
            dl,
            np.asarray(ocls),
            delays,
            a.baseline,
            list(oinfo["classes"]),
            aspect=dsc[:, 1],
            area=dsc[:, 0] * V.shape[-1] ** 2,
            symmetry=sk,
            symmetry_use=(dsc[:, 1] < a.round_aspect)
            if poly.get("order") and poly["order"] % 2 == 0
            else None,
            edges=(sec_edges(oinfo, major) if poly.get("order") else oinfo["edges"]),
            sector_classes=[c for c in oinfo["classes"] if oinfo["families"][c] == major]
            if poly.get("order")
            else None,
            symmetry_sectors=[
                c
                for c in oinfo["classes"]
                if oinfo["families"][c] == major
                and oinfo["orders"].get(c) == poly.get("order")
                and (poly["order"] % 2 or kinds[c] == "regular")
            ]
            if poly.get("order")
            else None,
        )
        print(
            f"fluence {fl:g}: aspect shift (KS D vs the baseline, noise): "
            + ", ".join(
                f"{r['delay']}: {r.get('ks', float('nan')):.2f} ({r.get('ks_noise95', float('nan')):.2f})"
                for r in fres["population"]["by_delay"]
            ),
            flush=True,
        )
        print(
            f"fluence {fl:g}: minimum changed share vs the baseline: "
            + ", ".join(
                f"{r['delay']}: {r['changed']:.2f} (noise {r['noise95']:.2f})"
                for r in fres["population"]["by_delay"]
            ),
            flush=True,
        )
        fres["delays"] = [dlabel(d) for d in delays]  # the intact and <= 0 columns labelled
        fres["intact_singles"] = int(np.sum(dl == NOPUMP))
        fres["le0_singles"] = int(np.sum(dl == LE0))
        hc = [
            cond.get(k) for k in keys
        ]  # all hits (labelled or not) per first column: are there singles to label?
        fres["hits_by_column"] = {
            "intact": sum(1 for c_ in hc if c_ and c_[0] == 0),
            "≤0": sum(1 for c_ in hc if c_ and c_[0] == fl and c_[1] <= 0),
        }
        fres["le0_delays"] = sorted(
            {float(c_[1]) for c_ in hc if c_ and c_[0] == fl and c_[1] <= 0}
        )  # in the run log
        for c in fres["classes"].values():
            for n_ in c["nodes"]:
                n_["delay"] = dlabel(n_["delay"])
        result["fluences"][f"{fl:g}"] = fres
        print(
            f"[progress] {fn}/{len(fls)} fluence {fl:g}: similarity of delay means by step 1, 2, 3, ...:",
            np.round(gap, 3),
            flush=True,
        )
    with open(f"{rd}/tree.json.tmp", "w") as fh:  # atomic (the GUI may read it meanwhile)
        json.dump(result, fh, default=float)
    os.replace(f"{rd}/tree.json.tmp", f"{rd}/tree.json")
    print(f"-> {rd}", flush=True)


if __name__ == "__main__":
    main()
