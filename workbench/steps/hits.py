"""Step 5: background templates and hits on the GPU for all runs.

Dark frames: shots whose photons above 0.5 photon (step 4) are below 1 % of the 90th percentile over all shots
(the runs without a run label); never used. Run labels (``--run-labels``): Dark runs are left out; White runs (X-rays,
no sample) are never in a window and never hits, and are reported against the nearest template.

Per run, the window is the run and its nearest runs in time; its background pool makes the run's template
(`workbench.lib.background_gpu.Window`: scale-weighted mean with Poisson single-value rejection, regularized with
``c0`` fixed or from the data). Hits are the run's shots outside its final pool: a hit taken for a background would
be subtracted from every shot of the run, a background taken for a hit costs little later.

``--method`` (`METHODS`):

- ``dq_structure`` (default): a strict pool. A shot joins it only if it passes four tests against the template:
  <D>q, the speckle correlation, the radial-profile bump (against a running baseline of the radial profile) and the
  angular streak. Pass 1 takes the cleanest shots of every window (seeds); the global thresholds are the lowest of
  their estimates (`seed_thresholds`), the structure thresholds over resamples of the windows (`window_thresholds`).
  Pass 2 grows each window until most of its seed passes, then builds the pool (`run_window`).
- ``dq_pool``: <D>q alone (version 1.0's rounds: the ``--start`` fraction with the fewest photons, then pool = the
  shots within the threshold, until stable), with the global threshold = the lowest of the left thresholds of all
  shots, of the pools and of the seeds (per window the cleanest candidates by photons and <D>q, `_seed`).
- ``dq_all``: <D>q alone with the left threshold of all shots: CDI Workbench 1.0.

A run without background candidates (fewer than ``--min-template`` in its largest window) takes the template of the
nearest White run, if any (`white_fallback`), else none (nothing subtracted); all its shots are hits. The patterns are
the cache's crop binned ``--binning`` x ``--binning`` (2 by default; the binning must be in the cache, step 3a); step 6
and the GUI use the same binning (stored in the outputs).

-> ``<data>/processing/<name>/``: ``templates.h5`` (per run the regularized template of the final pool in photons
per bin, NaN = masked; attrs: pool size and shots, c0, window runs, span, rounds, White-run fallback), ``shots.csv``
(per shot: dark, <D>q (column ``dq``), pool, hit, position in the run, the structure statistics, the run label, the
label as it counts for the steps' state: Non-hit, or Single / Multiple on a shot that was not a hit) and
``hits_summary.json``.

Usage::

    python -B -m workbench.steps.hits --name main [--method dq_structure] [--binning 2] [--run-labels FILE]
"""

import argparse
import collections
import csv
import functools
import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py  # noqa: E402
import numpy as np  # noqa: E402

from workbench.lib import paths as P  # noqa: E402
from workbench.lib.background_gpu import Window  # noqa: E402
from workbench.steps.cache_io import beam_in_bins, read_shots  # noqa: E402


def ring_map(
    centre: tuple[float, float], n: int = 512, width: int = 8, rmax: int = 256
) -> np.ndarray:
    """The q-rings of the template test: 8-bin rings around the beam centre (bin coordinates), -1 outside."""
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - centre[0], xx - centre[1])
    return np.where(r < rmax, (r // width).astype(int), -1)


def left_mode(v: np.ndarray, min_rel: float = 0.5, min_mass: float = 0.1) -> tuple[float, float]:
    """(mode, bandwidth) of the leftmost prominent mode of v: a Gaussian KDE whose bandwidth (Silverman) and
    grid (spacing h / 5) come from the lower half of the values, evaluated up to their 75th percentile; the leftmost
    local maximum with density >= ``min_rel`` x the highest there and >= ``min_mass`` of the values within one
    bandwidth (so no noise bump of the left tail is taken for the peak)."""
    v = np.sort(v[np.isfinite(v)])
    n = len(v)
    if n < 5:
        return float(np.median(v)), float(np.std(v) or 1.0)
    low = v[: max(5, n // 2)]
    sd = (
        min(np.std(low), (np.percentile(low, 75) - np.percentile(low, 25)) / 1.34)
        or np.std(low)
        or 1.0
    )
    h = 0.9 * sd * len(low) ** -0.2
    top = np.percentile(v, 75) + 3 * h
    g = np.arange(v[0] - 3 * h, top, h / 5)[:20000]
    vv = v[v <= top + 3 * h]
    dens = np.zeros_like(g)
    for c in np.array_split(vv, max(1, len(vv) // 2000)):
        dens += np.exp(-0.5 * ((g[:, None] - c[None]) / h) ** 2).sum(1)
    need = max(min_mass * n, 5)
    cand = [i for i in range(1, len(g) - 1) if dens[i] >= dens[i - 1] and dens[i] >= dens[i + 1]]
    cand = [
        i for i in cand if dens[i] >= min_rel * dens.max() and (np.abs(v - g[i]) <= h).sum() >= need
    ]
    return float(g[cand[0]] if cand else g[int(np.argmax(dens))]), float(h)


def left_threshold(x: np.ndarray, z: float = 3.09, log: bool = False) -> float:
    """One-sided threshold: hits only raise the statistic, so the left side of the background peak is clean;
    threshold = the leftmost prominent mode m + z x the RMS of the values below it (a left half-Gaussian; floor
    h / 2). ``log``: on log x (for <D>q). Simulations: right within ~0.2 sigma for >= 30 % background with >= 1000
    values; with ~100 values it scatters by about +-1 sigma, so it is estimated over many windows together."""
    v = np.log(x[np.isfinite(x) & (x > 0)]) if log else x[np.isfinite(x)]
    m, h = left_mode(v)
    below = v[v < m]
    sig = np.sqrt(np.mean((below - m) ** 2)) if len(below) >= 3 else h
    t = m + z * max(sig, h / 2)
    return float(np.exp(t)) if log else float(t)


def load_run(args):
    path, gain, binning = args
    try:
        img, mask, meta = read_shots(path, gain, binning)
        return meta, img.astype(np.float32), mask
    except Exception as e:  # noqa: BLE001  (a broken run is reported, the job continues)
        print(f"FAILED reading {path}: {e}", flush=True)
        return [], None, None


class Data:
    """All usable shots in memory, grouped by run in time order (``only``: load only these runs, "series:run"; the
    others stay in the time order but hold no shots). ``run_labels`` (`read_run_labels`): the shots of a Dark run are
    all dark; a White run's shots (``white``) are never loaded into a window (no hit, no template), whatever their
    photons; neither counts for the dark level."""

    def __init__(self, workers, binning, dark_threshold=None, only=None, run_labels=None):
        st = {
            (r["series"], r["run"], r["shot"]): float(r["total_intensity_ph_thr0p5"])
            for r in csv.DictReader(open(os.path.join(P.photon_dir(), "shots.csv")))
        }
        self.ph = st  # photons above 0.5 photon per shot (step 4)
        rl = run_labels or {}
        free = [v for k, v in st.items() if k[:2] not in rl] or list(st.values())
        p90 = np.percentile(free, 90)
        self.dark_threshold = float(0.01 * p90 if dark_threshold is None else dark_threshold)
        self.dark = {
            k
            for k, v in st.items()
            if rl.get(k[:2]) == "dark" or (k[:2] not in rl and v < self.dark_threshold)
        }
        self.white = collections.defaultdict(list)  # White runs: (series, run) -> their shots
        for k in st:
            if rl.get(k[:2]) == "white":
                self.white[k[:2]].append(k)
        t_first = collections.defaultdict(lambda: np.inf)
        for r in csv.DictReader(open(P.index_file())):
            k = (r["series"], r["run"])
            t_first[k] = min(t_first[k], float(r["key"].split("_")[0]))
        self.order = sorted({k[:2] for k in st}, key=lambda k: t_first[k])
        self.t_first = np.array([t_first[r] for r in self.order])
        gain = P.gain()
        load = [k for k in self.order if (only is None or f"{k[0]}:{k[1]}" in only) and k not in rl]
        paths = [(P.cache_file(s, r), gain, binning) for s, r in load]
        self.first = P.cache_file(*self.order[0])
        self.img, self.mask, self.keys, self.tot = {}, {}, {}, {}
        t0 = time.time()
        with Pool(workers) as p:
            for (s, r), (meta, img, mask) in zip(load, p.imap(load_run, paths, chunksize=4)):
                if img is None:
                    continue
                keys = [(m[0], str(m[1]), str(m[2])) for m in meta]
                use = [i for i, k in enumerate(keys) if k not in self.dark]
                self.keys[(s, r)] = [keys[i] for i in use]
                self.img[(s, r)], self.mask[(s, r)] = img[use], mask[use]
        n = sum(len(v) for v in self.keys.values())
        print(
            f"loaded {n} usable shots of {len(self.keys)} runs, {len(self.dark)} dark "
            f"({time.time() - t0:.0f} s)",
            flush=True,
        )

    def window_runs(self, p, size, max_span=np.inf):
        """The run and its nearest runs in time (by start time) until ``size`` usable shots; a run is only
        added while the window spans <= ``max_span`` minutes (the limit is never overshot). Returns (the runs'
        positions in time order, span in minutes, shots)."""
        n, used = 0, []
        lo = hi = self.t_first[p]
        for q in sorted(
            range(len(self.order)), key=lambda q: abs(self.t_first[q] - self.t_first[p])
        ):
            if n >= size:
                break
            r = self.order[q]
            if r not in self.keys or not self.keys[r]:
                continue
            if (max(hi, self.t_first[q]) - min(lo, self.t_first[q])) / 60 > max_span:
                continue
            lo, hi = min(lo, self.t_first[q]), max(hi, self.t_first[q])
            n += len(self.keys[r])
            used.append(q)
        span = (self.t_first[max(used)] - self.t_first[min(used)]) / 60 if used else 0.0
        return sorted(used), span, n

    def window(self, used):
        """The shots of runs ``used`` (positions, time order): images and masks (lists, one array per run: `Window`
        puts them together on the GPU), keys, the photons of every shot (over its valid bins; per run once)."""
        rs = [self.order[q] for q in used]
        for r in rs:
            if r not in self.tot:
                self.tot[r] = np.array(
                    [x[m].sum() for x, m in zip(self.img[r], self.mask[r], strict=True)]
                )
        return (
            [self.img[r] for r in rs if len(self.keys[r])],
            [self.mask[r] for r in rs if len(self.keys[r])],
            [k for r in rs for k in self.keys[r]],
            np.concatenate([self.tot[r] for r in rs]),
        )


class WindowCache:
    """The results of windows by their runs, shared by the GPU lanes: neighbouring runs often end in the same window
    (e.g. a stretch of mostly hits grows every window to the same runs), which is then computed once. A window asked
    for while another lane computes it waits for that result."""

    def __init__(self, size: int = 64):
        import threading

        self.d, self.size, self.lock = collections.OrderedDict(), size, threading.Lock()
        self.Event = threading.Event

    def get(self, key, fn):
        with self.lock:
            e = self.d.get(key)
            own = e is None
            if own:
                e = self.d[key] = {"ev": self.Event()}
            self.d.move_to_end(key)
            while len(self.d) > self.size:
                self.d.popitem(last=False)
        if own:
            try:
                e["res"] = fn()
            except BaseException as x:
                e["err"] = x
                raise
            finally:
                e["ev"].set()
        e["ev"].wait()
        if "err" in e:
            raise e["err"]
        return e["res"]


def combined_threshold(all_d: np.ndarray, pool_d: np.ndarray, a) -> float:
    """The one-sided threshold on <D>q: of all shots (``dq_all``, version 1.0: right when backgrounds are the
    majority) or the lower of it and the background pools' (``dq_pool``, ``dq_structure``: hits only raise <D>q, so
    the lower one belongs to the background mode)."""
    th = {}
    if a.threshold_from in ("all", "auto") and len(all_d) >= 3:
        th["all"] = left_threshold(all_d, a.z, log=True)
    if a.threshold_from in ("pool", "auto") and len(pool_d) >= 3:
        th["pool"] = left_threshold(pool_d, a.z, log=True)
    return float(min(th.values())) if th else float("inf")


def read_run_labels(path: str | None) -> dict:
    """``{(series, run): "white" | "dark"}`` from a run-label CSV (series, run, label: White / Dark, as the run viewer
    writes it); other labels are ignored."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            t = str(r.get("label", "")).strip().lower()
            if t.startswith(("white", "dark")):
                out[(r["series"].strip(), str(int(float(r["run"]))))] = (
                    "white" if t.startswith("white") else "dark"
                )
    return out


def read_step5_labels(path: str | None) -> dict:
    """``{(series, run, shot): +1 hit (Single / Multiple / Non-single, or 1 / 0) or -1 background (Non-hit, or
    Background of older files, or -1)}`` from a label CSV (series, run, shot, label; the GUI writes `labels_step5.csv`);
    other labels are ignored."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        t = str(r.get("label", "")).strip().lower()
        hit = t.startswith(("single", "multiple", "non-single")) or t in ("1", "0")
        bg = t.startswith(("non-hit", "nonhit", "background")) or t == "-1"
        v = -1 if bg else 1 if hit else 0
        if v:
            out[(r["series"], str(r["run"]), str(r["shot"]))] = v
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    """Ranks from 0, ties averaged (independent of the order of the values)."""
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - cnt + (cnt - 1) / 2)[inv]


def rank_clean(cand: np.ndarray, *vals: np.ndarray) -> np.ndarray:
    """Rank sum of the candidates over the statistics (low = clean; NaN ranks last); inf for the others. Ties are
    broken by the last statistic (the photons in every call), so the ranking does not depend on the shot order."""
    keep = [np.where(cand & np.isfinite(v), v, np.inf) for v in vals]
    tot = sum(_rank(v) for v in keep) + _rank(keep[-1]) / (len(cand) + 1)
    return np.where(cand, tot, np.inf)


def _rounds_v10(w, pool, cand, forced_bg, n_min, theta, a, tot):
    """Version 1.0: the pool = the candidates with <D>q <= ``theta`` (pass 2) or, in pass 1, <= the one-sided
    threshold of all <D>q of the window; at least the ``n_min`` lowest; until the pool is stable."""
    d, rounds = None, 0
    for rounds in range(1, 6):
        if pool.sum() < n_min:
            pool = _least(forced_bg, cand, np.where(cand, d if rounds > 1 else tot, np.inf), n_min)
        t, d, c0 = w.stats(pool)
        th = theta if theta is not None else left_threshold(d[np.isfinite(d)], a.z, log=True)
        new = (cand & np.isfinite(d) & (d <= th)) | forced_bg
        jac = (new & pool).sum() / max((new | pool).sum(), 1)
        pool = new
        if jac >= 0.98:
            break
    if pool.sum() < n_min:
        pool = _least(forced_bg, cand, np.where(cand, d, np.inf), n_min)
    return pool, rounds


def _least(forced_bg, cand, score, n):
    """The labelled backgrounds and the ``n`` candidates with the lowest ``score``."""
    out = forced_bg.copy()
    out[np.argsort(np.where(np.isfinite(score), score, np.inf), kind="stable")[:n]] = True
    return out & (cand | forced_bg)


# The pool tests: <D>q against the template (`background_gpu.dq_batch`), speckle correlation (fine fringes and
# speckles, `background_gpu.speckle_corr`), radial-profile bump (rings and fringes of the first or higher orders,
# `background_gpu.profile_bump`) and angular streak statistic (streaks and narrow lobes, `background_gpu.angular_streak`).
# All against the template, so a feature common to the backgrounds (a static streak or ring arc) is in it and passes.
STATS = ("d", "c", "z", "s")
STAT_NAMES = {
    "d": "<D>q",
    "c": "speckle correlation",
    "z": "profile bump",
    "s": "angular streak",
}


def _stats(w, pool, struct, rows=None, corr_max_d=None):
    """Template, c0 and the statistics ``{d, c, z, s}`` of every shot (or of ``rows``) against it (leave-one-out for
    the pool); ``corr_max_d``: the structure statistics only of the shots with <D>q at most this (`_filled`)."""
    t, d, c0 = w.stats(pool, corr=struct, rows=rows, corr_max_d=corr_max_d)
    nan = np.full(len(d), np.nan)
    return t, c0, {"d": d, "c": w.corr if struct else nan, "z": w.bump if struct else nan,
                   "s": w.streak if struct else nan}  # fmt: skip


def _filled(w, v):
    """``v`` with the structure statistics that `_stats` skipped (``corr_max_d``), against the same templates."""
    w.fill_corr()
    return {**v, "c": w.corr, "z": w.bump, "s": w.streak}


def _passes(v, th, names=STATS):
    """Shots within every threshold of ``names`` (``th``: name -> threshold; a NaN structure statistic passes, NaN
    <D>q fails)."""
    ok = np.ones(len(v[names[0]]), bool)
    for n in names:
        if n == "d":
            ok &= np.isfinite(v["d"]) & (v["d"] <= th["d"])
        else:
            ok &= ~(np.isfinite(v[n]) & (v[n] > th[n]))
    return ok


def _seed(w, cand, tot, k, struct=True):
    """The ``k`` cleanest candidates: from the fewest photons, re-selected by the rank sum of the statistics (``struct``
    False: <D>q only) and the photons against the seed's own (leave-one-out) template until stable (the size fixed: no
    drift). Backgrounds have the fewest photons and no structure; returns (seed, statistics)."""
    none = np.zeros_like(cand)
    sp = _least(none, cand, np.where(cand, tot, np.inf), k)
    # the seed returned is the last selection, with the statistics that made it: every value is a clean shot against
    # a template of other clean shots (the previous round's; a shot new in the seed was not in it, as a leave-one-out
    # one). Most seeds still change after 4 rounds (equally clean sets alternate), so the thresholds do not hang on
    # one seed: `window_thresholds` resamples the windows.
    for _ in range(4):
        _, _, v = _stats(w, sp, struct)
        new = _least(none, cand, rank_clean(cand, *(v.values() if struct else [v["d"]]), tot), k)
        if (new == sp).all():
            break
        sp = new
    return sp, v


def run_window(data, p, a, ring, geo, glob=None, device="cuda", labels=None, cache=None):
    """Template and statistics of the window of run ``p`` (``geo``: the 1-bin radius and direction maps).

    Background candidates: the shots not labelled as hits and, with ``--max-bg-photons``, with at most that many
    photons; shots labelled background are always in the pool. With fewer than ``--min-template`` candidates in the
    largest window the run has no template of its own (`white_fallback`) and every shot is a hit.

    Pass 1 (``glob`` None): the pool of version 1.0 (one-sided threshold of all <D>q of the window), then, with
    ``--method dq_structure``, the seed (`_seed`: the ``--seed`` cleanest candidates against their own template) and one seed
    per statistic (`STATS`), ranked by the other statistics and the photons so that its own statistic stays unbiased;
    each one's template gives the leave-one-out values from which the global thresholds come (`main`).

    Pass 2 (``glob`` = the global thresholds): with ``dq_structure`` a strict pool. The window grows (doubling)
    until most of its seed passes every threshold (else the run is flagged ``seed_clean`` False); from them,
    the pool = the candidates within every threshold, the template rebuilt until the pool is stable (at least the
    ``--seed`` cleanest). A hit taken for background distorts every subtracted pattern of the run, a background taken
    for a hit costs little, so a shot fails the pool on any test, and every shot outside the pool is a hit (`main`).
    With ``dq_pool`` / ``dq_all``: version 1.0's rounds with ``theta``. The window grows (``--step``, ``--max-span``) until its
    pool has ``--min-pool`` shots. A window is computed from its runs only (`_eval_window`), so ``cache``
    (`WindowCache`) gives the result of a window already computed for another run."""
    labels = labels or {}
    cache = cache or WindowCache()
    size = a.step
    n_all = sum(len(v) for v in data.keys.values())
    struct = a.structure == "on"
    while True:
        used, span, n = data.window_runs(p, size, a.max_span)
        can_grow = n >= size and n < n_all  # the span limit (or the data) stops the growth
        args = (data, used, a, ring, geo, glob, device, labels)
        ev = cache.get((tuple(used), False), functools.partial(_eval_window, *args, force=False))
        if ev["kind"] == "few" and can_grow:
            size += a.step
            continue
        if ev["kind"] == "unclean":
            if can_grow:
                size *= 2  # too few backgrounds here: a larger window (doubled: few, large steps)
                continue
            ev = cache.get((tuple(used), True), functools.partial(_eval_window, *args, force=True))
        if ev["kind"] == "few" or ev["pool"].sum() >= a.min_pool or not can_grow:
            break
        size = size * 2 if (struct and glob is not None) else size + a.step  # version 1.0: +step
    return dict(ev, span=span, runs=[data.order[q] for q in used], n=n,
                no_template=ev["kind"] == "few")  # fmt: skip


def _eval_window(data, used, a, ring, geo, glob, device, labels, force):
    """The pool, template and statistics of the window of runs ``used`` (`run_window`). ``kind``: "few" (fewer than
    ``--min-template`` candidates: no template), "unclean" (pass 2, structure on: most of the seed fails a threshold;
    not computed further unless ``force``) or "ok"."""
    struct = a.structure == "on"
    wi, wm, wk, tot = data.window(used)
    lab = np.array([labels.get(k, 0) for k in wk])
    cand = lab != 1
    if a.max_bg_photons:
        ph = np.array([data.ph.get(k, np.inf) for k in wk])
        cand &= (ph <= a.max_bg_photons) | (lab == -1)
    forced_bg = lab == -1
    if cand.sum() < a.min_template:
        nan = np.full(len(wk), np.nan)
        shape = wi[0].shape[1:] if wi else next(iter(data.img.values())).shape[1:]
        return dict(kind="few", t=np.zeros(shape, np.float32), v={n: nan for n in STATS},
                    pool=np.zeros(len(wk), bool), keys=wk, rounds=0, c0=float("nan"), seed=None,
                    seed_clean=None)  # fmt: skip
    n_min = min(20, int(cand.sum()))
    k_seed = min(a.seed, int(cand.sum()))
    w = Window(wi, wm, ring, device=device, c0=a.c0 if a.c0 == "data" else float(a.c0),
               rbin=geo[0] if struct else None, abin=geo[1] if struct else None)  # fmt: skip
    del wi, wm
    pool = forced_bg | (cand & (tot <= np.percentile(tot[cand], 100 * a.start)))
    seed, seed_clean = None, None
    if glob is None or not struct:
        pool, rounds = _rounds_v10(
            w, pool, cand, forced_bg, n_min, None if glob is None else glob["d"], a, tot
        )
        if glob is None and struct:
            sp0, sv = _seed(w, cand, tot, k_seed)
            seed = {"all": np.stack([sv[m][sp0] for m in STATS], 1)}  # the seed (all statistics)
            for n in STATS:
                sp = _least(np.zeros_like(cand), cand,
                            rank_clean(cand, *(sv[m] for m in STATS if m != n), tot), k_seed)  # fmt: skip
                vals = _stats(w, sp, True, rows=sp)[2]  # the seed's own values only
                seed[n] = np.stack([vals[m][sp] for m in STATS], 1)  # (k, 4): every statistic
        elif (
            glob is None and a.threshold_from == "auto"
        ):  # dq_pool: a <D>q seed (fewest photons, lowest <D>q)
            sp0, sv = _seed(w, cand, tot, k_seed, struct=False)
            seed = {"d": sv["d"][sp0][:, None]}
        # the version-1.0 pool (its <D>q only: no structure statistics here)
        t, c0, v = _stats(w, pool, False)
    else:
        sp, sv = _seed(w, cand, tot, k_seed)
        clean = sp & _passes(sv, glob)
        seed_clean = bool(
            2 * clean.sum() >= k_seed
        )  # most of the seed passes: the window has backgrounds
        if not seed_clean and not force:
            return dict(kind="unclean", keys=wk, seed_clean=False)
        pool = (clean if clean.any() else sp) | forced_bg
        rounds, last = 0, None
        # the structure statistics only of the shots within the <D>q threshold (the others fail anyway); the rest are
        # filled in where they count (the ranking below, the final statistics): the same values, less work
        for rounds in range(1, 9):  # noqa: B007  (the count is kept)
            t, c0, v = _stats(w, pool, True, corr_max_d=glob["d"])
            last = pool
            new = (cand & _passes(v, glob)) | forced_bg
            if (new & cand).sum() < k_seed:
                v = _filled(w, v)
                new = _least(forced_bg, cand, rank_clean(cand, *v.values(), tot), k_seed)
            jac = (new & pool).sum() / max((new | pool).sum(), 1)
            pool = new
            if jac >= 0.98:
                break
        if not (
            pool == last
        ).all():  # the statistics of the final pool (unchanged: already computed)
            t, c0, v = _stats(w, pool, True, corr_max_d=glob["d"])
        v = _filled(w, v)  # every shot's statistics (shots.csv)
    return dict(kind="ok", t=t.cpu().numpy(), v=v, pool=pool, keys=wk, rounds=rounds, c0=c0, seed=seed,
                seed_clean=seed_clean)  # fmt: skip


def add_plan(prev, s4, data, max_span):
    """--add: (runs to compute, runs to load, new or changed runs). New or changed = step 4 has them with another stamp
    (or not before); then the earlier runs whose window held one of them or a removed run, or that lie within the
    window span of a new one (their window may take it now); loaded: every run within the span of those."""
    pin = prev.get("inputs") or {
        k: "" for k in prev["runs"]
    }  # an older result: the runs with a template, no stamps
    changed = {k for k, v in s4.items() if pin.get(k) != v}
    removed = set(pin) - set(s4)
    t = {f"{s}:{r}": tf for (s, r), tf in zip(data.order, data.t_first)}
    span = 60 * max_span  # the start times in s, the span in min
    near = lambda k, ks: any(abs(t.get(k, np.inf) - t.get(c, np.inf)) <= span for c in ks)  # noqa: E731
    cand = {
        k
        for k, m in prev["runs"].items()
        if k in s4
        and k not in changed
        and (set(json.loads(m["window_runs"])) & (changed | removed) or near(k, changed))
    }
    comp = changed | cand
    load = {k for k in s4 if near(k, comp)}
    return comp, load, changed, removed


METHODS = {  # --method: (structure tests, where the <D>q threshold comes from)
    "dq_structure": ("on", "auto"),
    "dq_pool": ("off", "auto"),
    "dq_all": ("off", "all"),
}

LOG_SCALE = {
    "d": True,
    "c": False,
    "z": False,
    "s": True,
}  # <D>q and the streak (right-skewed): log x. The bump (a significance against a running baseline): linear x; on log
# x its left threshold inflated where most shots were hits (a test set of gold spheres: 16.8, with weak sphere rings
# in the pool; linear x: 5.6)


def stable_left_threshold(v: np.ndarray, z: float, log: bool, n_boot: int = 40) -> float:
    """The median of the left thresholds (`left_threshold`) of ``n_boot`` resamples of ``v`` (fixed seeds: the same
    result every call). Where the cleanest shots are not mostly backgrounds, their values have no clear background mode
    and the mode finder jumps between neighbouring modes of a broad distribution; the median over resamples does not.
    Fewer than 30 values: `left_threshold` itself."""
    v = v[np.isfinite(v)]
    if len(v) < 30:
        return left_threshold(v, z, log=log) if len(v) >= 3 else float("inf")
    return float(
        np.median(
            [
                left_threshold(np.random.default_rng(i).choice(v, len(v)), z, log=log)
                for i in range(n_boot)
            ]
        )
    )


def seed_thresholds(
    seeds: dict, allv: np.ndarray, a, d_threshold=None, resampled=True
) -> tuple[dict, dict]:
    """The global pool thresholds from the seeds of pass 1 (``seeds``: name -> (shots, 4), every statistic of the seed
    of that statistic; "all": of the seed ranked by all four).

    Every threshold is the lowest of its estimates: where most shots are hits, a seed holds hits too and an estimate can
    slide from the background mode towards the hits (it then only rises); a lower one errs to the safe side (a cleaner
    pool, more hits). <D>q: the left threshold (`left_threshold`) of all shots (version 1.0; every
    method) and the stable left thresholds (`stable_left_threshold`) of the <D>q seed and of the seed (``pool`` or
    ``auto``). A structure statistic: the stable left thresholds of its own seed and of the seed, over their shots
    within that <D>q threshold (one way: <D>q is not re-estimated, nothing ratchets). ``d_threshold``: the <D>q
    threshold given (not estimated); ``resampled`` False: `left_threshold` itself instead of `stable_left_threshold`
    (`window_thresholds` resamples the windows instead). Returns (thresholds, the estimates and the values behind
    them)."""
    fin = lambda v: v[np.isfinite(v)]  # noqa: E731
    one = stable_left_threshold if resampled else (lambda v, z, log: left_threshold(v, z, log=log))
    est, used = {}, {}
    if d_threshold is not None:
        est["given"] = float(d_threshold)
    if d_threshold is None and a.threshold_from in ("all", "auto") and len(allv) >= 3:
        est["all shots"] = left_threshold(allv, a.z, log=True)
    for name, key in (("<D>q seed", "d"), ("seed", "all")):
        v = fin(seeds[key][:, 0]) if key in seeds else np.zeros(0)
        if d_threshold is None and a.threshold_from in ("pool", "auto") and len(v) >= 3:
            est[name] = stable_left_threshold(v, a.z, log=True)
            used.setdefault("d", v)
    th = {"d": float(min(est.values())) if est else float("inf")}
    used["d_estimates"] = est
    used.setdefault("d", np.zeros(0))
    for i, n in enumerate(STATS[1:], 1):
        e = {}
        for name, key in ((f"{n} seed", n), ("seed", "all")):
            if key not in seeds:
                continue
            x = seeds[key]
            x = x[np.isfinite(x[:, 0]) & np.isfinite(x[:, i])]
            w = x[x[:, 0] <= th["d"]]
            if len(w) < 30:  # too few within the <D>q threshold: all its values
                w = x
            v = w[:, i]
            if len(v) >= 3:
                e[name] = one(v, a.z, log=LOG_SCALE[n])
                used.setdefault(n, v)
        th[n] = float(min(e.values())) if e else float("inf")
        used[n + "_estimates"] = e
        used.setdefault(n, np.zeros(0))
    return th, used


# structure thresholds: this percentile of their estimates over this many resamples of the distinct windows; with
# fewer distinct windows than MIN_DISTINCT_WINDOWS (most shots hits: every window grows to the whole series) the
# estimate from all windows at once
WINDOW_RESAMPLES, WINDOW_QUANTILE, MIN_DISTINCT_WINDOWS = 200, 25, 50


def window_thresholds(per_window: list, allv: np.ndarray, a) -> tuple[dict, dict]:
    """The global pool thresholds from the seeds of every window (``per_window``: (the window's runs, its seed dict as
    `seed_thresholds` takes them concatenated) per run). <D>q as `seed_thresholds` from all windows (stable: it moved by
    less than 6 % when a tenth of the windows was left out). A structure threshold: the `WINDOW_QUANTILE` percentile of
    its `seed_thresholds` value over `WINDOW_RESAMPLES` resamples (with replacement, a fixed seed) of the distinct
    windows (runs that share a window give it once). From all windows at once these thresholds moved by up to 43 %
    when a tenth of the windows was left out (the mode finder switching between neighbouring modes), the angular streak
    towards the loose side, so that a weak hit at the edge depended on luck; over resamples they move by up to about
    20 % and stay on the safe side (a lower percentile: a cleaner pool, more hits; the 10th was less stable for the
    speckle correlation, the median for the streak). With fewer than `MIN_DISTINCT_WINDOWS` distinct windows the
    resamples are not independent and the all-window estimates are kept."""
    names = (*STATS, "all")
    cat = lambda ws: {n: np.concatenate([w[n] for w in ws] or [np.zeros((0, 4))]) for n in names}  # noqa: E731
    th, used = seed_thresholds(cat([w for _, w in per_window]), allv, a)
    distinct = list({k: w for k, w in per_window}.values())
    used["distinct_windows"] = len(distinct)
    if len(distinct) < MIN_DISTINCT_WINDOWS:
        return th, used
    rng = np.random.default_rng(0)
    draws = collections.defaultdict(list)
    for _ in range(WINDOW_RESAMPLES):
        pick = [distinct[i] for i in rng.integers(0, len(distinct), len(distinct))]
        t, _ = seed_thresholds(cat(pick), allv, a, d_threshold=th["d"], resampled=False)
        for n in STATS[1:]:
            draws[n].append(t[n])
    for n in STATS[1:]:
        v = np.array(draws[n])
        v = v[np.isfinite(v)]
        if len(v):
            q = float(np.percentile(v, WINDOW_QUANTILE))
            used[n + "_estimates"] = {**used[n + "_estimates"], "all windows": th[n],
                                      f"window resamples p{WINDOW_QUANTILE}": q}  # fmt: skip
            th[n] = q
    return th, used


def white_fallback(data, a, ring, res) -> dict:
    """Runs without a template (no background candidates, `run_window`) take the template of the White run nearest in
    time: the template of all its shots (as a pool), so step 6 subtracts the beamline background measured without a
    sample (a White run holds no scattering from the sample delivery: the run's background is underestimated, never
    overestimated). Every shot of such a run stays a hit. ``res``: the pass-2 results (changed in place: ``t``,
    ``white_fallback``, ``white_keys``). Returns {run: White run} ("series:run")."""
    need = [p for p, r in res.items() if r["no_template"]]
    if not need or not data.white:
        return {}
    import torch

    made, dev = {}, "cuda:0" if torch.cuda.is_available() else "cpu"
    for run in sorted(data.white):
        try:
            img, mask, meta = read_shots(P.cache_file(*run), P.gain(), a.binning)
        except Exception as e:  # noqa: BLE001  (a broken White run is skipped, the result kept)
            print(
                f"White run {run[0]}:{run[1]} not read ({e}): not used as a fallback template",
                flush=True,
            )
            continue
        keys = [(m[0], str(m[1]), str(m[2])) for m in meta]
        use = [
            i for i, k in enumerate(keys) if data.ph.get(k, 0.0) > 0
        ]  # no dark level: Whites are weak
        if len(use) < a.min_template:
            continue
        w = Window(img[use].astype(np.float32), mask[use], ring, device=dev,
                   c0=a.c0 if a.c0 == "data" else float(a.c0))  # fmt: skip
        t = w.stats(np.ones(len(use), bool), loo=False)[
            0
        ]  # the template only (no leave-one-out ones)
        made[run] = (t.cpu().numpy(), [keys[i] for i in use])
        del w
    if not made:
        return {}
    tw = {run: data.t_first[data.order.index(run)] for run in made}
    out = {}
    for p in need:
        run = min(tw, key=lambda q: abs(tw[q] - data.t_first[p]))
        res[p]["t"], res[p]["white_keys"] = made[run]
        res[p]["white_fallback"] = f"{run[0]}:{run[1]}"
        out[f"{data.order[p][0]}:{data.order[p][1]}"] = res[p]["white_fallback"]
    print(
        f"White-run fallback: {len(out)} runs without background candidates take a White run's template",
        flush=True,
    )
    return out


def white_report(data, templates: str, a, ring, geo, glob) -> tuple[list, dict]:
    """White background runs (no sample): every shot against the template of the nearest run in time with one (as it
    is), for the record: <D>q and, with ``dq_structure``, the structure statistics; the share of the shots within
    every pool threshold. Returns (rows: series, run, shot, dq, speckle, bump, streak; per run a summary)."""
    import torch

    rows, rep = [], {}
    if not data.white:
        return rows, rep
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    with h5py.File(templates, "r") as tf:
        have = {
            q: data.t_first[q]
            for q, k in enumerate(data.order)
            if f"{k[0]}_{int(k[1]):05d}" in tf
            and not tf[f"{k[0]}_{int(k[1]):05d}"].attrs.get("no_template", False)
        }
        for run in sorted(data.white):
            tw = data.t_first[data.order.index(run)]
            near = min(have, key=lambda q: abs(have[q] - tw)) if have else None
            try:
                img, mask, meta = read_shots(P.cache_file(*run), P.gain(), a.binning)
            except Exception as e:  # noqa: BLE001  (a broken White run is left out of the report)
                print(
                    f"White run {run[0]}:{run[1]} not read ({e}): left out of the report",
                    flush=True,
                )
                continue
            keys = [(m[0], str(m[1]), str(m[2])) for m in meta]
            nan = np.full(len(keys), np.nan)
            v = {n: nan for n in STATS}
            if near is not None and len(keys):
                nk = data.order[near]
                t = tf[f"{nk[0]}_{int(nk[1]):05d}"][()]
                struct = a.structure == "on"
                w = Window(img.astype(np.float32), mask, ring, device=dev, c0=10.0,
                           rbin=geo[0] if struct else None, abin=geo[1] if struct else None)  # fmt: skip
                v = {"d": w.against(t, corr=struct)}
                v.update(
                    {"c": w.corr, "z": w.bump, "s": w.streak}
                    if struct
                    else {n: nan for n in STATS[1:]}
                )
            for j, k in enumerate(keys):
                rows.append([*k, *(f"{v[n][j]:.5g}" for n in STATS)])
            th = {n: glob[n] if glob.get(n) is not None else np.inf for n in STATS}
            rep[f"{run[0]}:{run[1]}"] = {
                "shots": len(keys),
                "photons_median": float(np.median([data.ph.get(k, np.nan) for k in keys]))
                if keys
                else None,
                "nearest_template": None
                if near is None
                else f"{data.order[near][0]}:{data.order[near][1]}",
                "minutes_to_it": None if near is None else float(abs(have[near] - tw) / 60),
                "dq_median": float(np.nanmedian(v["d"])) if len(keys) else None,
                "within_pool_thresholds": float(np.mean(_passes(v, th))) if len(keys) else None,
            }
            print(f"White run {run[0]}:{run[1]}: {rep[f'{run[0]}:{run[1]}']}", flush=True)
    return rows, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c0", default="data", help="'data' (1 / beta^2 per window) or a number")
    ap.add_argument("--z", type=float, default=3.09)
    ap.add_argument(
        "--start",
        type=float,
        default=0.25,
        help="starting pool: this fraction of the background candidates with the fewest photons",
    )
    ap.add_argument(
        "--method",
        choices=list(METHODS),
        default="dq_structure",
        help="dq_structure: <D>q + the structure tests (speckle correlation, radial-profile bump, angular streak), "
        "a strict background pool at any hit rate; dq_pool: <D>q only, threshold from the cleanest shots (never "
        "looser than dq_all), about as fast as dq_all; dq_all: <D>q only, one threshold from all shots (the "
        "method of CDI Workbench 1.0; fails where most shots are hits)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=10,
        help="the cleanest shots of a window from which the structure thresholds come and the pool starts",
    )
    ap.add_argument(
        "--max-bg-photons",
        type=float,
        default=0.0,
        help="only shots with at most this many photons (step 4) can be background (0: no limit)",
    )
    ap.add_argument(
        "--min-template",
        type=int,
        default=5,
        help="fewer background candidates than this in the largest window: the nearest White run's template "
        "(none without White runs: nothing subtracted); every shot a hit",
    )
    ap.add_argument(
        "--labels",
        default="",
        help="label CSV (series, run, shot, label): Single / Multiple shots are always hits, Non-hit "
        "shots always in the background pool",
    )
    ap.add_argument(
        "--run-labels",
        default="",
        help="run-label CSV (series, run, label): White background runs (no sample) are never hits and never in a "
        "template (their fit to the nearest template is reported); Dark runs (no X-rays) are left out entirely",
    )
    ap.add_argument("--step", type=int, default=100)
    ap.add_argument("--min-pool", type=int, default=40)
    ap.add_argument("--max-span", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only this many runs, evenly spread (a test)",
    )
    ap.add_argument(
        "--binning",
        type=int,
        default=2,
        help="the cache binning of the patterns (in the cache, step 3a)",
    )
    ap.add_argument("--name", default="main", help="the processing name: <data>/processing/<name>")
    ap.add_argument(
        "--add",
        action="store_true",
        help="only the runs new or changed in step 4 and the runs whose "
        "windows they touch; the global threshold and the dark level of the last call are kept",
    )
    a = ap.parse_args()
    a.structure, a.threshold_from = METHODS[a.method]
    rl = read_run_labels(a.run_labels)
    rl_lists = {
        t: sorted(f"{k[0]}:{k[1]}" for k, v in rl.items() if v == t) for t in ("white", "dark")
    }
    if rl:
        print(
            f"run labels: {len(rl_lists['white'])} White, {len(rl_lists['dark'])} Dark ({a.run_labels})",
            flush=True,
        )
    t0 = time.time()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    out = P.processing_dir(a.name)
    s4 = {
        f"{t['series']}:{t['run']}": t.get("updated", "")
        for t in json.load(open(os.path.join(P.photon_dir(), "photon.json")))["runs_table"]
    }
    prev = None
    if a.add:
        if not all(
            os.path.exists(f"{out}/{f}") for f in ("hits_summary.json", "shots.csv", "templates.h5")
        ):
            raise SystemExit(
                "--add: no earlier result in this processing (run step 5 in full first)"
            )
        prev = json.load(open(f"{out}/hits_summary.json"))
        ps = prev["summary"].get("settings", {})
        pm = ps.get("method") or next(
            (
                m
                for m, v in METHODS.items()
                if v == (ps.get("structure", "off"), ps.get("threshold_from", "all"))
            ),
            None,
        )
        if pm != a.method:
            raise SystemExit(
                f"--add: the last call used --method {pm} (run step 5 in full to change it)"
            )
        if (prev["summary"].get("run_labels") or {"white": [], "dark": []}) != rl_lists:
            raise SystemExit(
                "--add: the run labels changed since the last call (run step 5 in full)"
            )
        if int(prev["summary"].get("binning", 2)) != a.binning:
            raise SystemExit(
                f"--add: the earlier result has binning {prev['summary'].get('binning', 2)} (run in full)"
            )
        dark = prev["summary"].get("dark_threshold")
        if (
            dark is None
        ):  # an older result: 1 % of the 90th percentile over the earlier runs (step 4 kept them)
            pin = prev.get("inputs") or prev["runs"]
            v = [
                float(r["total_intensity_ph_thr0p5"])
                for r in csv.DictReader(open(os.path.join(P.photon_dir(), "shots.csv")))
                if f"{r['series']}:{r['run']}" in pin
            ]
            dark = 0.01 * float(np.percentile(v, 90))
        data = Data(a.workers, a.binning, dark, only=set(), run_labels=rl)  # the time order only
        comp, load, changed, removed = add_plan(prev, s4, data, a.max_span)
        print(
            f"--add: {len(changed)} runs new or changed in step 4, {len(removed)} removed; {len(comp)} runs to "
            f"compute, {len(load)} to load",
            flush=True,
        )
        data = Data(a.workers, a.binning, dark, only=load, run_labels=rl)
    else:
        data = Data(a.workers, a.binning, run_labels=rl)
    centre = beam_in_bins(data.first, a.binning)
    ring = ring_map(centre)
    shape = next(iter(data.img.values())).shape[1:] if data.img else (512, 512)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    geo = (
        np.hypot(yy - centre[0], xx - centre[1]).astype(np.int64),  # 1-bin shells (profile bump)
        ((np.arctan2(yy - centre[0], xx - centre[1]) + np.pi) / (2 * np.pi) * 90).astype(np.int64)
        % 90,
    )  # 4-degree directions (angular streak)
    labels = read_step5_labels(a.labels)
    if labels:
        nb = sum(v == -1 for v in labels.values())
        print(
            f"labels: {len(labels) - nb} hits, {nb} backgrounds ({a.labels})",
            flush=True,
        )
    todo = [
        p for p in range(len(data.order)) if data.order[p] in data.keys and data.keys[data.order[p]]
    ]
    if prev is not None:
        todo = [p for p in todo if f"{data.order[p][0]}:{data.order[p][1]}" in comp]
    if a.limit:
        todo = [todo[i] for i in np.linspace(0, len(todo) - 1, a.limit).astype(int)]
    from concurrent.futures import ThreadPoolExecutor

    import torch

    ngpu = max(
        1, torch.cuda.device_count()
    )  # windows shared out over the GPUs (threads; the shots in RAM once)

    def both_passes(glob, label):
        cache = WindowCache()  # the windows of this pass by their runs (shared by the lanes)

        def lane(k):
            res = {}
            for i, p in enumerate(todo[k::ngpu], 1):
                res[p] = run_window(
                    data,
                    p,
                    a,
                    ring,
                    geo,
                    glob,
                    device=f"cuda:{k}",
                    labels=labels,
                    cache=cache,
                )
                if i % 10 == 0 or i == len(todo[k::ngpu]):
                    print(
                        f"{label} lane {k} [progress] {i}/{len(todo[k::ngpu])}",
                        flush=True,
                    )
                if k == 0 and i % 100 == 0:
                    print(
                        f"[{time.strftime('%H:%M:%S')}] {label}: ~{i * ngpu}/{len(todo)} ({time.time() - t0:.0f} s)",
                        flush=True,
                    )
            return res

        with ThreadPoolExecutor(ngpu) as ex:
            out = {}
            for r in ex.map(lane, range(ngpu)):
                out.update(r)
        return out

    if prev is None:
        res1 = both_passes(None, "pass 1")
        allv = np.array([v for p in todo for v in res1[p]["v"]["d"] if np.isfinite(v)])

        if a.structure == "on":
            per_window = [
                (tuple(res1[p]["runs"]), res1[p]["seed"]) for p in todo if res1[p].get("seed")
            ]
            glob, info = window_thresholds(per_window, allv, a)
            poolv = info["d"]
        else:  # the version-1.0 pools
            poolv = np.array(
                [v for p in todo for v in res1[p]["v"]["d"][res1[p]["pool"]] if np.isfinite(v)]
            )
            glob = {"d": combined_threshold(allv, poolv, a), "c": None, "z": None, "s": None}
            sd = np.concatenate(
                [res1[p]["seed"]["d"][:, 0] for p in todo if res1[p].get("seed")] or [np.zeros(0)]
            )
            sd = sd[np.isfinite(sd)]
            if a.threshold_from == "auto" and len(sd) >= 3:  # dq_pool: also the seeds' estimate
                # where most shots are hits the pools hold hits too and both estimates above fail
                t_seed = stable_left_threshold(sd, a.z, log=True)
                print(
                    f"pass 1: <D>q threshold estimates all shots / pools {glob['d']:.4g}, seed {t_seed:.4g}",
                    flush=True,
                )
                glob["d"] = min(glob["d"], t_seed)
        theta = glob["d"]
        if a.structure == "on":
            print(
                "pass 1: <D>q threshold estimates "
                + ", ".join(f"{k} {v:.4g}" for k, v in info["d_estimates"].items())
                + f" -> {theta:.4g} (the lowest)",
                flush=True,
            )
        t_all = left_threshold(allv, a.z, log=True) if len(allv) >= 3 else float("nan")
        if a.structure == "on":  # the lowest seed estimate (as used)
            seed_est = [v for k, v in info["d_estimates"].items() if k != "all shots"]
            t_pool = float(min(seed_est)) if seed_est else float("nan")
        else:
            t_pool = left_threshold(poolv, a.z, log=True) if len(poolv) >= 3 else float("nan")
        print(
            f"pass 1: {len(allv)} values ({len(poolv)} {'seed' if a.structure == 'on' else 'pool'} values) -> "
            f"thresholds: all shots {t_all:.4g}, {'seeds' if a.structure == 'on' else 'pool'} {t_pool:.4g}; global "
            f"({a.threshold_from}) {theta:.4g} ({time.time() - t0:.0f} s)",
            flush=True,
        )
        if a.structure == "on":
            for n in STATS[1:]:
                print(
                    f"pass 1: {STAT_NAMES[n]} threshold {glob[n]:.4g} (estimates "
                    + ", ".join(f"{k} {v:.4g}" for k, v in info[n + "_estimates"].items())
                    + "; the seed shots within the <D>q threshold)",
                    flush=True,
                )
    else:  # --add: the global thresholds of the last call
        sm = prev["summary"]
        theta = float(sm["theta"])
        glob = {
            "d": theta,
            "c": sm.get("theta_speckle"),
            "z": sm.get("theta_bump"),
            "s": sm.get("theta_streak"),
        }
        t_all, t_pool = sm.get("theta_all"), sm.get("theta_pool")
        print(f"--add: the global thresholds of the last call: {glob}", flush=True)
        if a.structure == "on" and any(glob[n] is None for n in STATS[1:]):
            raise SystemExit("--add: the last call ran with other pool tests (run step 5 in full)")
    os.makedirs(out, exist_ok=True)
    rows, runs_meta = [], {}
    res2 = both_passes(glob, "pass 2")
    for (
        r
    ) in res2.values():  # hit: every shot outside the pool (a non-hit taken for a hit costs little)
        r["hit"] = (
            np.array(
                [labels.get(k, 0) != -1 for k in r["keys"]], bool
            )  # Non-hit shots are never hits
            if r["no_template"]
            else ~r["pool"]
        )
    fallback = white_fallback(data, a, ring, res2)
    if (
        prev is not None
    ):  # an earlier run whose window holds the same, unchanged runs keeps its result as it was
        for p in list(res2):
            k = f"{data.order[p][0]}:{data.order[p][1]}"
            w = set(json.loads(prev["runs"].get(k, {}).get("window_runs", "[]")))
            if (
                k not in changed
                and w == {f"{s}:{q}" for s, q in res2[p]["runs"]}
                and not w & (changed | removed)
            ):
                del res2[p]
        old_rows = collections.defaultdict(list)
        for r in csv.DictReader(open(f"{out}/shots.csv")):
            if r["dark"] == "0":
                old_rows[f"{r['series']}:{r['run']}"].append(
                    [
                        r["series"],
                        r["run"],
                        r["shot"],
                        r["dq"],
                        int(r["pool"]),
                        int(r["hit"]),
                        r.get("speckle", ""),
                        r.get("bump", ""),
                        r.get("streak", ""),
                    ]
                )
        print(f"--add: {len(res2)} runs with a new result", flush=True)
    order = [
        p
        for p in range(len(data.order))
        if p in res2
        or (
            prev is not None
            and f"{data.order[p][0]}:{data.order[p][1]}" in prev["runs"]
            and f"{data.order[p][0]}:{data.order[p][1]}" in s4
            and p not in res2
            and f"{data.order[p][0]}:{data.order[p][1]}" not in changed
        )
    ]
    old_f = h5py.File(f"{out}/templates.h5", "r") if prev is not None else None
    with h5py.File(f"{out}/templates.h5.tmp", "w") as f:
        for i, p in enumerate(order, 1):
            run = data.order[p]
            name, k = f"{run[0]}_{int(run[1]):05d}", f"{run[0]}:{run[1]}"
            if p not in res2:  # --add: kept as it was
                old_f.copy(old_f[name], f, name=name)
                rows += old_rows[k]
                runs_meta[k] = prev["runs"][k]
                continue
            r = res2[p]
            own = [j for j, kk in enumerate(r["keys"]) if kk[:2] == run]
            for j in own:
                rows.append(
                    [
                        *r["keys"][j],
                        f"{r['v']['d'][j]:.5g}",
                        int(r["pool"][j]),
                        int(r["hit"][j]),
                        f"{r['v']['c'][j]:.4g}",
                        f"{r['v']['z'][j]:.4g}",
                        f"{r['v']['s'][j]:.4g}",
                    ]
                )
            ds = f.create_dataset(name, data=r["t"].astype(np.float32), compression="lzf")
            meta = dict(
                no_template=bool(r.get("no_template", False)),
                white_fallback=r.get("white_fallback", ""),
                seed_clean=r.get("seed_clean") is not False,
                pool=int(r["pool"].sum()),
                window_shots=r["n"],
                c0=r["c0"],
                span_min=r["span"],
                rounds=r["rounds"],
                window_runs=json.dumps([f"{s}:{q}" for s, q in r["runs"]]),
                updated=now,
                src=s4.get(k, ""),
            )
            ds.attrs.update(meta)
            pk = collections.defaultdict(
                list
            )  # the final pool's shots per run (compact: attrs < 64 kB)
            for kk, p in zip(r["keys"], r["pool"]):
                if p:
                    pk[f"{kk[0]}:{kk[1]}"].append(int(kk[2]))
            for kk in r.get(
                "white_keys", []
            ):  # the White run's shots that made the fallback template
                pk[f"{kk[0]}:{kk[1]}"].append(int(kk[2]))
            ds.attrs["pool_keys"] = json.dumps(pk)
            runs_meta[k] = meta
            if i % 20 == 0 or i == len(order):
                print(f"pass 2 write [progress] {i}/{len(order)}", flush=True)
            if i % 200 == 0:
                print(
                    f"[{time.strftime('%H:%M:%S')}] pass 2: {i}/{len(order)} ({time.time() - t0:.0f} s)",
                    flush=True,
                )
        f.attrs.update(
            theta=theta,
            theta_speckle=float("nan") if glob["c"] is None else float(glob["c"]),
            theta_bump=float("nan") if glob["z"] is None else float(glob["z"]),
            theta_streak=float("nan") if glob["s"] is None else float(glob["s"]),
            method=a.method,
            structure=a.structure,
            seed=a.seed,
            threshold_from=a.threshold_from,
            max_bg_photons=a.max_bg_photons,
            min_template=a.min_template,
            z=a.z,
            c0=str(a.c0),
            start=a.start,
            step=a.step,
            min_pool=a.min_pool,
            max_span=a.max_span,
            binning=a.binning,
            note=f"photons per {a.binning} x {a.binning} bin of the cache crop; NaN = masked",
        )
    if old_f is not None:
        old_f.close()
    white_rows, white_rep = white_report(data, f"{out}/templates.h5.tmp", a, ring, geo, glob)
    # run positions (shot order within its run, all the shots of step 4 incl. dark frames)
    pos = {}
    by = collections.defaultdict(list)
    for m in csv.DictReader(open(os.path.join(P.photon_dir(), "shots.csv"))):
        by[(m["series"], m["run"])].append(int(m["shot"]))
    for rk, shots in by.items():
        for j, s in enumerate(sorted(shots)):
            pos[(rk[0], rk[1], str(s))] = j

    # the labels that count for the steps' state (`app.step5_label_sig`: Non-hit labels, and hit labels on the shots
    # that were not hits in this processing's shots.csv as step 5 started, or were marked so before): marked again
    # here, so that the state taken when the step started still holds when it ends (a labelled hit is a hit then)
    prev_marked = set()
    if os.path.exists(f"{out}/shots.csv"):
        for m in csv.DictReader(open(f"{out}/shots.csv")):
            if m.get("dark") == "0" and (
                m.get("pool") == "1" or m.get("hit") == "0" or m.get("label") in ("1", "-1")
            ):
                prev_marked.add((m["series"], m["run"], m["shot"]))

    def applied(kk, x):
        """The shot's label as it counts for the steps' state: -1 (Non-hit), 1 (Single / Multiple on a shot that was
        not a hit, or was marked, when step 5 started), else empty (a labelled hit that was a hit anyway)."""
        v = labels.get(kk, 0)
        return -1 if v == -1 else 1 if v == 1 and kk in prev_marked else ""

    with open(f"{out}/shots.csv.tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "series",
                "run",
                "shot",
                "dark",
                "dq",
                "pool",
                "hit",
                "run_position",
                "speckle",
                "bump",
                "streak",
                "run_label",
                "label",
            ]
        )
        for x in rows:
            kk = tuple(x[:3])
            w.writerow(
                [
                    *kk,
                    0,
                    *x[3:6],
                    pos.get(kk, -1),
                    *(x[i] if len(x) > i else "" for i in (6, 7, 8)),
                    "",
                    applied(
                        kk, x
                    ),  # the label that decided: -1 in the pool, 1 a hit that would pass
                ]
            )
        for x in white_rows:  # White runs: never hits, never in a template
            w.writerow([*x[:3], 0, x[3], 0, 0, pos.get(tuple(x[:3]), -1), *x[4:7], "White", ""])
        for kk in sorted(data.dark):
            w.writerow(
                [
                    *kk,
                    1,
                    "",
                    0,
                    0,
                    pos.get(kk, -1),
                    "",
                    "",
                    "",
                    "Dark" if rl.get(kk[:2]) == "dark" else "",
                    "",
                ]
            )
    if not runs_meta:
        raise SystemExit("no run with usable shots: nothing written")
    summ = {
        "runs": len(runs_meta),
        "shots": len(rows),
        "dark": len(data.dark),
        "theta": theta,
        "theta_speckle": glob["c"],
        "theta_bump": glob["z"],
        "theta_streak": glob["s"],
        "theta_all": t_all,
        "theta_pool": t_pool,
        "hit_share": float(np.mean([x[5] for x in rows])),
        "pool_median": float(np.median([m["pool"] for m in runs_meta.values()])),
        "span_min_median": float(np.median([m["span_min"] for m in runs_meta.values()])),
        "span_min_max": float(max(m["span_min"] for m in runs_meta.values())),
        "runs_span_gt_20min": int(sum(m["span_min"] > 20 for m in runs_meta.values())),
        "c0_median": float(np.nanmedian([m["c0"] for m in runs_meta.values()])),
        "runs_no_template": int(sum(bool(m.get("no_template")) for m in runs_meta.values())),
        "white_fallback": fallback,
        "runs_seed_not_clean": int(sum(m.get("seed_clean") is False for m in runs_meta.values())),
        "run_labels": rl_lists,
        "white_runs": white_rep,
        "labels": {
            "hits": int(sum(v == 1 for v in labels.values())),
            "backgrounds": int(sum(v == -1 for v in labels.values())),
        },
        "binning": a.binning,
        "dark_threshold": data.dark_threshold,
        "settings": vars(a),
        "minutes": (time.time() - t0) / 60,
        "mode": "add" if prev is not None else "full",
        "updated": now,
    }
    res = {
        "summary": summ,
        "runs": runs_meta,
        "inputs": s4,
    }  # inputs: the step-4 runs considered, with their stamps
    json.dump(res, open(f"{out}/hits_summary.json.tmp", "w"), indent=1)
    for n in (
        "templates.h5",
        "shots.csv",
        "hits_summary.json",
    ):  # the three outputs replaced together, at the end
        os.replace(f"{out}/{n}.tmp", f"{out}/{n}")
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == "__main__":
    main()
