"""Step 5: background templates and hits on the GPU for all runs.

Dark frames: shots whose photons above 0.5 photon (step 4) are below 1 % of the 90th percentile
over all shots; never used. Per run, the window is the run and its nearest runs in time, grown by
``--step`` usable shots while the final pool holds fewer than ``--min-pool`` shots; runs are only
added while the window spans at most ``--max-span`` minutes. Starting pool: the ``--start``
fraction of the window's shots with the fewest photons; then up to 5 rounds of: template
(`workbench.lib.background_gpu.Window`: scale-weighted mean with Poisson single-value rejection,
regularized with ``c0`` fixed or from the data) -> <D>q of every window shot (pool shots against
their leave-one-out template) -> pool = all shots with <D>q at most the threshold (re-selected
from all shots every round; at least 20 shots); stop at a pool Jaccard index of at least 0.98.

Threshold: pass 1 with each window's own one-sided threshold (`left_threshold` on log <D>q)
collects all statistics -> the global one-sided threshold (``--z``) for pass 2.

Hits are the run's shots that are not in its final pool. The patterns are the cache's crop binned
``--binning`` x ``--binning`` (2 by default; the binning must be in the cache, step 3a); step 6
and the GUI use the same binning (stored in the outputs).

-> ``<data>/processing/<name>/``: ``templates.h5`` (per run the regularized template of the final
pool in photons per bin, NaN = masked; attrs: pool size and shots, c0, window runs, span, rounds),
``shots.csv`` (per shot: dark, <D>q (column ``dq``), pool, hit, position in the run) and
``hits_summary.json``.

Usage::

    python -B -m workbench.steps.hits --name main [--binning 2] [--c0 data|10]
"""

import argparse
import collections
import csv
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
    others stay in the time order but hold no shots)."""

    def __init__(self, workers, binning, dark_threshold=None, only=None):
        st = {
            (r["series"], r["run"], r["shot"]): float(r["total_intensity_ph_thr0p5"])
            for r in csv.DictReader(open(os.path.join(P.photon_dir(), "shots.csv")))
        }
        p90 = np.percentile(list(st.values()), 90)
        self.dark_threshold = float(0.01 * p90 if dark_threshold is None else dark_threshold)
        self.dark = {k for k, v in st.items() if v < self.dark_threshold}
        t_first = collections.defaultdict(lambda: np.inf)
        for r in csv.DictReader(open(P.index_file())):
            k = (r["series"], r["run"])
            t_first[k] = min(t_first[k], float(r["key"].split("_")[0]))
        self.order = sorted({k[:2] for k in st}, key=lambda k: t_first[k])
        self.t_first = np.array([t_first[r] for r in self.order])
        gain = P.gain()
        load = [k for k in self.order if only is None or f"{k[0]}:{k[1]}" in only]
        paths = [(P.cache_file(s, r), gain, binning) for s, r in load]
        self.first = P.cache_file(*self.order[0])
        self.img, self.mask, self.keys = {}, {}, {}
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

    def window(self, p, size, max_span=np.inf):
        """The run and its nearest runs in time (by start time) until ``size`` usable shots; a run is only
        added while the window spans <= ``max_span`` minutes (the limit is never overshot)."""
        imgs, masks, keys, n, used = [], [], [], 0, []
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
            imgs.append(self.img[r])
            masks.append(self.mask[r])
            keys += self.keys[r]
            n += len(self.keys[r])
            used.append(q)
        span = (self.t_first[max(used)] - self.t_first[min(used)]) / 60 if used else 0.0
        return (
            np.concatenate(imgs),
            np.concatenate(masks),
            keys,
            span,
            [self.order[q] for q in sorted(used)],
        )


def run_window(data, p, a, ring, theta, device="cuda"):
    size = a.step
    while True:
        wi, wm, wk, span, runs = data.window(p, size, a.max_span)
        grown = len(wi) >= size  # False: the span limit (or the data) stopped the growth
        w = Window(wi, wm, ring, device=device, c0=a.c0 if a.c0 == "data" else float(a.c0))
        tot = np.array([wi[i][wm[i]].sum() for i in range(len(wi))])
        pool = tot <= np.percentile(tot, 100 * a.start)
        rounds = 0
        for rounds in range(1, 6):
            if pool.sum() < 20:
                base = d if rounds > 1 else tot  # noqa: F821  (d from the previous round)
                pool = np.zeros(len(wi), bool)
                pool[np.argsort(np.where(np.isfinite(base), base, np.inf))[:20]] = True
            t, d, c0 = w.stats(pool)
            th = theta if theta is not None else left_threshold(d[np.isfinite(d)], a.z, log=True)
            new = np.isfinite(d) & (d <= th)
            jac = (new & pool).sum() / max((new | pool).sum(), 1)
            pool = new
            if jac >= 0.98:
                break
        if pool.sum() < 20:
            pool = np.zeros(len(wi), bool)
            pool[np.argsort(np.where(np.isfinite(d), d, np.inf))[:20]] = True
        t, d, c0 = w.stats(pool)
        n_all = sum(len(v) for v in data.keys.values())
        if pool.sum() >= a.min_pool or not grown or len(wi) >= n_all:
            break
        size += a.step
    return dict(
        t=t.cpu().numpy(),
        d=d,
        pool=pool,
        keys=wk,
        span=span,
        runs=runs,
        rounds=rounds,
        c0=c0,
        n=len(wi),
    )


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c0", default="data", help="'data' (1 / beta^2 per window) or a number")
    ap.add_argument("--z", type=float, default=3.09)
    ap.add_argument("--start", type=float, default=0.25)
    ap.add_argument("--step", type=int, default=100)
    ap.add_argument("--min-pool", type=int, default=40)
    ap.add_argument("--max-span", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--limit", type=int, default=None, help="only this many runs, evenly spread (a test)"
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
        data = Data(a.workers, a.binning, dark, only=set())  # the time order only
        comp, load, changed, removed = add_plan(prev, s4, data, a.max_span)
        print(
            f"--add: {len(changed)} runs new or changed in step 4, {len(removed)} removed; {len(comp)} runs to "
            f"compute, {len(load)} to load",
            flush=True,
        )
        data = Data(a.workers, a.binning, dark, only=load)
    else:
        data = Data(a.workers, a.binning)
    ring = ring_map(beam_in_bins(data.first, a.binning))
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

    def both_passes(theta, label):
        def lane(k):
            res = {}
            for i, p in enumerate(todo[k::ngpu], 1):
                res[p] = run_window(data, p, a, ring, theta, device=f"cuda:{k}")
                if i % 10 == 0 or i == len(todo[k::ngpu]):
                    print(f"{label} lane {k} [progress] {i}/{len(todo[k::ngpu])}", flush=True)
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
        allv = [float(v) for p in todo for v in res1[p]["d"] if np.isfinite(v)]
        theta = left_threshold(np.array(allv), a.z, log=True)
        print(
            f"pass 1: {len(allv)} values -> global threshold {theta:.4g} ({time.time() - t0:.0f} s)",
            flush=True,
        )
    else:  # --add: the global threshold of the last call
        theta = float(prev["summary"]["theta"])
        print(f"--add: the global threshold {theta:.4g} of the last call", flush=True)
    os.makedirs(out, exist_ok=True)
    rows, runs_meta = [], {}
    res2 = both_passes(theta, "pass 2")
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
                    [r["series"], r["run"], r["shot"], r["dq"], int(r["pool"]), int(r["hit"])]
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
                    [*r["keys"][j], f"{r['d'][j]:.5g}", int(r["pool"][j]), int(not r["pool"][j])]
                )
            ds = f.create_dataset(name, data=r["t"].astype(np.float32), compression="lzf")
            meta = dict(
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
    # run positions (shot order within its run, all the shots of step 4 incl. dark frames)
    pos = {}
    by = collections.defaultdict(list)
    for m in csv.DictReader(open(os.path.join(P.photon_dir(), "shots.csv"))):
        by[(m["series"], m["run"])].append(int(m["shot"]))
    for rk, shots in by.items():
        for j, s in enumerate(sorted(shots)):
            pos[(rk[0], rk[1], str(s))] = j
    with open(f"{out}/shots.csv.tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "run", "shot", "dark", "dq", "pool", "hit", "run_position"])
        for x in rows:
            kk = tuple(x[:3])
            w.writerow([*kk, 0, *x[3:], pos.get(kk, -1)])
        for kk in sorted(data.dark):
            w.writerow([*kk, 1, "", 0, 0, pos.get(kk, -1)])
    if not runs_meta:
        raise SystemExit("no run with usable shots: nothing written")
    summ = {
        "runs": len(runs_meta),
        "shots": len(rows),
        "dark": len(data.dark),
        "theta": theta,
        "hit_share": float(np.mean([x[5] for x in rows])),
        "pool_median": float(np.median([m["pool"] for m in runs_meta.values()])),
        "span_min_median": float(np.median([m["span_min"] for m in runs_meta.values()])),
        "span_min_max": float(max(m["span_min"] for m in runs_meta.values())),
        "runs_span_gt_20min": int(sum(m["span_min"] > 20 for m in runs_meta.values())),
        "c0_median": float(np.median([m["c0"] for m in runs_meta.values()])),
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
