"""Step 4: the photon statistics, the global gain and the photons per shot.

From the photon cache (no raw data, no GPU). A run (one raw file per position and chip) holds
several shots. The cache stores per shot and module the value histogram (bins configured by step
2a), the run's module offsets (the zero peak of each module's histograms pooled over the run's
shots) and the counts and sums after the bad-value cut (raw - offset < -10 sigma).

1. Gain and zero-photon spread, both global and from all values: every module histogram of every
   shot is aligned on its run's module offset and all are pooled; the width of the zero peak is
   the zero-photon spread sigma (readout noise plus the shot-to-shot drift around the run
   offsets; the scale of the bad-value cut) and the one-photon peak position minus the zero peak
   is the gain. Per-run gains (the same fit per run) only flag the runs off by more than 1 %.
2. Per shot (statistics only; the data stay continuous): ``total_intensity_ph`` = the sum over
   the kept pixels of (raw - offset(run, module)) / gain (charge-conserving, split photons
   included; noisy by the uncorrected shot-to-shot drift), ``total_intensity_ph_thr0p5`` = the
   same over the pixels above 0.5 photon only (robust; about 25 % low: the split-photon charge
   below the threshold), ``lit_pixels_thr0p5``, ``masked_bad_values`` (the -10 sigma cut) and
   ``readout_noise_ph`` (the width of the shot's zero peak / gain, a diagnostic).

Shot-to-shot offset changes are not corrected; static per-pixel shifts cancel in the background
subtraction of step 5. The dark frames of step 5 come from these totals.

``--add``: only the runs whose cache file is new or rewritten since the last call (its
modification time and size, kept per run in photon.json); the gain and the spreads of the last
call are kept (so the earlier runs' rows and the later steps' results stay valid), the other
runs' rows are kept as they were and the runs whose cache file is gone are dropped. A full call
fits the gain again from all runs.

-> ``<data>/photon_stats/{photon.json, shots.csv}``

Usage::

    python -B -m workbench.steps.photon_stats [--cache <cache dir>] [--workers 8] [--limit N] [--add]
"""

import argparse
import csv
import glob
import json
import os
import time
import traceback
from multiprocessing import Pool

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py  # noqa: E402
import numpy as np  # noqa: E402

from workbench.lib import paths as P  # noqa: E402
from workbench.lib.hist import peak  # noqa: E402


def run_stats(path: str) -> dict | None:
    try:
        return _run_stats(path)
    except Exception:  # noqa: BLE001  (a broken run is reported, the job continues)
        print(f"FAILED {path}\n{traceback.format_exc()}", flush=True)
        return None


def _run_stats(path: str) -> dict:
    with h5py.File(path, "r") as f:
        a = f.attrs
        series, run, lo, bw = (
            str(a["series"]),
            int(a["run"]),
            float(a["hist_lo"]),
            float(a["hist_bw"]),
        )
        offset = np.asarray(a["module_offset"], float)
        t1, hist_hi = float(a["t1"]), float(a["hist_hi"])
        ok, shots = f["ok"][()], f["shot"][()]
        H = f["hist"][()].astype(np.float64)  # (n, 8, bins)
        feats = f["feats"][()]
        names = str(a["feats"]).split(",")
    n, nb = len(ok), H.shape[-1]
    x = lo + bw * (np.arange(nb) + 0.5)
    shift = lambda h, o: np.roll(h, -int(round(o / bw)))  # noqa: E731  (zero peak to x = 0)
    pooled = np.zeros(nb)
    for m in range(8):
        if np.isfinite(offset[m]) and ok.any():
            pooled += shift(H[ok, m].sum(0), offset[m])
    wid = np.full((n, 8), np.nan)
    for s in np.flatnonzero(ok):
        for m in range(8):
            wid[s, m] = peak(x, H[s, m], lo, lo + nb * bw)[1]
    col = {k: names.index(k) for k in ("sum", "n_valid", "sum_gt_t1", "n_above", "n_cut")}
    return {
        "series": series,
        "run": run,
        "x": x,
        "ok": ok,
        "shots": shots,
        "offset": offset,
        "pooled": pooled,
        "wid": wid,
        "H": H,
        "feats": feats,
        "col": col,
        "t1": t1,
        "hi": hist_hi,
    }


def zero_and_one(x: np.ndarray, h: np.ndarray) -> tuple[float, float, float]:
    """Zero peak (position, width) and one-photon peak position of an offset-aligned histogram."""
    z, wz = peak(x, h, -2.5, 2.5)  # the zero peak lies near 0 after the alignment
    sel = x > z + 10 * (wz if np.isfinite(wz) else 0.4)
    o, wo = peak(x, np.where(sel, h, 0.0), x[sel].min() if sel.any() else 0.0, x.max())
    if (
        not np.isfinite(wo) or o > x[-3]
    ):  # no one-photon peak inside the histogram: no gain from this fit
        o = np.nan
    return z, wz, o


def stamp(path: str) -> list:
    """(modification time in ns, size) of a cache file: a rewritten file is a changed run."""
    st = os.stat(path)
    return [st.st_mtime_ns, st.st_size]


def run_id(path: str) -> str:
    return os.path.basename(path)[: -len(".h5")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None, help="the photon cache directory (default CDI_CACHE)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--add",
        action="store_true",
        help="only the new or rewritten cache files; the gain of the last call is kept",
    )
    a = ap.parse_args()
    a.cache = a.cache or P.cache_dir()
    if a.add and a.limit:
        raise SystemExit("--add with --limit would drop the runs beyond the limit")
    files = sorted(glob.glob(os.path.join(a.cache, "*.h5")))[: a.limit]
    if not files:
        raise SystemExit(f"no cache files in {a.cache} (step 3a first)")
    OUT = P.photon_dir()
    os.makedirs(OUT, exist_ok=True)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    stamps = {run_id(f): stamp(f) for f in files}
    prev = None
    if a.add:
        if not os.path.exists(os.path.join(OUT, "photon.json")) or not os.path.exists(
            os.path.join(OUT, "shots.csv")
        ):
            raise SystemExit("--add: no earlier photon statistics (run step 4 in full first)")
        prev = json.load(open(os.path.join(OUT, "photon.json")))
        ptab = {f"{t['series']}_{int(t['run']):05d}": t for t in prev["runs_table"]}
        pfail = prev.get("failed", {})

        def same(k):  # an earlier result without a stamp counts as current
            t = ptab.get(k)
            return t is not None and t.get("cache_stamp", stamps[k]) == stamps[k]

        todo = [
            f for f in files if not same(run_id(f)) and pfail.get(run_id(f)) != stamps[run_id(f)]
        ]
        kept = {k for k in ptab if k in stamps and same(k)}
        print(
            f"--add: {len(todo)} runs new or changed, {len(kept)} kept, {len(set(ptab) - set(stamps))} removed",
            flush=True,
        )
    else:
        todo = files
    t0, runs, failed = time.time(), [], {}
    with Pool(a.workers) as p:
        for k, (f, r) in enumerate(zip(todo, p.imap(run_stats, todo)), 1):
            if r is not None:
                r["cache_stamp"] = stamps[run_id(f)]
                runs.append(r)
            else:
                failed[run_id(f)] = stamps[run_id(f)]
            if k % 100 == 0 or k == len(todo):
                el = (time.time() - t0) / 60
                print(f"[progress] {k}/{len(todo)} runs ({el:.1f} min)", flush=True)
    if prev is None and not runs:
        raise SystemExit("every run failed (see the FAILED messages above)")
    if prev is not None:
        failed.update({k: v for k, v in pfail.items() if k in stamps and stamps[k] == v})
    x = runs[0]["x"] if runs else None
    if prev is None:
        # 1. global gain and zero-photon spread from all values (aligned on the run offsets and pooled)
        z, sigma_raw, one = zero_and_one(x, np.sum([r["pooled"] for r in runs], axis=0))
        gain = one - z
    else:  # --add: the gain and the spreads of the last call
        gain, sigma_raw = prev["gain_raw_per_ph"], prev["zero_photon_spread_raw"]
        z = prev["zero_peak_after_alignment_raw"]
    for r in runs:
        zr, _, orun = zero_and_one(x, r["pooled"])
        r["gain"] = orun - zr
    off_runs = [
        [r["series"], r["run"], r["gain"]] for r in runs if not abs(r["gain"] / gain - 1) <= 0.01
    ]
    # 2. per shot: total intensity (all kept pixels; and only pixels above 0.5 photon), lit pixels, masked
    #    bad values, readout noise (diagnostic). Totals are statistics only: the data stay continuous.
    rows, sig_all = [], []
    for r in runs:
        H, F, c, o = r["H"], r["feats"], r["col"], r["offset"]
        good = np.isfinite(o)
        for s in range(len(r["ok"])):
            sig = float(np.nanmedian(r["wid"][s]) / gain)
            total = float(np.sum((F[s, :, c["sum"]] - F[s, :, c["n_valid"]] * o)[good]) / gain)
            thr, lit = 0.0, 0
            for m in np.flatnonzero(good):
                above = x - o[m] > 0.5 * gain
                thr += float((H[s, m][above] * (x[above] - o[m])).sum())
                # values beyond the histogram: their sum = sum over v > t1 minus the histogram part above t1
                in_hist = (H[s, m] * x)[x > r["t1"]].sum()
                n_hi = F[s, m, c["n_above"]]
                thr += float(F[s, m, c["sum_gt_t1"]] - in_hist - n_hi * o[m])
                lit += int(H[s, m][above].sum() + n_hi)
            if r["ok"][s]:
                sig_all.append(sig)
            rows.append(
                [
                    r["series"],
                    r["run"],
                    int(r["shots"][s]),
                    int(r["ok"][s]),
                    f"{total:.6g}",
                    f"{thr / gain:.6g}",
                    lit,
                    int(F[s, :, c["n_cut"]].sum()),
                    f"{sig:.4f}",
                ]
            )
    table = [
        {
            "series": r["series"],
            "run": r["run"],
            "gain_raw_per_ph": r["gain"],
            "module_offset_raw": [round(float(v), 4) for v in r["offset"]],
            "cache_stamp": r["cache_stamp"],
            "updated": now,
        }
        for r in runs
    ]
    if prev is not None:  # the kept runs' rows, table entries and flags as they were
        new_ids = {f"{r['series']}_{int(r['run']):05d}" for r in runs}
        keep = lambda s_, r_: f"{s_}_{int(r_):05d}" in kept and f"{s_}_{int(r_):05d}" not in new_ids  # noqa: E731
        for q in csv.reader(open(os.path.join(OUT, "shots.csv"))):
            if q[0] != "series" and keep(q[0], q[1]):
                rows.append([q[0], int(q[1]), int(q[2]), int(q[3]), *q[4:7], int(q[7]), q[8]])
                if q[3] == "1":
                    sig_all.append(float(q[8]))
        for t in prev["runs_table"]:  # kept; an entry without a stamp gets its cache file's stamp
            if keep(t["series"], t["run"]):
                t.setdefault("cache_stamp", stamps[f"{t['series']}_{int(t['run']):05d}"])
                table.append(t)
        off_runs += [o for o in prev.get("runs_gain_off_1pct", []) if keep(o[0], o[1])]
    rows.sort(key=lambda q: (q[0], q[1], q[2]))
    tmp = os.path.join(OUT, "shots.csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "series",
                "run",
                "shot",
                "ok",
                "total_intensity_ph",
                "total_intensity_ph_thr0p5",
                "lit_pixels_thr0p5",
                "masked_bad_values",
                "readout_noise_ph",
            ]
        )
        w.writerows(rows)
    os.replace(tmp, os.path.join(OUT, "shots.csv"))
    cfg = json.load(open(P.calibration_file()))
    summary = {
        "gain_raw_per_ph": gain,
        "zero_photon_spread_ph": sigma_raw / gain,
        "zero_photon_spread_raw": sigma_raw,
        "zero_peak_after_alignment_raw": z,
        "readout_noise_ph_median": float(np.median(sig_all)),
        "config": {k: v for k, v in cfg.items() if k != "runs_rejected"},
        "runs": len(table),
        "shots": len(rows),
        "runs_gain_off_1pct": off_runs,
        "runs_table": sorted(table, key=lambda q: (q["series"], int(q["run"]))),
        "failed": failed,
        "cache": os.path.abspath(a.cache),
        "gain_from": prev.get("gain_from", prev.get("updated", "")) if prev is not None else now,
        "updated": now,
        "mode": "add" if prev is not None else "full",
    }
    with open(os.path.join(OUT, "photon.json.tmp"), "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(os.path.join(OUT, "photon.json.tmp"), os.path.join(OUT, "photon.json"))
    if abs(sigma_raw / cfg["sigma_cut"] - 1) > 0.1:
        print(
            f"WARNING: zero-photon spread {sigma_raw:.3f} raw differs from the cut's {cfg['sigma_cut']:.3f} by > 10 %"
        )
    print(
        f"done: gain {gain:.4f} raw per photon, zero-photon spread {sigma_raw / gain:.4f} photon ({sigma_raw:.3f} raw;"
        f" the cut used {cfg['sigma_cut']:.3f}), readout {summary['readout_noise_ph_median']:.4f} photon, "
        f"{len(rows)} shots, {len(off_runs)} runs off by > 1 %"
        + (
            f"; --add: {len(runs)} runs added or updated, the gain of {summary['gain_from']} kept"
            if prev
            else ""
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
