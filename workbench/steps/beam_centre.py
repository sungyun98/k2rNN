"""Step 2b: the global beam centre at pixel level from the raw data, for the crops of the cache.

Per sampled run (``--sample-runs`` spread over the index): up to ``--read`` shots spread over the
run, read straight from the raw files (read only); the run's module offsets from them (zero peak,
`workbench.lib.onsite.module_offsets`), the provisional gain and bad-value cut of the calibration
(step 2a) -> photons; of these, the ``--per-run`` shots with the most pixels above 0.5 photon.
Centre of each shot: the Friedel symmetry of a ``--win`` x ``--win`` window around the detector's
nominal centre, the masked normalized cross-correlation (scikit-image masked registration, integer
shift d) of log(1 + photons) with its 180-degree rotation; centre = window centre + d / 2 - 0.5
(half-pixel steps). The beam stop is not masked in the raw frames; it is symmetric about the beam,
so it does not bias the estimate. The global centre is the median over the shots; the per-run
medians and their distances to it are reported.

-> ``<data>/beam_centre.json``: ``{"summary": {global_row, global_col, shots, runs, spreads, ...},
"runs": [...], "shots": [...]}``

Usage::

    python -B -m workbench.steps.beam_centre [--sample-runs 120] [--workers 8]
"""

import argparse
import collections
import csv
import json
import os
import time
from multiprocessing import Pool

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np  # noqa: E402

from workbench.lib import onsite as O  # noqa: E402
from workbench.lib import paths as P  # noqa: E402

G = {}


def one_run(job):
    """The Friedel centres of the brightest of ``read`` shots of one run."""
    series, run = job
    rows = []
    try:
        d, items = O.run_shots(series, run)
        sel = np.unique(
            np.linspace(0, len(items) - 1, min(G["read"], len(items))).round().astype(int)
        )
        fr = O.read_modules(d, [items[i] for i in sel])
        off = O.module_offsets(fr)
        ph = [O.photon_frame(m, off, G["gain"], G["cut"]) for m in fr]
        lit = [np.nansum(f > 0.5) for f in ph]
        r0, c0, w = P.detector().CROP
        cr, cc = r0 + w // 2, c0 + w // 2
        h = G["win"] // 2
        for i in np.argsort(lit)[::-1][: G["per_run"]]:
            x = np.log1p(np.clip(ph[i][cr - h : cr + h, cc - h : cc + h], 0, None))
            dr, dc = O.friedel_centre(x)
            rows.append(
                {"series": series, "run": run, "shot": int(sel[i]), "row": cr + dr, "col": cc + dc}
            )
    except Exception as e:  # noqa: BLE001  (a broken run is reported, the job continues)
        print(f"FAILED {series} {run}: {type(e).__name__}: {e}", flush=True)
    return rows


def self_test():
    """The estimate must recover a known symmetry centre (half-pixel steps), with masks."""
    rng = np.random.default_rng(0)
    n = 256
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    for c in ((128.0, 128.0), (131.0, 125.5), (122.5, 133.0)):
        r2 = (yy - c[0]) ** 2 + (xx - c[1]) ** 2
        img = np.exp(-r2 / 800) * (1 + np.cos(np.sqrt(r2) / 3) ** 2) + 0.01 * rng.random((n, n))
        img[100:110, :] = np.nan  # a gap
        got = np.array(O.friedel_centre(img)) + n // 2
        assert np.allclose(got, c, atol=0.51), (c, got)
    print("self-test passed (known centres recovered to half a pixel)", flush=True)


def _init(g):
    G.update(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--per-run", type=int, default=2, help="the brightest shots of a sampled run used"
    )
    ap.add_argument(
        "--win", type=int, default=1024, help="the window of the symmetry search (pixels)"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample-runs", type=int, default=120)
    ap.add_argument("--read", type=int, default=12, help="shots read per sampled run")
    ap.add_argument("--out", default=None, help="default <data>/beam_centre.json")
    a = ap.parse_args()
    a.out = a.out or P.centre_file()
    self_test()
    cfg = json.load(open(P.calibration_file()))
    runs = sorted({(r["series"], int(r["run"])) for r in csv.DictReader(open(P.index_file()))})
    pick = np.unique(
        np.linspace(0, len(runs) - 1, min(a.sample_runs, len(runs))).round().astype(int)
    )
    g = dict(
        gain=cfg["gain_provisional"],
        cut=cfg["k_cut"] * cfg["sigma_cut"],
        win=a.win,
        read=a.read,
        per_run=a.per_run,
    )
    jobs = [runs[i] for i in pick]
    t0 = time.time()
    rows = []
    with Pool(a.workers, initializer=_init, initargs=(g,)) as p:
        for i, rr in enumerate(p.imap_unordered(one_run, jobs), 1):
            rows += rr
            print(f"[progress] {i}/{len(jobs)}", flush=True)
    if not rows:
        raise SystemExit("no shot gave a centre (see the FAILED messages above)")
    R, C = np.array([r["row"] for r in rows]), np.array([r["col"] for r in rows])
    gc = (float(np.median(R)), float(np.median(C)))
    mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))  # noqa: E731
    per_run = collections.defaultdict(list)
    for r in rows:
        per_run[(r["series"], r["run"])].append((r["row"], r["col"]))
    out_runs = []
    for (s, r), vs in sorted(per_run.items()):
        rc = np.median(np.array(vs), axis=0)
        out_runs.append(
            {"series": s, "run": r, "row": float(rc[0]), "col": float(rc[1]), "n": len(vs)}
        )
    dist = np.array([np.hypot(x["row"] - gc[0], x["col"] - gc[1]) for x in out_runs])
    crop = P.detector().CROP
    summary = {
        "global_row": gc[0],
        "global_col": gc[1],
        "shots": len(rows),
        "runs": len(out_runs),
        "shot_mad_row": mad(R),
        "shot_mad_col": mad(C),
        "run_dist_px_p50_p90_p99_max": [float(v) for v in np.percentile(dist, [50, 90, 99, 100])],
        "runs_beyond_2px": int((dist > 2).sum()),
        "nominal_centre": [crop[0] + crop[2] // 2, crop[1] + crop[2] // 2],
        "minutes": (time.time() - t0) / 60,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with P.atomic_open(a.out) as fh:
        json.dump({"summary": summary, "runs": out_runs, "shots": rows}, fh)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
