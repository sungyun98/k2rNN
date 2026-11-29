"""Steps 1, 2a, 3a / 3b: the shot index, the detector calibration and the photon cache.

The raw data are only read (run with ``python -B``; nothing is imported from the data tree).

index (step 1)
    The run logs (``CDI_LOG``; columns and series filters from `workbench.lib.paths`) -> run
    directories -> positions -> shots (the detector code's raw layout) -> ``<data>/index.csv``
    (series, run, position, counter, shot, key, pulse_id, fluence, delay; fluence and delay in
    the log's units). The runs without a directory or with an unreadable file are listed in
    ``<data>/index_problems.json`` (DIR_NOT_EXIST / RAW_CORRUPTED). The shots of a run are
    numbered 0, 1, ... in acquisition order (as in the run viewer).
config (step 2a)
    Automatic histogram calibration from a robust pre-pass: a few shots from many runs spread over
    the data; per frame and module the median (zero level) and 1.4826 x MAD (sigma0) of the valid
    values; per sampled run the first photon peak of its zero-aligned values (provisional gain g)
    and the zero-photon spread around its module offsets (sigma of the bad-value cut); medians
    over frames and runs, runs off by more than 5 MAD rejected. Histogram bins of sigma0 / 4 from
    (lowest module zero) - (k_cut + 2) sigma0 to (highest module zero) + 3.5 g; photon counting
    is required (g / sigma0 > 10). -> ``<data>/calibration.json``
cache (steps 3a / 3b)
    Per run, all shots are read first: per shot and module the value histogram (all valid
    values); the run's module offsets (the zero peak of each module's histograms pooled over the
    run's shots); then the bad-value cut, raw - offset(run, module) < -k_cut sigma is masked
    (k_cut = 10), and optionally the pixels at or above a constant saturation threshold. From the
    remaining pixels: the per-module counts and sums and the 512 x 512-bin crop around the beam
    centre (step 2b) binned 2 x 2 (``crop2``, always) and, if asked, b x b (b = 1, 3, 4:
    ``crop<b>``): bin sums as int32 at 1/128 raw unit (exact in practice) with Bitshuffle-LZ4,
    and the valid-pixel count per bin (a bin with a masked pixel is masked downstream).
    -> ``<cache dir>/<series>_<run>.h5`` (written atomically); a run already cached with the same
    calibration, centre, binnings and saturation threshold is kept; ``<cache dir>/problems.txt``
    lists the unreadable or failed runs. ``--runs series:run,...`` (step 3b): only these runs,
    also before the index exists.

Usage::

    python -B -m workbench.steps.index_cache index
    python -B -m workbench.steps.index_cache config [--workers 8]
    python -B -m workbench.steps.index_cache cache --centre <data>/beam_centre.json \\
        [--binnings 2,3] [--workers 8]
"""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import time
import traceback

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # read-only access over NFS: no lock files
import h5py  # noqa: E402
import hdf5plugin  # noqa: E402,F401  (the Bitshuffle-LZ4 filter of the cache)
import numpy as np  # noqa: E402

from workbench.lib import paths as P  # noqa: E402
from workbench.lib.hist import first_photon_peak, peak  # noqa: E402

DET = P.detector()
CHIPS_4M, CROP, DAQ_FLAG = DET.CHIPS, DET.CROP, DET.DAQ_FLAG
assemble, crop_for_centre, module_valid = DET.assemble, DET.crop_for_centre, DET.module_valid

FEATS = ("n_valid", "sum", "n_gt_t1", "sum_gt_t1", "n_gt_t2", "max", "n_below", "n_above", "n_cut")
K_CUT = 10.0  # bad-value cut in sigma below the run's module offset
SCALE = 128  # fixed-point cache images, 1/128 raw per count
N_SAMPLE_RUNS, N_SAMPLE_SHOTS = 60, 3  # pre-pass of the histogram configuration
TIMEOUT = 1800  # s without any finished run (normally 15-60 s per run): the remaining runs are logged and skipped


def run_dir(series: str, run: int) -> str | None:
    return DET.run_dir(P.raw_dirs(), series, run)


def build_index() -> None:
    rows, seen = [], set()
    problems = {}  # "<series>|<run>" -> DIR_NOT_EXIST / RAW_CORRUPTED (the run log's Log in the GUI)
    log = P.read_log()
    for li, r in enumerate(log, 1):
        if li % 50 == 0 or li == len(log):
            print(f"[progress] {li}/{len(log)}", flush=True)
        series, run = r["series"], r["run"]
        if not P.keep_series(series) or (series, run) in seen:
            continue
        seen.add((series, run))
        d = run_dir(series, run)
        if d is None:
            print(f"missing run directory: {series} run {run}", flush=True)
            problems[f"{series}|{run}"] = "DIR_NOT_EXIST"
            continue
        shot = 0
        for pos in DET.positions(d):
            try:
                with h5py.File(DET.chip_file(d, CHIPS_4M[0], pos), "r") as h:
                    keys = DET.shot_keys(h)
            except Exception as e:  # noqa: BLE001  (broken file: report and skip)
                print(f"unreadable: {series} run {run} {pos}: {type(e).__name__}: {e}", flush=True)
                problems[f"{series}|{run}"] = "RAW_CORRUPTED"
                continue
            for counter, k in enumerate(keys):
                rows.append(
                    [
                        series,
                        run,
                        pos,
                        counter,
                        shot,
                        k,
                        DET.pulse_id(k) if hasattr(DET, "pulse_id") else "",
                        r["fluence"],
                        r["delay"],
                    ]
                )
                shot += 1
    out = P.data_dir()
    os.makedirs(out, exist_ok=True)
    head = ["series", "run", "position", "counter", "shot", "key", "pulse_id", "fluence", "delay"]
    _write_csv(P.index_file(), head, rows)
    with open(
        os.path.join(out, "index_problems.json.tmp"), "w"
    ) as f:  # the runs step 1 could not read
        json.dump(problems, f, indent=1)
    os.replace(
        os.path.join(out, "index_problems.json.tmp"), os.path.join(out, "index_problems.json")
    )
    print(
        f"index: {len(rows)} shots in {len(seen)} runs; {len(problems)} run(s) missing or unreadable",
        flush=True,
    )


def _write_csv(path: str, head: list, rows: list) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    os.replace(tmp, path)


def _sample_frame_stats(job: tuple) -> dict | None:
    """Pre-pass for one sampled run: per frame and module the median and 1.4826 MAD of the valid
    values, the provisional gain and the zero-photon spread around the run's module offsets."""
    series, run, shots = job
    try:
        d = run_dir(series, run)
        mv = module_valid()
        frames = []
        for pos, key, _ in shots:
            files = [h5py.File(DET.chip_file(d, c, pos), "r") for c in CHIPS_4M]
            try:
                frames.append(_read_shot(files, key))
            finally:
                for f in files:
                    f.close()
        med, mad, aligned, per_mod = [], [], [], [[] for _ in range(8)]
        for mods in frames:
            valid = mv & (mods != DAQ_FLAG) & np.isfinite(mods)
            zm, sm = np.full(8, np.nan), np.full(8, np.nan)
            for m in range(8):
                v = mods[m][valid[m]][::4]  # every 4th pixel is plenty for medians
                if v.size < 1000:
                    continue
                zm[m] = np.median(v)
                sm[m] = 1.4826 * np.median(np.abs(v - zm[m]))
                aligned.append(v - zm[m])
                per_mod[m].append(v)
            med.append(zm)
            mad.append(sm)
        med, mad = np.array(med), np.array(mad)
        sig0 = float(np.nanmedian(mad))
        g = first_photon_peak(np.concatenate(aligned), sig0) if aligned else np.nan
        # zero-photon spread around this run's module offsets (zero levels pooled over its frames)
        z_run = np.nanmedian(med, axis=0)
        dev = np.concatenate(
            [np.concatenate(per_mod[m]) - z_run[m] for m in range(8) if per_mod[m]]
        )
        dev = dev[np.abs(dev) < 5 * sig0]
        h, e = np.histogram(dev, bins=np.arange(-5 * sig0, 5 * sig0 + sig0 / 8, sig0 / 4))
        _, s_pool = peak(0.5 * (e[1:] + e[:-1]), h.astype(np.float64), -2 * sig0, 2 * sig0)
        return {
            "series": series,
            "run": run,
            "z_run": z_run.tolist(),
            "sigma0": sig0,
            "gain": g,
            "sigma_pool": s_pool,
            "frames": len(frames),
        }
    except Exception as e:  # noqa: BLE001  (a broken sampled run is skipped)
        print(f"config: {series} {run} skipped: {type(e).__name__}: {e}", flush=True)
        return None


def build_config(workers: int) -> None:
    """Automatic, outlier-robust histogram calibration; writes ``calibration.json``."""
    jobs = {}
    with open(P.index_file()) as f:
        for r in csv.DictReader(f):
            jobs.setdefault((r["series"], int(r["run"])), []).append(
                (r["position"], r["key"], int(r["shot"]))
            )
    runs = sorted(jobs)
    pick = [runs[int(i)] for i in np.linspace(0, len(runs) - 1, min(N_SAMPLE_RUNS, len(runs)))]
    todo = []
    for k in pick:  # first, middle and last shot of each sampled run
        sh = jobs[k]
        todo.append(
            (
                k[0],
                k[1],
                [sh[int(i)] for i in np.linspace(0, len(sh) - 1, min(N_SAMPLE_SHOTS, len(sh)))],
            )
        )
    with mp.Pool(workers) as p:
        res = []
        for i, r in enumerate(p.imap(_sample_frame_stats, todo), 1):
            print(f"[progress] {i}/{len(todo)}", flush=True)
            if r is not None:
                res.append(r)

    def robust(vals):  # median and MAD of per-run values, and the runs within 5 MAD
        v = np.array(vals, float)
        med = np.nanmedian(v)
        mad = 1.4826 * np.nanmedian(np.abs(v - med))
        return med, mad, np.abs(v - med) <= 5 * max(mad, 1e-12 * abs(med) + 1e-12)

    s0, _, ok_s = robust([r["sigma0"] for r in res])
    g, _, ok_g = robust([r["gain"] for r in res])
    sp, _, ok_p = robust([r["sigma_pool"] for r in res])
    keep = ok_s & ok_g & ok_p & np.isfinite([r["gain"] for r in res])
    good = [r for r, k in zip(res, keep) if k]
    s0 = float(np.median([r["sigma0"] for r in good]))
    g = float(np.median([r["gain"] for r in good]))
    sp = float(np.median([r["sigma_pool"] for r in good]))
    z = np.array([r["z_run"] for r in good], float).ravel()
    z_lo, z_hi = float(np.nanpercentile(z, 1)), float(np.nanpercentile(z, 99))
    if not g / s0 > 10:
        raise SystemExit(
            f"photon peaks not resolved: g / sigma0 = {g / s0:.1f} (photon counting is required)"
        )
    bw = s0 / 4
    lo = z_lo - (K_CUT + 2) * s0
    hi = z_hi + 3.5 * g
    nb = int(np.ceil((hi - lo) / bw))
    cfg = {
        "hist_lo": lo,
        "hist_bw": bw,
        "hist_nb": nb,
        "hist_hi": lo + nb * bw,
        "gain_provisional": g,
        "sigma0": s0,
        "sigma_cut": sp,
        "k_cut": K_CUT,
        "zero_lo_p1": z_lo,
        "zero_hi_p99": z_hi,
        "runs_sampled": len(res),
        "runs_used": len(good),
        "runs_rejected": [
            [r["series"], r["run"], r["sigma0"], r["gain"], r["sigma_pool"]]
            for r, k in zip(res, keep)
            if not k
        ],
    }
    config = P.calibration_file()
    with open(config + ".tmp", "w") as f:
        json.dump(cfg, f, indent=1)
    os.replace(config + ".tmp", config)
    print(json.dumps({k: v for k, v in cfg.items() if k != "runs_rejected"}), flush=True)
    print(f"rejected runs: {cfg['runs_rejected']}", flush=True)


def cache_run(job: tuple) -> str:
    """Cache one run; never raises (a failed run is logged and left for a later pass)."""
    series, run, shots, cfg, cache_dir = job  # shots: [(position, key, shot)]
    out = P.cache_file(series, run, cache_dir)
    if os.path.exists(out):
        try:
            with h5py.File(out, "r") as h:
                need = [f"crop{b}" for b in EXTRA_BINNINGS if f"crop{b}" in cfg]
                if (
                    "err" in h
                    and "module_offset" in h.attrs
                    and "crop2_scale" in h.attrs
                    and all(k in h for k in need)
                    and _same_config(h.attrs.get("config"), cfg)
                    and len(h["shot"])
                    == len(shots)  # all the run's shots (a run still being written grows)
                ):
                    return f"{series} {run}: exists"
        except Exception:  # noqa: BLE001  (unreadable output: rebuild it)
            pass
    try:
        return _cache_run(series, run, shots, out, cfg)
    except Exception as e:  # noqa: BLE001
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out[:-3] + ".err.json", "w") as f:
            json.dump(
                {"series": series, "run": run, "error": repr(e), "trace": traceback.format_exc()}, f
            )
        return f"{series} {run}: FAILED {type(e).__name__}: {str(e)[:200]}"


EXTRA_BINNINGS = (1, 3, 4)  # besides the 2 x 2 crop (always stored)
CONFIG_KEYS = (
    "hist_lo",
    "hist_bw",
    "hist_nb",
    "gain_provisional",
    "k_cut",
    "sigma_cut",
    "crop",
    "crop1",
    "crop3",
    "crop4",
    "saturation_raw",
    "beam_centre",
)


def _same_config(stored, cfg) -> bool:
    """The cache was built with this calibration, centre, binnings and saturation threshold."""
    if stored is None:
        return False
    try:
        a = json.loads(stored)
    except (TypeError, ValueError):
        return False
    b = json.loads(
        json.dumps({k: v for k, v in cfg.items() if k != "runs_rejected"}, default=float)
    )
    return all(a.get(k) == b.get(k) for k in CONFIG_KEYS)


def run_shots_raw(series: str, run: int) -> list:
    """[(position, key, shot)] of a run straight from the raw layout, numbered as the index does (step 3b)."""
    d = run_dir(series, run)
    if d is None:
        raise FileNotFoundError(f"no run directory for {series} run {run}")
    out = []
    for pos in DET.positions(d):
        with h5py.File(DET.chip_file(d, CHIPS_4M[0], pos), "r") as h:
            out += [(pos, k, len(out) + i) for i, k in enumerate(DET.shot_keys(h))]
    return out


def _read_shot(files: list, key: str) -> np.ndarray:
    return DET.read_shot(files, key)


def _cache_run(series: str, run: int, shots: list, out: str, cfg: dict) -> str:
    t0 = time.time()
    d = run_dir(series, run)
    if d is None:
        raise FileNotFoundError("run directory missing")
    lo, bw, nb = cfg["hist_lo"], cfg["hist_bw"], cfg["hist_nb"]
    hi = lo + nb * bw
    g, cut = cfg["gain_provisional"], cfg["k_cut"] * cfg["sigma_cut"]
    t1, t2 = 0.5 * g, 1.5 * g  # nominal 0.5 and 1.5 photons (features only)
    n = len(shots)
    mv = module_valid()
    r0, c0, w = cfg.get("crop", CROP)  # the 2 x 2 crop around the beam centre (--centre)
    hist = np.zeros((n, 8, nb), np.int32)
    feats = np.zeros((n, 8, len(FEATS)), np.float64)
    # int32 at 1 / SCALE raw (exact in practice: 1/128 raw ~ the raw FP32 resolution at ~130,000 raw), Bitshuffle-LZ4;
    # the bin sums and the encoding in FP64
    lim = (2**31 - 1) / SCALE
    crop2 = np.zeros((n, w // 2, w // 2), np.int32)
    crop2n = np.zeros((n, w // 2, w // 2), np.uint8)
    extra = {
        b: cfg[f"crop{b}"] for b in EXTRA_BINNINGS if f"crop{b}" in cfg
    }  # only the binnings asked for
    ex_img = {b: np.zeros((n, cw // b, cw // b), np.int32) for b, (_, _, cw) in extra.items()}
    ex_n = {b: np.zeros((n, cw // b, cw // b), np.uint8) for b, (_, _, cw) in extra.items()}

    def enc(v):  # bin sums (FP64) -> stored values
        return np.round(np.clip(v, -lim, lim) * SCALE).astype(np.int32)

    ok = np.zeros(n, bool)
    err, note = [""] * n, [""] * n  # err: not readable (ok False); note: readable but suspicious
    seen, frames = {}, {}
    by_pos = {}
    for i, (pos, key, _) in enumerate(shots):
        by_pos.setdefault(pos, []).append((i, key))
    # 1. read all shots of the run and build the histograms of all valid values
    for pos, items in by_pos.items():
        files, open_err = [], ""
        for c in CHIPS_4M:
            try:
                files.append(h5py.File(DET.chip_file(d, c, pos), "r"))
            except Exception as e:  # noqa: BLE001
                open_err = f"open chip {c} / {pos}: {type(e).__name__}: {str(e)[:120]}"
                break
        try:
            for i, key in items:
                if open_err:
                    err[i] = open_err
                    continue
                try:
                    mods = _read_shot(files, key)
                except Exception as e:  # noqa: BLE001
                    err[i] = f"{type(e).__name__}: {str(e)[:150]}"
                    continue
                valid = mv & (mods != DAQ_FLAG) & np.isfinite(mods)
                for m in range(8):
                    idx = np.floor((mods[m][valid[m]] - lo) / bw).astype(np.int64)
                    hist[i, m] = np.bincount(idx[(idx >= 0) & (idx < nb)], minlength=nb)
                vals = mods[valid]
                h = hashlib.blake2b(mods.tobytes(), digest_size=8).hexdigest()
                if vals.size == 0:
                    note[i] = "no valid pixels"
                elif vals.min() == vals.max():
                    note[i] = f"constant frame ({vals.min():g})"
                elif h in seen:
                    note[i] = f"duplicate of shot {seen[h]}"
                seen.setdefault(h, shots[i][2])
                frames[i] = (mods, valid)
                ok[i] = True
        finally:
            for f in files:
                f.close()
    # 2. the run's module offsets: zero peak of each module's histograms pooled over the run's shots
    x = lo + bw * (np.arange(nb) + 0.5)
    offset = np.array(
        [
            peak(x, hist[ok, m].sum(0).astype(np.float64), lo, lo + nb * bw)[0]
            if ok.any()
            else np.nan
            for m in range(8)
        ]
    )
    # 3. bad-value cut, features and binned frames from the remaining pixels
    for i, (mods, valid) in frames.items():
        keep = valid.copy()
        for m in range(8):
            if np.isfinite(offset[m]):
                keep[m] &= mods[m] - offset[m] >= -cut
        if cfg.get("saturation_raw") is not None:  # a constant saturation threshold (raw units)
            keep &= mods < cfg["saturation_raw"]
        for m in range(8):
            v = mods[m][keep[m]]
            g1 = v > t1
            vmax = v.max() if v.size else 0.0
            feats[i, m] = (
                v.size,
                v.sum(dtype=np.float64),
                g1.sum(),
                v[g1].sum(dtype=np.float64),
                (v > t2).sum(),
                vmax,
                (mods[m][valid[m]] < lo).sum(),
                (v >= hi).sum(),
                (valid[m] & ~keep[m]).sum(),
            )
        frame = assemble(
            np.where(keep, mods, DAQ_FLAG)
        )  # masked pixels become NaN like the DAQ flag
        fin = np.isfinite(frame)
        z = np.where(fin, frame, 0.0).astype(
            np.float64
        )  # FP64 bin sums (FP32 step at 1.2 M raw: 0.125 raw)
        v, cnt = _binned(z, fin, (r0, c0, w), 2)
        crop2[i], crop2n[i] = enc(v), cnt
        for b, cr in extra.items():
            v, cnt = _binned(z, fin, cr, b)
            ex_img[b][i], ex_n[b][i] = enc(v), cnt
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with h5py.File(tmp, "w") as h:
        h["position"] = np.array([s[0] for s in shots], dtype="S")
        h["key"] = np.array([s[1] for s in shots], dtype="S")
        h["shot"] = np.array([s[2] for s in shots], np.int32)
        h["ok"] = ok
        h["err"] = np.array(err, dtype="S")
        h["note"] = np.array(note, dtype="S")
        arrays = (
            [("hist", hist), ("feats", feats), ("crop2", crop2), ("crop2_n", crop2n)]
            + [(f"crop{b}", ex_img[b]) for b in extra]
            + [(f"crop{b}_n", ex_n[b]) for b in extra]
        )
        for k, v in arrays:
            img = k.startswith("crop") and not k.endswith("_n")
            kw = dict(**hdf5plugin.Bitshuffle(cname="lz4")) if img else dict(compression="lzf")
            h.create_dataset(k, data=v, chunks=(1,) + v.shape[1:], **kw)
        h.attrs.update(crop2_scale=SCALE)  # stored value / scale = raw bin sum
        for b, (er, ec, ew) in extra.items():
            h.attrs.update(
                {f"crop{b}_r0": er, f"crop{b}_c0": ec, f"crop{b}_w": ew, f"crop{b}_scale": SCALE}
            )
        h.attrs.update(
            hist_lo=lo,
            hist_hi=hi,
            hist_bw=bw,
            t1=t1,
            t2=t2,
            feats=",".join(FEATS),
            crop_r0=r0,
            crop_c0=c0,
            crop_w=w,
            beam_centre=cfg.get("beam_centre", [np.nan, np.nan]),
            series=series,
            run=run,
            module_offset=offset,
            cut=cut,
            config=json.dumps({k: v for k, v in cfg.items() if k != "runs_rejected"}),
        )
    os.replace(tmp, out)
    n_err, n_note = sum(bool(e) for e in err), sum(bool(x) for x in note)
    first = next((e for e in err if e), next((x for x in note if x), ""))
    extra = f", {n_err} unreadable, {n_note} flagged ({first})" if n_err or n_note else ""
    n_cut = int(feats[ok, :, FEATS.index("n_cut")].sum())
    return f"{series} {run}: {ok.sum()}/{n} shots, {n_cut / max(ok.sum(), 1):.0f} cut px / shot{extra}, {time.time() - t0:.0f} s"


def _binned(z: np.ndarray, fin: np.ndarray, crop: tuple, b: int):
    """(bin sums, valid-pixel counts) of the w x w crop (r0, c0, w) of a frame binned b x b; pixels outside the
    frame count as invalid (a 4 x 4 crop of 2048 pixels may reach past the frame edge)."""
    r0, c0, w = crop
    H, W = z.shape
    zz, ff = np.zeros((w, w)), np.zeros((w, w), bool)
    rr0, cc0, rr1, cc1 = max(r0, 0), max(c0, 0), min(r0 + w, H), min(c0 + w, W)
    if rr1 > rr0 and cc1 > cc0:
        zz[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = z[rr0:rr1, cc0:cc1]
        ff[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = fin[rr0:rr1, cc0:cc1]
    n = w // b
    return zz.reshape(n, b, n, b).sum((1, 3)), ff.reshape(n, b, n, b).sum((1, 3)).astype(np.uint8)


def build_cache(
    workers: int,
    limit: int | None,
    cache_dir: str,
    centre: str,
    saturation: float | None = None,
    saturation_unit: str = "raw",
    binnings: str = "2",
    runs: str = "",
) -> None:
    cfg = json.load(open(P.calibration_file()))
    if saturation is not None:
        cfg["saturation_raw"] = float(saturation) * (
            cfg["gain_provisional"] if saturation_unit == "photon" else 1.0
        )
        print(
            f"saturation threshold {cfg['saturation_raw']:.6g} raw (pixels at or above are masked)",
            flush=True,
        )
    c = json.load(open(centre))[
        "summary"
    ]  # the beam centre of step 2b: the crops are centred on it
    cfg["beam_centre"] = [c["global_row"], c["global_col"]]
    cfg["crop"] = list(crop_for_centre(c["global_row"], c["global_col"]))
    for b in sorted({int(x) for x in str(binnings).split(",") if x.strip()} - {2}):
        if b not in EXTRA_BINNINGS:
            raise SystemExit(f"binning {b} is not supported (1, 2, 3 or 4)")
        cfg[f"crop{b}"] = list(
            crop_for_centre(c["global_row"], c["global_col"], w=512 * b, binning=b)
        )
    print(
        f"beam centre {cfg['beam_centre']} -> crop {cfg['crop']}"
        + "".join(f", crop{b} {cfg[f'crop{b}']}" for b in EXTRA_BINNINGS if f"crop{b}" in cfg),
        flush=True,
    )
    jobs, missing = (
        {},
        [],
    )  # missing: runs of --runs that could not be listed (reported as problems)
    if os.path.exists(P.index_file()):  # --runs works before an index exists (on site)
        with open(P.index_file()) as f:
            for r in csv.DictReader(f):
                jobs.setdefault((r["series"], int(r["run"])), []).append(
                    (r["position"], r["key"], int(r["shot"]))
                )
    if (
        runs
    ):  # only these runs ("series:run,..."), taken from the raw layout when not in the index yet
        want = [
            (x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in runs.split(",") if x.strip()
        ]
        got = {}
        for k in want:  # one run that cannot be listed does not stop the others
            try:
                got[k] = jobs[k] if k in jobs else run_shots_raw(*k)
            except Exception as e:  # noqa: BLE001
                missing.append(f"{k[0]} {k[1]}: FAILED {type(e).__name__}: {str(e)[:200]}")
                print(missing[-1], flush=True)
        jobs = got
    elif not jobs:
        raise SystemExit("no index (step 1) and no --runs")
    todo = [(s, r, v, cfg, cache_dir) for (s, r), v in jobs.items()][:limit]
    print(
        f"cache: {len(todo)} runs, {sum(len(t[2]) for t in todo)} shots, {workers} workers",
        flush=True,
    )
    t0, bad = time.time(), list(missing)
    pool = mp.Pool(workers, maxtasksperchild=20)
    try:  # the runs reported as they finish; a hung read stops the step once no run finished for TIMEOUT s
        pending = {i: (job, pool.apply_async(cache_run, (job,))) for i, job in enumerate(todo)}
        k, last = 0, time.time()
        while pending:
            ready = [i for i, (_, r) in pending.items() if r.ready()]
            if not ready:
                if time.time() - last > TIMEOUT:
                    for job, _ in pending.values():
                        msg = (
                            f"{job[0]} {job[1]}: TIMEOUT (no run finished for {TIMEOUT} s; skipped)"
                        )
                        bad.append(msg)
                        print(msg, flush=True)
                    break
                time.sleep(0.5)
                continue
            for i in ready:
                job, res = pending.pop(i)
                try:
                    msg = res.get()
                except Exception as e:  # noqa: BLE001  (should not happen: cache_run catches)
                    msg = f"{job[0]} {job[1]}: FAILED {type(e).__name__}: {e}"
                if "FAILED" in msg or "unreadable" in msg:
                    bad.append(msg)
                k, last = k + 1, time.time()
                print(
                    f"[progress] {k}/{len(todo)} [{time.strftime('%H:%M:%S')}] {msg} ({(time.time() - t0) / 60:.1f} min)",
                    flush=True,
                )
    finally:
        pool.terminate()  # also ends workers stuck in a hung read
    prob = os.path.join(cache_dir, "problems.txt")
    if runs and os.path.exists(
        prob
    ):  # --runs (3b): the other runs' problems of the last full call stay listed
        done = {f"{j[0]} {j[1]}:" for j in todo}
        bad = [
            x
            for x in open(prob).read().splitlines()
            if x.strip() and not any(x.startswith(d) for d in done)
        ] + bad
    with open(prob + ".tmp", "w") as f:
        f.write("\n".join(bad) + "\n")
    os.replace(prob + ".tmp", prob)
    print(f"cache done: {len(bad)} runs with problems ({prob})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["index", "config", "cache"])
    ap.add_argument(
        "--cache-dir",
        default=P.CACHE or None,
        help="the photon cache directory (default CDI_CACHE)",
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="the first N runs only (tests)")
    ap.add_argument(
        "--centre",
        default=None,
        help="the beam centre file of step 2b (default <data>/beam_centre.json)",
    )
    ap.add_argument(
        "--saturation",
        type=float,
        default=None,
        help="pixels at or above this value are masked (a constant threshold; none by default)",
    )
    ap.add_argument(
        "--saturation-unit",
        default="raw",
        choices=["raw", "photon"],
        help="unit of --saturation (photon: x the provisional gain of the calibration)",
    )
    ap.add_argument(
        "--binnings", default="2", help="the binnings to store: 2 always; e.g. 2,3 (1-4)"
    )
    ap.add_argument("--runs", default="", help="cache only these runs: series:run,... (step 3b)")
    a = ap.parse_args()
    if a.step == "index":
        build_index()
    elif a.step == "config":
        build_config(a.workers)
    else:
        build_cache(
            a.workers,
            a.limit,
            a.cache_dir or P.cache_dir(),
            a.centre or P.centre_file(),
            a.saturation,
            a.saturation_unit,
            a.binnings,
            a.runs,
        )


if __name__ == "__main__":
    main()
