"""Other binnings of a hit for the Refine tab: the hit's 512 x 512 pattern at binning b, its run's template at b
from the same white-background pool as step 5, and the model's reconstruction at b (a new trial).

- The pool: the run's final pool of step 5 (its shot keys; ``pool_keys`` in templates.h5). For an earlier
  processing it is derived again: the step-5 rounds on the run's final window (its runs as stored, their usable shots
  at the processing's binning, the global threshold and dark level of step 5); the template from that pool is checked
  against the stored one.
- The shots at b: from the photon cache if it holds binning b, else from the raw files exactly as step 3a would cache
  them (the run's module offsets, bad-value cut and saturation threshold from its cache file; the crop around the beam
  centre for b; int32 at 1/128 raw; photons with the gain of step 4); raw reads in worker processes.
- The template at b: the pool's scale-weighted mean with Poisson single-value rejection, regularized with c0 from the
  data (background_gpu.Window, as step 5), the pool fixed.
Caches (the processing's refine directory): binnings/b<b>/<series>_<run>.npz (the run's template at b and its pool) and
per hit <hit>/bin<b>.npz (the hit's counts, valid bins, the model's output); each with the stamps of what it was made
from, made again when those change.
"""

import json
import os

import numpy as np

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
SCALE = 128  # the cache's fixed point (index_cache.SCALE)


def _binned(z, fin, crop, b):
    """(bin sums, valid-pixel counts) of the w x w crop (r0, c0, w) binned b x b (index_cache._binned)."""
    r0, c0, w = crop
    H, W = z.shape
    zz, ff = np.zeros((w, w)), np.zeros((w, w), bool)
    rr0, cc0, rr1, cc1 = max(r0, 0), max(c0, 0), min(r0 + w, H), min(c0 + w, W)
    if rr1 > rr0 and cc1 > cc0:
        zz[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = z[rr0:rr1, cc0:cc1]
        ff[rr0 - r0 : rr1 - r0, cc0 - c0 : cc1 - c0] = fin[rr0:rr1, cc0:cc1]
    n = w // b
    return zz.reshape(n, b, n, b).sum((1, 3)), ff.reshape(n, b, n, b).sum((1, 3)).astype(np.uint8)


def raw_shots(job):
    """Worker: the shots (position, key) of one run read from the raw files and binned b x b around the beam centre as
    step 3a caches them -> (photons (n, 512, 512) float32, valid (n, 512, 512) bool)."""
    import h5py

    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    from workbench.lib import paths as P

    det, raw, series, run, items, offset, cut, sat, centre, b, gain = job
    if os.path.abspath(P.DETECTOR) != os.path.abspath(det):
        P.DETECTOR, P._DET = det, None
    P.RAW = raw
    D = P.detector()
    from workbench.steps.cache_io import module_map

    d = D.run_dir(raw, series, int(run))
    if d is None:
        raise FileNotFoundError(f"no raw run directory for {series} run {run}")
    crop = tuple(D.crop_for_centre(centre[0], centre[1], w=512 * b, binning=b))
    mmap = module_map(b, crop)
    off_bin = np.where(
        mmap >= 0, np.nan_to_num(offset)[np.clip(mmap, 0, len(offset) - 1)], 0.0
    ).astype(np.float32)
    lim = (2**31 - 1) / SCALE
    mv = D.module_valid()
    by_pos = {}
    for i, (pos, key) in enumerate(items):
        by_pos.setdefault(pos, []).append((i, key))
    out = [None] * len(items)
    for pos, ks in by_pos.items():
        files = [h5py.File(D.chip_file(d, c, pos), "r") for c in D.CHIPS]
        try:
            for i, key in ks:
                mods = D.read_shot(files, key)
                valid = mv & (mods != D.DAQ_FLAG) & np.isfinite(mods)
                keep = valid.copy()
                for m in range(len(offset)):
                    if np.isfinite(offset[m]):
                        keep[m] &= mods[m] - offset[m] >= -cut
                if sat is not None:
                    keep &= mods < sat
                frame = D.assemble(np.where(keep, mods, D.DAQ_FLAG))
                fin = np.isfinite(frame)
                v, cnt = _binned(np.where(fin, frame, 0.0).astype(np.float64), fin, crop, b)
                v = (
                    np.round(np.clip(v, -lim, lim) * SCALE).astype(np.int32).astype(np.float64)
                    / SCALE
                )  # as cached
                mask = (cnt == b * b) & (mmap >= 0)
                out[i] = (
                    np.where(mask, (v - b * b * off_bin) / gain, 0.0).astype(np.float32),
                    mask,
                )
        finally:
            for f in files:
                f.close()
    imgs, masks = zip(*out)
    return np.stack(imgs), np.stack(masks)


def run_meta(path):
    """The cache file's per-run calibration: module offsets, bad-value cut, saturation threshold, beam centre, shots."""
    import h5py

    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    with h5py.File(path, "r") as f:
        cfg = json.loads(f.attrs["config"])
        return {"offset": np.asarray(f.attrs["module_offset"], float), "cut": float(f.attrs["cut"]),
                "sat": cfg.get("saturation_raw"), "centre": [float(x) for x in f.attrs["beam_centre"]],
                "shot": [int(x) for x in f["shot"][()]], "position": [x.decode() for x in f["position"][()]],
                "key": [x.decode() for x in f["key"][()]], "ok": f["ok"][()].astype(bool),
                "binnings": sorted(b for b in (1, 2, 3, 4) if ("crop2" if b == 2 else f"crop{b}") in f)}  # fmt: skip


def shots_at(ctx, series, run, shots, b, workers=8):
    """{shot: (photons, valid)} of a run's shots at binning b: from the cache if it holds b, else from the raw files
    (in ``workers`` processes, the shots split among them)."""
    from workbench.steps.cache_io import read_shots

    path = ctx["cache_file"](series, run)
    m = run_meta(path)
    shots = [int(s) for s in shots]
    if b in m["binnings"]:
        img, mask, meta = read_shots(path, ctx["gain"], b, {str(s) for s in shots})
        return {int(x[2]): (img[i], mask[i]) for i, x in enumerate(meta)}, "cache"
    idx = {s: i for i, s in enumerate(m["shot"])}
    items = [(m["position"][idx[s]], m["key"][idx[s]]) for s in shots]
    n = max(1, min(workers, len(items)))
    parts = [list(range(len(items)))[k::n] for k in range(n)]
    jobs = [(ctx["detector"], ctx["raw"], series, run, [items[i] for i in p], m["offset"], m["cut"], m["sat"], m["centre"],
             b, ctx["gain"]) for p in parts if p]  # fmt: skip
    out = {}
    if len(jobs) == 1:
        res = [raw_shots(jobs[0])]
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(raw_shots, jobs))
    for p, (img, mask) in zip([p for p in parts if p], res):
        for j, i in enumerate(p):
            out[shots[i]] = (img[j], mask[j])
    return out, "raw"


def ring_at(centre, b):
    """The step-5 ring map for binning b (the beam centre in bins of the crop for b)."""
    from workbench.lib import paths as P
    from workbench.steps.hits import ring_map

    r0, c0, _ = P.detector().crop_for_centre(centre[0], centre[1], w=512 * b, binning=b)
    return ring_map(((centre[0] - r0 - (b - 1) / 2) / b, (centre[1] - c0 - (b - 1) / 2) / b))


def derive_pool(ctx, series, run, dev):
    """The final white-background pool of a run's window in step 5 ([(series, run, shot)]) and a check: the template from
    it against the stored one (relative max difference) and its size against the stored pool size."""
    import h5py
    import torch

    from workbench.lib.background_gpu import Window

    name = f"{series}_{int(run):05d}"
    with h5py.File(os.path.join(ctx["pd"], "templates.h5"), "r") as f:
        ds = f[name]
        a, fa = dict(ds.attrs), dict(f.attrs)
        t_stored = ds[()]
    # step 5 keeps them: {"series:run": [shots]} (or a list ["series:run:shot"])
    if "pool_keys" in a:
        pk = json.loads(a["pool_keys"])
        keys = ([tuple(k.rsplit(":", 2)) for k in pk] if isinstance(pk, list)
                else [(*r.rsplit(":", 1), str(sh)) for r, shots in pk.items() for sh in shots])  # fmt: skip
        return keys, {"source": "stored", "pool": len(keys), "pool_stored": int(a.get("pool", -1))}
    hs = json.load(open(os.path.join(ctx["pd"], "hits_summary.json")))
    b0 = int(hs["summary"].get("binning", 2))
    theta, start = float(fa["theta"]), float(fa["start"])
    c0mode = fa["c0"] if str(fa["c0"]) == "data" else float(fa["c0"])
    dark_thr = hs["summary"].get("dark_threshold")
    ph = ctx["photon_shots"]()
    if dark_thr is None:
        dark_thr = 0.01 * float(np.percentile(list(ph.values()), 90))
    t_first = ctx["t_first"]()
    me = (series, str(run))
    wruns = [tuple(x.rsplit(":", 1)) for x in json.loads(a["window_runs"])]
    wruns.sort(
        key=lambda r: abs(t_first.get(r, np.inf) - t_first.get(me, np.inf))
    )  # as Data.window
    from workbench.steps.cache_io import read_shots

    imgs, masks, keys = [], [], []
    for s, r in wruns:
        img, mask, meta = read_shots(ctx["cache_file"](s, r), ctx["gain"], b0)
        use = [
            i
            for i, x in enumerate(meta)
            if ph.get((x[0], str(x[1]), str(x[2])), np.inf) >= dark_thr
        ]
        imgs.append(img[use].astype(np.float32))
        masks.append(mask[use])
        keys += [(meta[i][0], str(meta[i][1]), str(meta[i][2])) for i in use]
    wi, wm = np.concatenate(imgs), np.concatenate(masks)
    first = min(
        t_first, key=t_first.get
    )  # step 5's ring map: the beam centre of the first run in time (data.first)
    w = Window(
        wi, wm, ring_at(run_meta(ctx["cache_file"](*first))["centre"], b0), device=dev, c0=c0mode
    )
    tot = np.array([wi[i][wm[i]].sum() for i in range(len(wi))])
    pool = tot <= np.percentile(tot, 100 * start)
    d = None
    for rounds in range(1, 6):  # hits.run_window's rounds with the global threshold
        if pool.sum() < 20:
            base = d if rounds > 1 else tot
            pool = np.zeros(len(wi), bool)
            pool[np.argsort(np.where(np.isfinite(base), base, np.inf))[:20]] = True
        t, d, c0 = w.stats(pool)
        new = np.isfinite(d) & (d <= theta)
        jac = (new & pool).sum() / max((new | pool).sum(), 1)
        pool = new
        if jac >= 0.98:
            break
    if pool.sum() < 20:
        pool = np.zeros(len(wi), bool)
        pool[np.argsort(np.where(np.isfinite(d), d, np.inf))[:20]] = True
    t, _, _ = w.stats(pool)
    t = t.cpu().numpy()
    fin = np.isfinite(t) & np.isfinite(t_stored)
    rel = (
        float(np.abs(t[fin] - t_stored[fin]).max() / max(np.abs(t_stored[fin]).max(), 1e-12))
        if fin.any()
        else np.nan
    )
    del w
    torch.cuda.empty_cache()
    return [k for k, p in zip(keys, pool) if p], {"source": "derived", "template_rel_diff": rel, "pool": int(pool.sum()),
                                                   "pool_stored": int(a.get("pool", -1)),
                                                   "same_nan": bool((np.isfinite(t) == np.isfinite(t_stored)).all())}  # fmt: skip


def template_at(ctx, series, run, b, dev, progress=None):
    """The run's template at binning b from its step-5 pool (cached in binnings/b<b>/), with how it was made."""
    import torch

    from workbench.lib.background_gpu import Window

    stamp = ctx["run_stamp"](series, run)
    f = os.path.join(ctx["refine_dir"], "binnings", f"b{b}", f"{series}_{int(run):05d}.npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=False)
        if str(z["stamp"]) == stamp:
            return z["template"], json.loads(str(z["info"]))
    progress and progress("the run's white-background pool (step 5)")
    pool, info = derive_pool(ctx, series, run, dev)
    if not pool:  # step 5 found no background here: no template (nothing subtracted), as in step 6
        one = int(run_meta(ctx["cache_file"](series, run))["shot"][0])
        sh, how = shots_at(ctx, series, run, [one], b, ctx["workers"])
        t = np.zeros_like(sh[one][0], dtype=np.float32)
        info = {**info, "pool": 0, "no_template": True, "shots_from": [how], "binning": b}
        os.makedirs(os.path.dirname(f), exist_ok=True)
        np.savez(f + ".tmp.npz", template=t, stamp=stamp, info=json.dumps(info))
        os.replace(f + ".tmp.npz", f)
        return t, info
    by_run = {}
    for s, r, sh in pool:
        by_run.setdefault((s, r), []).append(int(sh))
    imgs, masks, src = [], [], set()
    for i, ((s, r), shots) in enumerate(by_run.items()):
        progress and progress(
            f"the pool's {sum(len(v) for v in by_run.values())} shots at binning {b} ({i + 1} / {len(by_run)} runs)"
        )
        sh, how = shots_at(ctx, s, r, shots, b, ctx["workers"])
        src.add(how)
        imgs += [sh[x][0] for x in shots]
        masks += [sh[x][1] for x in shots]
    centre = run_meta(ctx["cache_file"](series, run))["centre"]
    w = Window(np.stack(imgs), np.stack(masks), ring_at(centre, b), device=dev, c0=ctx["c0mode"])
    t, _, c0 = w.stats(np.ones(len(imgs), bool), loo=False)
    t = t.cpu().numpy().astype(np.float32)
    del w
    torch.cuda.empty_cache()
    info = {**info, "pool": len(imgs), "c0": float(c0), "shots_from": sorted(src), "binning": b}
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f + ".tmp.npz", template=t, stamp=stamp, info=json.dumps(info))
    os.replace(f + ".tmp.npz", f)
    return t, info


def place_like(o, ref):
    """The model's (periodic) 64 x 64 output in the min-cut placement (as step 6), as itself or its twin (o(-r), the same |F|, min-cut placed too), whichever overlaps the reference image of the same
    hit (this binning's model output) more -> (image, twin)."""
    from workbench.lib.realspace import mincut_roll

    r = np.clip(ref, 0, None)
    best = None
    for twin in (False, True):
        x = np.roll(o[::-1, ::-1], (1, 1), (0, 1)) if twin else o  # x(-r) on the periodic grid
        p = mincut_roll(np.asarray(x, np.float32)[None], clamp=True)[0][0]
        ov = float((np.clip(p, 0, None) * r).sum())
        if best is None or ov > best[0]:
            best = (ov, p, twin)
    return np.ascontiguousarray(best[1], np.float32), best[2]
