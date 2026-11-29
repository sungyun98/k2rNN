"""Step 6: reconstruction, metrics and embeddings of every hit in one pass, split over the GPUs.

One worker process per GPU; the runs are shared out in turn. Per hit of a processing (``--name``;
the hits and the binning of step 5):

- the background-subtracted pattern (photons - the run's template, unscaled; bins valid in both)
  -> k2rNN (``CDI_MODEL``; on GPUs with native BF16 its own BF16 autocast, else FP32 with
  ``--model-prec auto``; its Fourier transforms in FP32 either way) -> the reconstruction x
  (64 x 64);
- placements: k2rNN's own and the min-cut one (`workbench.lib.realspace.mincut_roll`: the window
  edges on the emptiest row and column); both are fitted against the raw counts with the template
  as a known background, ``lambda = eta * K_sigma (*) |FT[x]|^2 + template``
  (`workbench.lib.quality.FitQuality`, FP32); the placement with the lower fitted <D>q is kept
  for the metrics and the saved reconstruction, with its <RF>q and fitted coherence length sigma;
- empty: all-zero outputs (flagged; not embedded);
- the pattern embedding: the features of k2rNN's VFM backbone on the pattern (its projected stage
  features with the statistics embedding, 4 stages x 32 x 32 positions x C channels), per stage
  the mean and the standard deviation over the positions (8 C values: 3072 for k2rNN), captured
  by a forward hook during the reconstruction;
- the real-space embedding: the min-cut image (clamped, / max, 224 px RGB) -> the vision encoder
  of the VLM alone (``CDI_ENCODER_PATH``, e.g. the Qwen3.5-9B encoder extracted by
  ``python -m workbench.lib.vlm get-encoder``; in FP32 by default, as for the paper:
  ``--vision-prec``), the token mean and std. Without a vision encoder (``CDI_ENCODER=off``, or none
  found, or no ``transformers``; `workbench.lib.vlm`) the pattern embedding is stored
  in its place (zeros for empty hits), so that the grouping (step 7) and the recommendations use
  it; ``recon_summary.json`` records which (``"realspace_embedding"``);
- no excess photons: the hit's raw counts minus its run's template, summed over the valid bins,
  at most ``--excess-sigma`` x sqrt(template total) -> ``no_excess`` = 1: a non-hit (its fit has
  scale 0, so <D>q and <RF>q describe the template only); grouped apart in step 7 (group -2,
  excluded by default);
- outliers (information only): log <D>q above median + 3 MAD within its photon decile, or log
  <RF>q above median + 3 MAD over all hits.

-> ``<processing>/``: ``quality.csv`` (series, run, shot, placement, roll_y, roll_x,
photons_thr0p5, dq_fit (<D>q), rq_fit (<RF>q), sigma_fit, empty, outlier, excess_photons,
no_excess, template_photons), ``recon.npy`` (the kept placement), ``view.npy`` (the min-cut
placement), ``emb_realspace.npy``, ``emb_pattern.npy``, ``recon_summary.json``; all float32.

``--add``: only the runs whose step-5 result is new or changed (step 5 stamps every run it
computes; the stamps used are kept in recon_summary.json); the other runs' rows and arrays are kept
as they were (the same values a full call gives), the runs no longer among the hits are dropped;
the outlier flags (over all hits) and the photons of step 4 are taken again for all, and a changed
``--excess-sigma`` is applied to the kept rows from their excess and template photons. A change of
the real-space embedding (vision encoder on / off) reconstructs every run.

Environment: ``CDI_MODEL`` (the k2rNN checkpoint, default ``pretrained/k2rnn.pt`` of this
repository), ``CDI_ENCODER``, ``CDI_ENCODER_PATH`` (`workbench.lib.vlm`) and the data locations
(`workbench.lib.paths`).

Usage::

    python -B -m workbench.steps.reconstruct --name main [--add]
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import time

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py  # noqa: E402
import numpy as np  # noqa: E402

from workbench import Versions  # noqa: E402
from workbench.lib import paths as P  # noqa: E402
from workbench.lib import vlm as V  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = os.environ.get("CDI_MODEL") or os.path.join(REPO, "pretrained", "k2rnn.pt")
VISION = V.EncoderName()  # the vision encoder that makes the real-space embedding (if any)
QCOLS = [
    "series",
    "run",
    "shot",
    "placement",
    "roll_y",
    "roll_x",
    "photons_thr0p5",
    "dq_fit",
    "rq_fit",
    "sigma_fit",
    "empty",
    "outlier",
    "excess_photons",
    "no_excess",
    "template_photons",
]


def rq_bg(out, k, m, bg, sigma, dtype=None):
    """<RF>q of raw counts against ``eta * K_sigma (*) |FT[x]|^2 + bg``.

    The pixels with an expected count of at least 3 photons (leave-one-out estimate) in 8-bin
    shells; see `workbench.lib.quality.RFactorBackground`.

    Parameters
    ----------
    out : torch.Tensor
        Reconstructions ``(N, 1, 64, 64)``.
    k : torch.Tensor
        Raw counts ``(N, 1, 512, 512)``.
    m : torch.Tensor
        Valid bins ``(N, 1, 512, 512)``.
    bg : torch.Tensor or None
        Known background (the run's template).
    sigma : torch.Tensor
        Coherence lengths ``(N,)``.
    dtype : torch.dtype or None
        Precision (default float64).

    Returns
    -------
    torch.Tensor
        ``(N,)``.
    """
    from workbench.lib.quality import RFactorBackground

    return RFactorBackground(out, k, m, bg, sigma, dtype)


def outliers(dq, rq, ph):
    """Flag log <D>q above median + 3 MAD in its photon decile, or log <RF>q above it over all."""
    flag = np.zeros(len(dq), bool)
    ld, lr = np.log(np.clip(dq, 1e-6, None)), np.log(np.clip(rq, 1e-6, None))
    edges = np.quantile(ph, np.linspace(0, 1, 11))
    for i in range(10):
        s = (ph >= edges[i]) & (ph <= edges[i + 1]) & np.isfinite(ld)
        if s.sum() >= 10:
            med = np.median(ld[s])
            flag[s] |= ld[s] > med + 3 * 1.4826 * np.median(np.abs(ld[s] - med))
    g = np.isfinite(lr)
    if g.any():
        med = np.median(lr[g])
        flag[g] |= lr[g] > med + 3 * 1.4826 * np.median(np.abs(lr[g] - med))
    return flag


def VisionEncoder(dev, dtype):
    """The vision encoder (`workbench.lib.vlm.VisionEncoder` on ``CDI_ENCODER_PATH``)."""
    return V.VisionEncoder(dev, dtype)


def LoadK2rNN(device: str = "cuda", prec: str = "auto"):
    """Load k2rNN from ``CDI_MODEL``.

    Parameters
    ----------
    device : str
        Torch device.
    prec : str
        ``"auto"`` / ``"bf16"``: the model's own BF16 autocast on CUDA; ``"fp32"``: autocast off
        in this process (for GPUs without native BF16).

    Returns
    -------
    k2rnn.K2rNN
        The model in evaluation mode.
    """
    import torch

    from k2rnn import LoadModel

    if not os.path.exists(MODEL):
        raise SystemExit(f"k2rNN checkpoint not found: {MODEL} (CDI_MODEL)")
    # the FP32 parts in full FP32 (no TF32), as for the values in the paper
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return LoadModel(MODEL, device).SetPrecision(prec != "fp32")


def PatternEmbeddingHook(model, store: list):
    """Register the forward hook that captures k2rNN's pattern embedding.

    The VFM backbone (``model.backbone``) returns its projected stage features with the
    statistics embedding, ``(N, 4 C, 32, 32)``; per stage the mean and the standard deviation
    over the 32 x 32 positions are appended to ``store`` as one ``(N, 8 C)`` float32 tensor
    (stage 1 mean, stage 1 std, stage 2 mean, ...).

    Returns
    -------
    torch.utils.hooks.RemovableHandle
        The hook's handle.
    """
    import torch

    stages = 4

    def hook(_module, _inputs, out):
        b, c = out.shape[0], out.shape[1] // stages
        t = out.float().reshape(b, stages, c, -1)
        store.append(
            torch.cat([torch.cat([t[:, s].mean(-1), t[:, s].std(-1)], 1) for s in range(stages)], 1)
        )

    return model.backbone.register_forward_hook(hook)


def worker(rank: int, ngpu: int, a, runs: list, hits: dict, tmp: str) -> None:
    import torch

    torch.cuda.set_device(rank)
    from workbench.lib.gpu import resolve
    from workbench.lib.quality import FitQuality
    from workbench.lib.realspace import mincut_shift
    from workbench.steps.cache_io import read_shots

    a.model_prec = resolve(a.model_prec, "model", rank)
    a.vision_prec = resolve(a.vision_prec, "vision", rank) if a.use_vlm else "none"
    print(
        f"GPU {rank} ({torch.cuda.get_device_name(rank)}): k2rNN {a.model_prec}, "
        f"vision encoder {a.vision_prec}",
        flush=True,
    )
    model = LoadK2rNN("cuda", a.model_prec)
    pat = []
    PatternEmbeddingHook(model, pat)
    pdim = 2 * 4 * model.config.vfm_channels
    if a.use_vlm:
        vdt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.vision_prec]
        enc = VisionEncoder("cuda", vdt)
        edim = enc.dim
    else:
        enc, edim = None, pdim
    gain = P.gain()
    rows, best, view, emb, pemb, t0 = [], [], [], [], [], time.time()
    T = collections.Counter()
    # (key, sub, raw, ok, template), filled across runs so that every batch has the same size
    # (a new batch size costs a warm-up of the model)
    buf = []

    def tick(k, t):
        torch.cuda.synchronize()
        T[k] += time.time() - t
        return time.time()

    def process(items):
        tt = time.time()
        nb = len(items)
        pad = a.batch - nb  # only the very last batch is padded (zeros, dropped)
        sub = np.stack([x[1] for x in items] + [np.zeros_like(items[0][1])] * pad)
        okm = np.stack([x[3] for x in items] + [np.zeros_like(items[0][3])] * pad)
        xs, ms = torch.from_numpy(sub)[:, None].cuda(), torch.from_numpy(okm)[:, None].cuda()
        pat.clear()
        with torch.no_grad():
            o = model(xs, ms).float()[:nb]
        pe = pat[0][:nb].cpu().numpy()
        ms = ms[:nb]
        tt = tick("model", tt)
        sh = mincut_shift(o[:, 0].clamp(min=0).cpu().numpy())
        om = torch.stack(
            [torch.roll(oo, (int(y), int(x)), (-2, -1)) for oo, (y, x) in zip(o, sh, strict=True)]
        )
        kr = torch.from_numpy(np.stack([x[2] for x in items]))[:, None].cuda()
        bg = torch.from_numpy(np.stack([np.nan_to_num(x[4]) for x in items]))[:, None].cuda()
        tt = tick("shift", tt)
        fa = FitQuality(o, kr, ms, bg)
        fb = FitQuality(om, kr, ms, bg)  # the min-cut placement (equal where nothing was split)
        da, db = fa["d_q"].cpu().numpy(), fb["d_q"].cpu().numpy()
        use_m = np.isfinite(db) & (~np.isfinite(da) | (db < da))
        um = torch.from_numpy(use_m).cuda()
        keep = torch.where(um.view(-1, 1, 1, 1), om, o)
        sig = torch.where(um, fb["sigma"], fa["sigma"]).cpu().numpy()
        dq = np.where(use_m, db, da)
        rq = torch.where(um, fb["rf_q"], fa["rf_q"]).cpu().numpy()
        tt = tick("fit", tt)
        empty = (o.flatten(1).amax(1) <= 0).cpu().numpy()
        v = om[:, 0].clamp(min=0).cpu().numpy()
        e = np.zeros((nb, edim), np.float32)
        if (~empty).any():
            if enc is not None:  # the image only (the encoder is nearly twin-invariant)
                x = v[~empty] / v[~empty].reshape((~empty).sum(), -1).max(1)[:, None, None]
                e[~empty] = enc(x)
            else:  # no vision encoder: k2rNN's pattern embedding in its place
                e[~empty] = pe[~empty]
        tt = tick("embed", tt)
        for j, it in enumerate(items):
            okj = it[3]
            tsum = float(np.nan_to_num(it[4])[okj].sum(dtype=np.float64))
            exc = float(it[2][okj].sum(dtype=np.float64)) - tsum  # photons above the template
            rows.append(
                [
                    *it[0],
                    "mincut" if use_m[j] else "model",
                    int(sh[j, 0]) if use_m[j] else 0,
                    int(sh[j, 1]) if use_m[j] else 0,
                    0.0,
                    float(dq[j]),
                    float(rq[j]),
                    float(sig[j]),
                    int(empty[j]),
                    exc,
                    int(exc <= a.excess_sigma * np.sqrt(max(tsum, 0.0))),
                    tsum,
                ]
            )
        best.append(keep[:, 0].cpu().numpy().astype(np.float32))
        view.append(om[:, 0].cpu().numpy().astype(np.float32))
        emb.append(e)
        pemb.append(pe)
        tick("store", tt)

    mine = runs[rank::ngpu]

    def load(run):  # read ahead in a thread while the GPU works on the previous batches
        s, r = run
        img, mask, meta = read_shots(P.cache_file(s, r, a.cache), gain, a.binning, hits[(s, r)])
        with h5py.File(os.path.join(P.processing_dir(a.name), "templates.h5"), "r") as tf:
            t = tf[f"{s}_{int(r):05d}"][()]
        ok = mask & np.isfinite(t)[None]
        return [
            (
                (s, r, str(meta[k][2])),
                np.where(ok[k], img[k] - np.nan_to_num(t), 0.0).astype(np.float32),
                np.where(ok[k], img[k], 0.0).astype(np.float32),
                ok[k],
                t,
            )
            for k in range(len(meta))
        ]

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(a.readers) as ex:
        futs = [ex.submit(load, run) for run in mine[: a.readers + 1]]
        nxt = len(futs)
        for n_run in range(1, len(mine) + 1):
            tt = time.time()
            buf += futs[n_run - 1].result()  # waiting here = reading not hidden
            if nxt < len(mine):
                futs.append(ex.submit(load, mine[nxt]))
                nxt += 1
            futs[n_run - 1] = None
            tick("read_wait", tt)
            while len(buf) >= a.batch:
                process(buf[: a.batch])
                buf = buf[a.batch :]
            if n_run % 5 == 0 or n_run == len(mine):
                print(f"GPU {rank} [progress] {n_run}/{len(mine)}", flush=True)
            if n_run % 50 == 0:
                print(
                    f"[{time.strftime('%H:%M:%S')}] GPU {rank}: {n_run}/{len(mine)} runs, "
                    f"{len(rows)} hits ({time.time() - t0:.0f} s)",
                    flush=True,
                )
        if buf:
            process(buf)
    if not best:  # no readable hit in this worker's runs: empty parts
        best = [np.zeros((0, 64, 64), np.float32)]
        view = [np.zeros((0, 64, 64), np.float32)]
        emb, pemb = [np.zeros((0, edim), np.float32)], [np.zeros((0, pdim), np.float32)]
    np.savez(
        f"{tmp}_{rank}.npz",
        best=np.concatenate(best),
        view=np.concatenate(view),
        emb=np.concatenate(emb),
        pemb=np.concatenate(pemb),
    )
    with open(f"{tmp}_{rank}.json", "w") as f:
        json.dump(rows, f)
    per = ", ".join(f"{k} {v / max(len(rows), 1):.4f}" for k, v in T.items())
    print(
        f"GPU {rank}: {len(rows)} hits in {time.time() - t0:.0f} s; per hit (s): {per}", flush=True
    )


def gpu_count() -> int:
    """The visible GPUs, without initializing CUDA in this process (the workers are forked)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        return len([x for x in vis.split(",") if x.strip() != ""])
    import subprocess

    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    return len(out.strip().splitlines())


def start_workers(ngpu, args) -> None:
    """Start one worker per GPU and wait for them.

    The heavy modules are imported once here and the workers forked (a spawned worker imports
    torch, transformers and the model code again); spawned instead if CUDA was initialized here
    already (forking would be unsafe).
    """
    import multiprocessing

    import torch

    import k2rnn  # noqa: F401
    from workbench.lib import quality, realspace  # noqa: F401
    from workbench.steps import cache_io  # noqa: F401

    if args[0].use_vlm:
        import transformers  # noqa: F401
        from safetensors import safe_open  # noqa: F401
        from transformers import AutoConfig, AutoModel, AutoProcessor  # noqa: F401

    ctx = multiprocessing.get_context("spawn" if torch.cuda.is_initialized() else "fork")
    procs = [ctx.Process(target=worker, args=(k, ngpu, *args)) for k in range(ngpu)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    bad = [k for k, pr in enumerate(procs) if pr.exitcode != 0]
    if bad:
        raise SystemExit(f"GPU worker(s) {bad} failed (see above)")


def previous(out: str, cur: dict, hits: dict, excess_sigma: float, embedding: str | None = None):
    """``--add``: the earlier rows (as worker rows) and arrays per run that can be kept.

    A run is kept with the same step-5 stamp and the same hits; with a changed excess threshold
    only if its template photons are known; and only if the earlier real-space embedding is of
    the same kind (``embedding``: ``"vlm"`` or ``"k2rnn_pattern"``; None: not checked).
    """
    need = (
        "quality.csv",
        "recon.npy",
        "view.npy",
        "emb_realspace.npy",
        "emb_pattern.npy",
        "recon_summary.json",
    )
    if not all(os.path.exists(f"{out}/{f}") for f in need):
        raise SystemExit("--add: no earlier result in this processing (run step 6 in full first)")
    with open(f"{out}/quality.csv") as f:
        q = list(csv.DictReader(f))
    with open(f"{out}/recon_summary.json") as f:
        sm = json.load(f)
    if embedding is not None and sm.get("realspace_embedding", "vlm") != embedding:
        print(
            "--add: the real-space embedding changed (encoder on / off): every run again",
            flush=True,
        )
        return {}
    stamps = sm.get("run_stamps") or {f"{r['series']}:{r['run']}": "" for r in q}
    resig = float(sm.get("excess_sigma", 0.0)) != excess_sigma
    by = collections.defaultdict(list)
    for i, r in enumerate(q):
        by[(r["series"], r["run"])].append(i)
    keep = {}
    for run, idx in by.items():
        k = f"{run[0]}:{run[1]}"
        known_tp = all(np.isfinite(float(q[i].get("template_photons", "nan"))) for i in idx)
        if (
            run in hits
            and stamps.get(k) == cur.get(k, "")
            and {q[i]["shot"] for i in idx} == hits[run]
            and len(idx) == len(hits[run])
            and not (resig and not known_tp)
        ):
            keep[run] = idx
    rows = {}
    for run, idx in keep.items():
        rr = []
        for i in idx:
            r = q[i]
            tp = float(r["template_photons"]) if "template_photons" in r else float("nan")
            ex = float(r["excess_photons"])
            ne = int(ex <= excess_sigma * np.sqrt(max(tp, 0.0))) if resig else int(r["no_excess"])
            rr.append(
                [
                    r["series"],
                    r["run"],
                    r["shot"],
                    r["placement"],
                    int(r["roll_y"]),
                    int(r["roll_x"]),
                    0.0,
                    float(r["dq_fit"]),
                    float(r["rq_fit"]),
                    float(r["sigma_fit"]),
                    int(r["empty"]),
                    ex,
                    ne,
                    tp,
                ]
            )
        rows[run] = (rr, np.array(idx))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Step 6: reconstruct the hits with k2rNN.")
    ap.add_argument("--name", default="main", help="the processing name: <data>/processing/<name>")
    ap.add_argument("--cache", default=None, help="the photon cache directory (default CDI_CACHE)")
    ap.add_argument(
        "--model-prec",
        default="auto",
        choices=["auto", "fp32", "bf16"],
        help="auto: k2rNN's BF16 autocast on native-BF16 GPUs (compute capability >= 8), else FP32",
    )
    ap.add_argument(
        "--vision-prec",
        default="fp32",
        choices=["fp32", "auto", "bf16", "fp16"],
        help="the vision encoder (the real-space embedding); fp32: as for the paper; auto: BF16 on "
        "native-BF16 GPUs, else FP32 (faster; the embeddings and so the grouping can differ slightly); "
        "fp16: tests",
    )
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--readers", type=int, default=2, help="read-ahead threads per GPU worker")
    ap.add_argument(
        "--excess-sigma",
        type=float,
        default=0.0,
        help="no excess when raw - template <= this x sqrt(template total) over the valid bins",
    )
    ap.add_argument("--limit", type=int, default=None, help="only this many runs, evenly spread")
    ap.add_argument(
        "--merge-only",
        action="store_true",
        help="only merge the worker parts (after a failed merge)",
    )
    ap.add_argument(
        "--add", action="store_true", help="only the runs new or changed in step 5; the others kept"
    )
    a = ap.parse_args()
    a.cache = a.cache or P.cache_dir()
    a.use_vlm, why = V.EncoderStatus()
    kind = "vlm" if a.use_vlm else "k2rnn_pattern"
    if not a.use_vlm:
        print(
            f"vision encoder not used ({why}): the k2rNN pattern embedding is stored as the "
            "real-space embedding (emb_realspace.npy) for the grouping and the recommendations",
            flush=True,
        )
    out = P.processing_dir(a.name)
    with open(f"{out}/hits_summary.json") as f:
        hs = json.load(f)
    a.binning = int(hs["summary"].get("binning", 2))  # step 5's binning
    cur = {k: m.get("updated", "") for k, m in hs["runs"].items()}  # step 5's stamp of every run
    hits = collections.defaultdict(set)
    with open(f"{out}/shots.csv") as f:
        for r in csv.DictReader(f):
            if r["hit"] == "1":
                hits[(r["series"], r["run"])].add(r["shot"])
    runs = sorted(hits)
    if a.limit:
        runs = [runs[i] for i in np.linspace(0, len(runs) - 1, a.limit).astype(int)]
    old = previous(out, cur, hits, a.excess_sigma, kind) if a.add else {}
    old = {r: v for r, v in old.items() if r in set(runs)}  # (--limit: only the runs of this call)
    work = [r for r in runs if r not in old]
    if a.add:
        print(f"--add: {len(work)} runs to reconstruct, {len(old)} kept", flush=True)
    ngpu = min(gpu_count(), max(len(work), 1))
    if work and ngpu < 1:
        raise SystemExit("no GPU visible (CUDA_VISIBLE_DEVICES): nothing reconstructed")
    tmp = f"{out}/.recon_part"
    t0 = time.time()
    if work and not a.merge_only:
        start_workers(ngpu, (a, work, dict(hits), tmp))
    # merge: each part's arrays loaded once (indexing an NpzFile reloads the whole array each time)
    parts = []
    for k in range(ngpu if work else 0):
        z = np.load(f"{tmp}_{k}.npz")
        with open(f"{tmp}_{k}.json") as f:
            parts.append((json.load(f), z["best"], z["view"], z["emb"], z["pemb"]))
    if old:  # the kept runs as one more part (their rows in the order of quality.csv)
        A = {
            n: np.load(f"{out}/{n}.npy", mmap_mode="r")
            for n in ("recon", "view", "emb_realspace", "emb_pattern")
        }
        ix = np.concatenate([old[r][1] for r in runs if r in old])
        parts.append(
            (
                [x for r in runs if r in old for x in old[r][0]],
                np.asarray(A["recon"][ix]),
                np.asarray(A["view"][ix]),
                np.asarray(A["emb_realspace"][ix]),
                np.asarray(A["emb_pattern"][ix]),
            )
        )
    if not parts:
        raise SystemExit("no hits to reconstruct")
    npart = len(parts)
    order = {run: i for i, run in enumerate(runs)}
    flat = [
        (order[(x[0], x[1])], k, j) for k, (rs, *_) in enumerate(parts) for j, x in enumerate(rs)
    ]
    flat.sort(key=lambda t: (t[0], t[1], t[2]))  # the run order of shots.csv; shots as processed
    rows = [parts[k][0][j] for _, k, j in flat]
    sel = {k: np.array([j for _, kk, j in flat if kk == k]) for k in range(npart)}
    pos = {k: np.array([i for i, (_, kk, _) in enumerate(flat) if kk == k]) for k in range(npart)}
    best = np.zeros((len(flat), *parts[0][1].shape[1:]), parts[0][1].dtype)
    view = np.zeros_like(best)
    emb = np.zeros((len(flat), parts[0][3].shape[1]), parts[0][3].dtype)
    pemb = np.zeros((len(flat), parts[0][4].shape[1]), np.float32)
    for k in range(npart):
        if len(sel[k]):
            best[pos[k]], view[pos[k]] = parts[k][1][sel[k]], parts[k][2][sel[k]]
            emb[pos[k]], pemb[pos[k]] = parts[k][3][sel[k]], parts[k][4][sel[k]]
    parts.clear()
    with open(os.path.join(P.photon_dir(), "shots.csv")) as f:
        st = {
            (r["series"], r["run"], r["shot"]): float(r["total_intensity_ph_thr0p5"])
            for r in csv.DictReader(f)
        }
    for x in rows:  # photons above 0.5 photon (step 4; the outlier deciles)
        x[6] = st[(x[0], x[1], x[2])]
    dq = np.array([x[7] for x in rows])
    rq = np.array([x[8] for x in rows])
    ph = np.array([x[6] for x in rows])
    flag = outliers(dq, rq, ph)
    for n, v in (("recon", best), ("view", view), ("emb_realspace", emb), ("emb_pattern", pemb)):
        np.save(f"{out}/{n}.tmp.npy", v)
    with open(f"{out}/quality.csv.tmp", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(QCOLS)
        for x, fl in zip(rows, flag, strict=True):
            w.writerow(
                [
                    *x[:7],
                    f"{x[7]:.5g}",
                    f"{x[8]:.5g}",
                    f"{x[9]:.4g}",
                    x[10],
                    int(fl),
                    f"{x[11]:.6g}",
                    x[12],
                    f"{x[13]:.6g}",
                ]
            )
    for n in ("recon", "view", "emb_realspace", "emb_pattern"):  # arrays first, quality.csv last
        os.replace(f"{out}/{n}.tmp.npy", f"{out}/{n}.npy")
    os.replace(f"{out}/quality.csv.tmp", f"{out}/quality.csv")
    summ = {
        "hits": len(rows),
        "runs": len(runs),
        "gpus": ngpu,
        "cache": a.cache,
        "binning": a.binning,
        "model": os.path.basename(MODEL),
        "model_prec": a.model_prec,
        "vision_prec": a.vision_prec if a.use_vlm else None,
        "vision_encoder": VISION if a.use_vlm else None,
        "realspace_embedding": kind,
        "versions": Versions(),
        "mincut_kept": int(sum(x[3] == "mincut" for x in rows)),
        "empty": int(sum(x[10] for x in rows)),
        "outliers": int(flag.sum()),
        "no_excess": int(sum(x[12] for x in rows)),
        "excess_sigma": a.excess_sigma,
        "dq_fit_median": float(np.nanmedian(dq)),
        "rq_fit_median": float(np.nanmedian(rq)),
        "minutes": (time.time() - t0) / 60,
        "mode": "add" if a.add else "full",
        "runs_reconstructed": len(work),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_stamps": cur,  # every run of step 5 with its stamp, also those without hits
    }
    with open(f"{out}/recon_summary.json.tmp", "w") as f:
        json.dump(summ, f, indent=1)
    os.replace(f"{out}/recon_summary.json.tmp", f"{out}/recon_summary.json")
    for k in range(ngpu if work else 0):
        os.remove(f"{tmp}_{k}.json")
        os.remove(f"{tmp}_{k}.npz")
    print(json.dumps({k: v for k, v in summ.items() if k != "run_stamps"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
