"""Steps 7a / 7b: k-means groups of the reconstructions, for the removal of groups and the default
exclusion.

Input (a processing ``--name``, step 6): the real-space embedding of every hit
(``emb_realspace.npy``: the VLM's vision encoder on the min-cut image, or, without a vision
encoder, k2rNN's pattern embedding) and, optionally (``--pattern-weight`` w > 0), k2rNN's pattern
embedding (``emb_pattern.npy``) with weight w: each block reduced (`features`: [L2 per hit ->]
per-feature z-score -> PCA components for at least 90 % of the variance) and scaled to unit total
variance, then weighted by sqrt(1 - w) and sqrt(w) and concatenated. Not grouped: the empty
reconstructions (group -1) and the hits without excess photons over their run template (group -2,
non-hits).

group (7a)
    k-means on the GPU; k_min = the smallest k whose largest group holds at most ``--kmin-share``
    of the hits; k in [k_min, ``--kmax``] chosen by the stability under subsampling (two random
    80 % subsets per pair, ``--pairs`` pairs, the adjusted Rand index on the shared hits; the
    smallest k within 0.01 of the most stable). Per group: size, median photons, median fitted
    <RF>q and <D>q, outlier share (step 6), and the reference singles as a check only (never
    used). Default exclusion: the groups above the largest gap of the sorted group medians of
    <RF>q, and the groups -1 and -2.
    -> ``<processing>/grouping/<grouping>/``: ``groups.csv`` (series, run, shot, group),
    ``summary.json``, ``groups.png``
condition (7b, optional)
    The same per case (fluence and delay; ``--case "<fluence>,<delay>"`` for one case, merged into
    the existing per-case files), k_max = min(``--kmax``, round(sqrt(n / 2))).
    -> ``cases_groups.csv`` (series, run, shot, fluence, delay, group), ``cases_summary.json``,
    ``cases/f<fluence>_d<delay>.png``

``<grouping>`` is ``realspace`` or ``realspace+pattern<w>`` (``_l2`` when the pattern block is
L2-normalized first).

Usage::

    python -B -m workbench.steps.grouping group --name main [--pattern-weight 0.25]
"""

import argparse
import collections
import csv
import json
import os

import numpy as np

from workbench.lib import paths as P


def grouping_name(pattern_weight=None, pattern_prep="z") -> str:
    """The grouping's name: ``realspace`` or ``realspace+pattern<w>`` (``_l2`` with L2 first)."""
    w = float(pattern_weight or 0)
    return (
        "realspace"
        if w <= 0
        else f"realspace+pattern{w:g}" + ("_l2" if pattern_prep == "l2z" else "")
    )


def prepare(r: np.ndarray) -> np.ndarray:
    """(N, 64, 64) reconstructions -> clamped, min-cut placement, max 1 (for the panels and the encoders)."""
    from workbench.lib.realspace import mincut_roll

    x = np.clip(np.asarray(r, np.float32), 0, None)
    x, _ = mincut_roll(x)
    return x / np.maximum(x.reshape(len(x), -1).max(1), 1e-12)[:, None, None]


def kmeans_gpu(Z, k, n_init=3, iters=100, seed=0):
    """k-means (k-means++ seeding and Lloyd iterations) in FP32 on the GPU.

    Parameters
    ----------
    Z : numpy.ndarray
        Features ``(N, D)``.
    k : int
        Number of groups.
    n_init : int
        Starts; the one with the lowest inertia is kept.
    iters : int
        Maximum Lloyd iterations per start.
    seed : int
        Seed of the starts.

    Returns
    -------
    numpy.ndarray
        Labels ``(N,)``. On a machine without CUDA the same algorithm runs on the CPU (other
        random numbers, so other labels).
    """
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device=dev).manual_seed(seed)
    Zt = torch.as_tensor(np.asarray(Z), device=dev, dtype=torch.float32)
    best = None
    for _ in range(n_init):
        c = Zt[torch.randint(len(Zt), (1,), generator=g, device=dev)]
        for _ in range(1, k):
            d = torch.cdist(Zt, c).min(1).values ** 2
            c = torch.cat([c, Zt[torch.multinomial(d / d.sum(), 1, generator=g)]])
        for _ in range(iters):
            lab = torch.cdist(Zt, c).argmin(1)
            new = (
                torch.zeros_like(c).index_add_(0, lab, Zt)
                / torch.bincount(lab, minlength=k).clamp(min=1)[:, None]
            )
            done = torch.allclose(new, c, atol=1e-6)
            c = new
            if done:
                break
        lab = torch.cdist(Zt, c).argmin(1)
        inertia = float(((Zt - c[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab)
    return best[1].cpu().numpy()


def choose_k_gpu(Z, k_range=(8, 32), pairs=5, seed=0, progress=False):
    """Choose k by the stability of k-means under subsampling (Ben-Hur et al., 2002).

    For every k, k-means on two random 80 % subsets, the adjusted Rand index (ARI) on the hits
    they share, averaged over ``pairs`` pairs.

    Returns
    -------
    tuple
        ``(k, {k: stability})``: the smallest k within 0.01 of the highest stability.
    """
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(seed)
    n = len(Z)
    stab = {}
    for k in range(k_range[0], k_range[1] + 1):
        v = []
        for rep in range(pairs):
            a, b = (
                rng.choice(n, int(0.8 * n), replace=False),
                rng.choice(n, int(0.8 * n), replace=False),
            )
            la, lb = np.full(n, -1), np.full(n, -1)
            la[a] = kmeans_gpu(Z[a], k, seed=rep)
            lb[b] = kmeans_gpu(Z[b], k, seed=rep + 100)
            both = (la >= 0) & (lb >= 0)
            v.append(adjusted_rand_score(la[both], lb[both]))
        stab[k] = float(np.mean(v))
        if progress:
            print(
                f"stability [progress] {k - k_range[0] + 1}/{k_range[1] - k_range[0] + 1}",
                flush=True,
            )
    top = max(stab.values())
    return min(k for k, s in stab.items() if s >= top - 0.01), stab


def features(X: np.ndarray, prep: str) -> tuple[np.ndarray, int]:
    """Embeddings -> [L2 per hit (prep "l2z")] -> per-feature z-score -> PCA components for >= 90 % of the variance
    (cap 512)."""
    from sklearn.decomposition import PCA

    X = np.asarray(X, np.float64)
    if prep == "l2z":
        X = X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)
    X = (X - X.mean(0)) / X.std(0).clip(min=1e-9)
    pca = PCA(n_components=min(512, *X.shape), random_state=0).fit(X)
    nc = min(
        int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1), pca.n_components_
    )
    return pca.transform(X)[:, :nc].astype(np.float32), nc


def fused_features(Xr, Xp, prep_r="l2z", prep_p="z", w=0.5):
    """Real-space and pattern embeddings together: each block reduced (``features``) and scaled to unit total
    variance, then weighted (pattern block weight ``w``) and concatenated."""
    Zr, nr = features(Xr, prep_r)
    Zp, npc = features(Xp, prep_p)
    Zr = Zr / np.sqrt(Zr.var(0).sum())
    Zp = Zp / np.sqrt(Zp.var(0).sum())
    return np.concatenate([np.sqrt(1 - w) * Zr, np.sqrt(w) * Zp], 1).astype(np.float32), nr + npc


def embedded(a, idx):
    """The grouping's feature space of the hits ``idx``."""
    if a.pattern_weight:
        return fused_features(a.Xr[idx], a.Xp[idx], "l2z", a.pattern_prep, a.pattern_weight)
    return features(a.Xr[idx], "l2z")


def reference_singles(keys) -> np.ndarray:
    """The hits labelled Single in a reference label file (a check only, never used to group)."""
    ref = {
        (r["series"], r["run"], r["shot"])
        for r in P.reference_rows()
        if r["label"].startswith("Single")
    }
    return np.array([k in ref for k in keys])


def load(a):
    out = P.processing_dir(a.name)
    q = list(csv.DictReader(open(f"{out}/quality.csv")))
    keys = [(r["series"], r["run"], r["shot"]) for r in q]
    a.Xr = np.load(f"{out}/emb_realspace.npy")
    a.Xp = np.load(f"{out}/emb_pattern.npy") if a.pattern_weight else None
    assert len(a.Xr) == len(q)
    sf = f"{out}/recon_summary.json"
    kind = json.load(open(sf)).get("realspace_embedding", "vlm") if os.path.exists(sf) else "vlm"
    if kind == "k2rnn_pattern":
        print(
            "real-space embedding: k2rNN's pattern embedding (step 6 ran without a vision encoder)"
            + ("; --pattern-weight adds the same embedding again" if a.pattern_weight else ""),
            flush=True,
        )
    noex = np.array([r["no_excess"] == "1" for r in q])  # no photons above the template: group -2
    empty = (np.array([r["empty"] == "1" for r in q]) | ~np.abs(a.Xr).any(1)) & ~noex  # group -1
    return out, q, keys, empty, noex


def default_exclusion(groups):
    """The groups above the largest gap of the sorted group median <RF>q, and the groups -1 and -2."""
    real = sorted([x for x in groups if x["group"] >= 0], key=lambda x: x["rq_fit_median"])
    med = np.array([x["rq_fit_median"] for x in real])
    cut = int(np.argmax(np.diff(med))) if len(med) > 1 else len(med)
    for i, x in enumerate(real):
        x["default_exclude"] = bool(i > cut)
    for x in groups:
        if x["group"] < 0:
            x["default_exclude"] = True
    return float(med[cut]) if len(med) > 1 else None


def k_min(Z, kmin_share, kmax):
    """The smallest k whose largest group holds <= ``kmin_share`` of the hits (a reviewable group size)."""
    for kk in range(2, kmax + 1):
        if kmin_share <= 0 or np.bincount(
            kmeans_gpu(Z, kk, n_init=3), minlength=kk
        ).max() <= kmin_share * len(Z):
            return kk
    return kmax


def sheet(path, rec, lab, order, rq, title):
    """12 random members per group (rows sorted by median <RF>q), title = fitted <RF>q; red = default exclusion."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng, n = np.random.default_rng(0), 12
    fig, ax = plt.subplots(len(order), n, figsize=(n * 1.0, len(order) * 1.1), squeeze=False)
    for row, x in enumerate(order):
        m = np.where(lab == x["group"])[0]
        m = rng.choice(m, min(n, len(m)), replace=False)
        for j in range(n):
            ax[row, j].set_xticks([])
            ax[row, j].set_yticks([])
            if j < len(m):
                ax[row, j].imshow(np.asarray(rec[m[j]], np.float32), cmap="gray")
                ax[row, j].set_title(f"{rq[m[j]]:.2f}", fontsize=6)
        ax[row, 0].set_ylabel(
            f"g{x['group']} n{x['n']}" + ("\nEXCLUDED" if x["default_exclude"] else ""),
            fontsize=7,
            color="tab:red" if x["default_exclude"] else "k",
        )
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def group(a):
    out, q, keys, empty, noex = load(a)
    skip = empty | noex
    Z, nc = embedded(a, np.where(~skip)[0])
    lab = np.full(len(q), -1)
    lab[noex] = -2
    kmin = k_min(Z, a.kmin_share, a.kmax)
    k, stab = choose_k_gpu(Z, (kmin, a.kmax), pairs=a.pairs, progress=True)
    lab[~skip] = kmeans_gpu(Z, k, n_init=10)
    ph = np.array([float(r["photons_thr0p5"]) for r in q])
    rq = np.array([float(r["rq_fit"]) for r in q])
    dq = np.array([float(r["dq_fit"]) for r in q])
    outl = np.array([r["outlier"] == "1" for r in q])
    ref = reference_singles(keys)
    groups = []
    for g in [*range(k)] + [x for x in (-1, -2) if (lab == x).any()]:
        s = lab == g
        groups.append(
            {
                "group": g,
                "n": int(s.sum()),
                "median_photons": float(np.median(ph[s])),
                "rq_fit_median": float(np.nanmedian(rq[s])),
                "dq_fit_median": float(np.nanmedian(dq[s])),
                "outlier_share": float(outl[s].mean()),
                "check_reference_single": int(ref[s].sum()),
                "empty": g == -1,
                "no_excess": g == -2,
            }
        )
    gap = default_exclusion(groups)
    cond = P.run_conditions()
    by_cond = collections.defaultdict(collections.Counter)
    for kk, g in zip(keys, lab):
        by_cond[f"{cond[kk][0]:g} / {cond[kk][1]:g}"][int(g)] += 1
    name = grouping_name(a.pattern_weight, a.pattern_prep)
    gd = P.grouping_dir(a.name, name)
    os.makedirs(gd, exist_ok=True)
    with P.atomic_open(f"{gd}/groups.csv", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "run", "shot", "group"])
        w.writerows([*kk, int(c)] for kk, c in zip(keys, lab))
    with P.atomic_open(f"{gd}/summary.json") as fh:
        json.dump(
            {
                "grouping": name,
                "processing": a.name,
                "pattern_weight": a.pattern_weight,
                "pattern_prep": a.pattern_prep,
                "pairs": a.pairs,
                "hits": len(q),
                "pca": nc,
                "k": k,
                "k_range": [kmin, a.kmax],
                "kmin_share": a.kmin_share,
                "stability": stab,
                "gap_after_rq": gap,
                "groups": groups,
                "by_condition": {
                    c: {str(g): v for g, v in sorted(n.items())} for c, n in sorted(by_cond.items())
                },
            },
            fh,
            indent=1,
        )
    print(
        f"{name}: {len(q)} hits; PCA {nc}; k {k} in {kmin}-{a.kmax} (stability {stab[k]:.3f}); reference singles "
        f"{ref.sum()} (a check only)",
        flush=True,
    )
    order = sorted(groups, key=lambda x: x["rq_fit_median"])
    for x in order:
        print(
            f"  group {x['group']:2d}: {x['n']:5d} hits, {x['median_photons']:9.3g} ph, <RF>q {x['rq_fit_median']:.3f}, "
            f"<D>q {x['dq_fit_median']:6.2f}, outliers {x['outlier_share']:.2f}, reference singles "
            f"{x['check_reference_single']}"
            + (" EMPTY" if x["empty"] else "")
            + (" NO EXCESS (non-hit)" if x["no_excess"] else "")
            + (" EXCLUDED by default" if x["default_exclude"] else ""),
            flush=True,
        )
    rec = np.load(f"{out}/view.npy", mmap_mode="r")
    sheet(
        f"{gd}/groups.png",
        rec,
        lab,
        order,
        rq,
        f"groups ({name}), sorted by median <RF>q; 12 random hits each, title = fitted <RF>q; red = default exclusion",
    )
    print(f"-> {gd}", flush=True)


def condition(a):
    """Per-case grouping (7b): as ``group`` within each case (fluence + delay)."""
    out, q, keys, empty, noex = load(a)
    skip = empty | noex
    cond = P.run_conditions()
    c_of = np.array([cond[k] for k in keys])
    rq = np.array([float(r["rq_fit"]) for r in q])
    ph = np.array([float(r["photons_thr0p5"]) for r in q])
    ref = reference_singles(keys)
    rec = np.load(f"{out}/view.npy", mmap_mode="r")
    name = grouping_name(a.pattern_weight, a.pattern_prep)
    gd = P.grouping_dir(a.name, name)
    os.makedirs(f"{gd}/cases", exist_ok=True)
    cases = sorted({tuple(x) for x in c_of})
    if a.case:
        want = tuple(float(v) for v in a.case.split(","))
        cases = [c for c in cases if np.allclose(c, want)]
        if not cases:
            raise SystemExit(f"no hits in case {a.case}")
    rows, summ = [], []
    for ci, c in enumerate(cases, 1):
        idx_all = np.where((c_of == c).all(1))[0]
        idx = idx_all[~skip[idx_all]]
        lab_c = np.full(len(idx_all), -1)
        lab_c[noex[idx_all]] = -2
        kmax = int(min(a.kmax, max(2, round(np.sqrt(len(idx) / 2)))))
        if len(idx) >= 4:
            Z, nc = embedded(a, idx)
            kmin = k_min(Z, a.kmin_share, kmax)
            k, stab = choose_k_gpu(Z, (kmin, kmax), pairs=a.pairs)
            lab_c[~skip[idx_all]] = kmeans_gpu(Z, k, n_init=10)
        else:  # too few hits to group: one group
            nc, kmin, k, stab = 0, 1, 1, {1: 1.0}
            lab_c[~skip[idx_all]] = 0
        gs = []
        for g in [*range(k)] + [x for x in (-1, -2) if (lab_c == x).any()]:
            s = idx_all[lab_c == g]
            if len(s):
                gs.append(
                    {
                        "group": g,
                        "n": len(s),
                        "median_photons": float(np.median(ph[s])),
                        "rq_fit_median": float(np.nanmedian(rq[s])),
                        "check_reference_single": int(ref[s].sum()),
                        "empty": g == -1,
                        "no_excess": g == -2,
                    }
                )
        default_exclusion(gs)
        gs.sort(key=lambda x: x["rq_fit_median"])
        summ.append(
            {
                "fluence": c[0],
                "delay": c[1],
                "hits": len(idx_all),
                "pca": nc,
                "k": k,
                "k_range": [kmin, kmax],
                "stability": stab[k],
                "groups": gs,
            }
        )
        rows += [[*keys[i], c[0], c[1], int(g)] for i, g in zip(idx_all, lab_c)]
        print(
            f"[progress] {ci}/{len(cases)} fluence {c[0]:g}, delay {c[1]:g}: {len(idx_all)} hits, PCA {nc}, "
            f"k {k} in {kmin}-{kmax} (stability {stab[k]:.3f})",
            flush=True,
        )
        lab_full = np.full(len(q), -99)
        lab_full[idx_all] = lab_c
        sheet(
            f"{gd}/cases/f{c[0]:g}_d{c[1]:g}.png",
            rec,
            lab_full,
            gs,
            rq,
            f"fluence {c[0]:g}, delay {c[1]:g} ({name}): groups by median <RF>q; 12 random hits, title = fitted <RF>q; "
            "red = default exclusion",
        )
    gf, sf = f"{gd}/cases_groups.csv", f"{gd}/cases_summary.json"
    if a.case and os.path.exists(gf):  # merge: the other cases as they were
        done = {(x["fluence"], x["delay"]) for x in summ}
        rows = [
            [
                r["series"],
                r["run"],
                r["shot"],
                float(r["fluence"]),
                float(r["delay"]),
                int(r["group"]),
            ]
            for r in csv.DictReader(open(gf))
            if (float(r["fluence"]), float(r["delay"])) not in done
        ] + rows
        summ = [x for x in json.load(open(sf)) if (x["fluence"], x["delay"]) not in done] + summ
    with P.atomic_open(gf, newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "run", "shot", "fluence", "delay", "group"])
        w.writerows(rows)
    with P.atomic_open(sf) as fh:
        json.dump(sorted(summ, key=lambda x: (x["fluence"], x["delay"])), fh, indent=1)
    print(f"-> {gd}/cases", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["group", "condition"])
    ap.add_argument("--name", default="main", help="the processing name: <data>/processing/<name>")
    ap.add_argument("--pairs", type=int, default=5, help="subset pairs per k of the stability")
    ap.add_argument(
        "--kmin-share",
        type=float,
        default=0.2,
        help="k_min = the smallest k with the largest group <= this share of the hits (0: k_min 2)",
    )
    ap.add_argument("--kmax", type=int, default=32)
    ap.add_argument(
        "--pattern-weight",
        type=float,
        default=0.0,
        help="weight of the pattern embedding (0-1; 0: none)",
    )
    ap.add_argument(
        "--pattern-prep", default="z", choices=["z", "l2z"], help="scaling of the pattern embedding"
    )
    ap.add_argument("--case", default="", help="condition: one case only, '<fluence>,<delay>'")
    a = ap.parse_args()
    {"group": group, "condition": condition}[a.step](a)


if __name__ == "__main__":
    main()
