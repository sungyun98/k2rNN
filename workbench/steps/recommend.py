"""Recommendations from the manual inspection: a light classifier on the embeddings.

Trained on the hits labelled single / multiple, a classifier ranks the other hits, so that the
next inspection can start from the likely single particles, the likely multiples among the kept
groups, or the most uncertain hits (active learning).

Features (``--features``): the real-space embedding (L2 + z-score + PCA >= 90 %; the VLM's vision
encoder, or k2rNN's pattern embedding when step 6 ran without a vision encoder), k2rNN's pattern embedding
(z-score or L2 + z-score, ``--pattern-prep``; PCA >= 90 %) or both (each block scaled to unit
total variance, the pattern block weighted ``--w2``; `workbench.steps.grouping.fused_features`).
The empty reconstructions and the hits without excess photons are left out. Classifier: L2
logistic regression (balanced classes), probabilities.

``--labels``: a CSV (series, run, shot, label = Single / Multiple (older files: Non-single) or 1 / 0, optional source);
the GUI writes the manual labels merged with the reference labels, the manual ones taking
precedence.

-> ``<processing>/recommend/{scores.csv (series, run, shot, group, p_single, labelled), lists.json}``

Usage::

    python -B -m workbench.steps.recommend --name main --grouping realspace --labels <labels.csv>
"""

import argparse
import csv
import json
import os

import numpy as np

from workbench.lib import paths as P


def load(a):
    from workbench.steps.grouping import features, fused_features

    out = P.processing_dir(a.name)
    q = list(csv.DictReader(open(f"{out}/quality.csv")))
    keys = [(r["series"], r["run"], r["shot"]) for r in q]
    Xr = np.load(f"{out}/emb_realspace.npy")
    Xp = np.load(f"{out}/emb_pattern.npy")
    skip = np.array([r["empty"] == "1" or r["no_excess"] == "1" for r in q]) | ~np.abs(Xr).any(1)
    if a.features == "real":
        Z = features(Xr[~skip], "l2z")[0]
    elif a.features == "pattern":
        Z = features(Xp[~skip], a.pattern_prep)[0]
    else:
        Z = fused_features(Xr[~skip], Xp[~skip], "l2z", a.pattern_prep, a.w2)[0]
    keys = [k for k, e in zip(keys, skip) if not e]
    gf = os.path.join(P.grouping_dir(a.name, a.grouping), "groups.csv")
    grp = (
        {(r["series"], r["run"], r["shot"]): int(r["group"]) for r in csv.DictReader(open(gf))}
        if os.path.exists(gf)
        else {}
    )
    return keys, Z, np.array([grp.get(k, -1) for k in keys])


def main():
    from sklearn.linear_model import LogisticRegression

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main", help="the processing name: <data>/processing/<name>")
    ap.add_argument(
        "--grouping", default="realspace", help="the grouping (step 7; for the kept-group list)"
    )
    ap.add_argument("--features", default="both", choices=["real", "pattern", "both"])
    ap.add_argument(
        "--pattern-prep", default="z", choices=["z", "l2z"], help="scaling of the pattern embedding"
    )
    ap.add_argument("--w2", type=float, default=0.5, help="pattern weight for --features both")
    ap.add_argument("--labels", required=True)
    ap.add_argument(
        "--keep", default=None, help="a JSON {'keep': [group ids]} (the GUI's selection)"
    )
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--out", default=None, help="output directory (default <processing>/recommend)")
    a = ap.parse_args()
    keys, Z, g = load(a)
    pos_of = {k: i for i, k in enumerate(keys)}
    lab, y, src = [], [], {}
    for r in csv.DictReader(open(a.labels, encoding="utf-8-sig")):
        k = (r["series"], r["run"], r["shot"])
        if k in pos_of:
            lab.append(pos_of[k])
            y.append(1 if str(r["label"]).strip().lower() in ("1", "single") else 0)
            s = r.get("source") or "manual"
            src.setdefault(s, [0, 0])[y[-1]] += 1
    if len(set(y)) < 2:
        raise SystemExit("need labels of both kinds (single and multiple) among the hits")
    by = ", ".join(f"{s}: {n1} single / {n0} multiple" for s, (n0, n1) in src.items())
    print(
        f"[progress] 1/2 {len(lab)} labels ({sum(y)} single; {by}), features {a.features}",
        flush=True,
    )
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Z[lab], np.array(y))
    p = clf.predict_proba(Z)[:, 1]
    kept = set(json.load(open(a.keep))["keep"]) if a.keep else None
    un = np.setdiff1d(np.arange(len(keys)), lab)
    lists = {
        "likely_singles": [list(keys[i]) + [float(p[i])] for i in un[np.argsort(-p[un])][: a.top]],
        "likely_non_singles_in_kept": [
            list(keys[i]) + [float(p[i])]
            for i in un[np.argsort(p[un])]
            if kept is None or g[i] in kept
        ][: a.top],
        "most_uncertain": [
            list(keys[i]) + [float(p[i])] for i in un[np.argsort(np.abs(p[un] - 0.5))][: a.top]
        ],
    }
    rd = a.out or os.path.join(P.processing_dir(a.name), "recommend")
    os.makedirs(rd, exist_ok=True)
    lset = set(lab)
    with P.atomic_open(f"{rd}/scores.csv", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "run", "shot", "group", "p_single", "labelled"])
        w.writerows([*k, int(g[i]), f"{p[i]:.4f}", int(i in lset)] for i, k in enumerate(keys))
    with P.atomic_open(f"{rd}/lists.json") as fh:
        json.dump(lists, fh, indent=1)
    print(f"[progress] 2/2 {len(lab)} labels -> {rd}/scores.csv, lists.json", flush=True)


if __name__ == "__main__":
    main()
