"""Evaluate a k2rNN checkpoint on a test set of simulated patterns.

The test set is an HDF5 file with the datasets ``input`` (patterns in photon counts,
``(N, 1, 512, 512)``, float32), ``mask`` (``(N, 1, 512, 512)``, bool, True for measured pixels)
and ``target`` (ground truths, ``(N, 1, 64, 64)``, float32), e.g. the 1,000 test patterns of
Diffraction model V2. Each reconstruction is aligned with its ground truth for translation and the
twin image and scored by PSNR, SSIM, <RF>q and <D>q (`k2rnn.metrics.Evaluate`).

The summary gives the mean PSNR and SSIM (as in Supplementary Table 2) and the median with its
bootstrap 95% confidence interval (4,000 resamples) of every metric (as in Fig. 2d-g).

Usage (with the package installed, ``pip install -e .``)::

    python scripts/evaluate.py --model pretrained/k2rnn.pt --data test.h5 --output k2rnn.json

``--output`` ending in ``.npz`` writes the per-pattern metrics as arrays (and the summary as a
JSON string under ``summary``); otherwise a JSON file with the summary and the per-pattern values.
"""

from __future__ import annotations

import argparse
import json
import time

import h5py
import numpy as np
import torch

from k2rnn import LoadModel
from k2rnn.metrics import Align, Evaluate, MedianCI

METRICS = ("psnr", "ssim", "rf_q", "d_q", "sigma")
NAMES = {"psnr": "PSNR (dB)", "ssim": "SSIM", "rf_q": "<RF>q", "d_q": "<D>q", "sigma": "sigma"}


def _ReadTestSet(path: str, start: int, stop: int) -> tuple[torch.Tensor, ...]:
    """Patterns (zero where unmeasured), masks and ground truths ``start:stop`` of a test set."""
    with h5py.File(path, "r") as f:
        x = torch.from_numpy(f["input"][start:stop])
        m = torch.from_numpy(f["mask"][start:stop]).bool()
        t = torch.from_numpy(f["target"][start:stop])
    return x * m, m, t


def _JSONValue(v: float) -> float | int | None:
    """NaN and infinite values as null (valid JSON)."""
    if isinstance(v, int):
        return v
    return float(v) if np.isfinite(v) else None


def _TestSetSize(path: str) -> int:
    with h5py.File(path, "r") as f:
        return len(f["input"])


def Summary(metrics: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Mean, median and bootstrap 95% confidence interval of the median of each metric.

    Parameters
    ----------
    metrics : dict of numpy.ndarray
        Per-pattern values (non-finite values are left out).

    Returns
    -------
    dict
        ``{metric: {"mean", "median", "ci_low", "ci_high", "n"}}``.
    """
    out = {}
    for key in METRICS:
        v = np.asarray(metrics[key], float)
        v = v[np.isfinite(v)]
        med, lo, hi = MedianCI(v)
        out[key] = {
            "mean": float(v.mean()) if len(v) else float("nan"),
            "median": med,
            "ci_low": lo,
            "ci_high": hi,
            "n": len(v),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint (e.g. pretrained/k2rnn.pt)")
    ap.add_argument("--data", required=True, help="test set (HDF5: input, mask, target)")
    ap.add_argument("--output", required=True, help="results file (.json or .npz)")
    ap.add_argument("--batch", type=int, default=32, help="patterns per forward pass")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=None, help="first n patterns only (default: all)")
    ap.add_argument(
        "--save-outputs", action="store_true", help="also store the aligned outputs (.npz only)"
    )
    args = ap.parse_args()

    # full FP32 outside the model's BF16 autocast regions, as for the values in the paper
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    model = LoadModel(args.model, args.device)
    n = min(args.n or _TestSetSize(args.data), _TestSetSize(args.data))
    res: dict[str, list[np.ndarray]] = {k: [] for k in METRICS}
    outputs = []
    t0 = time.time()
    for s in range(0, n, args.batch):
        data, mask, target = (
            v.to(args.device) for v in _ReadTestSet(args.data, s, min(s + args.batch, n))
        )
        with torch.no_grad():
            out = Align(model(data, mask).float(), target)
        m = Evaluate(out, target, data, mask, aligned=True)
        for k in METRICS:
            res[k].append(m[k].double().cpu().numpy())
        if args.save_outputs:
            outputs.append(out.cpu().numpy())
        done = min(s + args.batch, n)
        print(f"{done}/{n} patterns ({time.time() - t0:.0f} s)", flush=True)

    per = {k: np.concatenate(v) for k, v in res.items()}
    summary = Summary(per)
    info = {"model": args.model, "data": args.data, "n": n, "batch": args.batch}
    if "cuda" in str(args.device):
        info["device"] = torch.cuda.get_device_name(torch.device(args.device))
    for k in METRICS:
        r = summary[k]
        print(
            f"{NAMES[k]:10s} mean {r['mean']:.4f}  median {r['median']:.4f} "
            f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}] (95% CI, n = {r['n']})"
        )
    if args.output.endswith(".npz"):
        extra = {"outputs": np.concatenate(outputs)} if outputs else {}
        np.savez(
            args.output,
            index=np.arange(n),
            summary=json.dumps({"info": info, "summary": summary}),
            **per,
            **extra,
        )
    else:
        summary = {k: {q: _JSONValue(v) for q, v in r.items()} for k, r in summary.items()}
        per_pattern = {k: [_JSONValue(x) for x in v] for k, v in per.items()}
        with open(args.output, "w") as f:
            json.dump({"info": info, "summary": summary, "per_pattern": per_pattern}, f, indent=1)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
