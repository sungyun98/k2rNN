"""Build the optimized FP16 TensorRT engine of a k2rNN or k2rNN-S checkpoint, and measure its
throughput.

Requires the engine dependencies (``pip install -e .[engine]``) and an NVIDIA GPU; the engine
is built for the GPU it runs on. The calibration patterns (512 patterns of Diffraction model V2
from the training split, generator seed 7000, of which the 4 brightest set the value ranges)
are simulated from the sources of ``scripts/train.py``:

    python scripts/build_engine.py --model pretrained/k2rnn.pt \\
        --out engines/k2rnn_fp16_ada.plan --data-root DATASETS --mask-root MASKS
    python scripts/build_engine.py --model pretrained/k2rnn_s_starnet_s1.pt \\
        --out engines/k2rnn_s_starnet_s1_fp16_ada.plan --data-root DATASETS --mask-root MASKS

or taken from a file (``--calibration``: NPZ with ``data`` and ``mask``, or HDF5 with ``input``
and ``mask``; its 4 brightest patterns are used). ``--opt-batch`` defaults to the batch size of
the highest throughput (3 for k2rNN, 8 for k2rNN-S).

Throughput (patterns/s at batch sizes 1-64, the engine replayed as CUDA graphs), after a build
or of an existing engine:

    python scripts/build_engine.py --out engines/k2rnn_fp16_ada.plan --benchmark \\
        [--data test.h5] [--json speed.json]
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from k2rnn.engine import (  # noqa: E402
    BuildOptimizedEngine,
    CalibrationPatterns,
    EngineModel,
    Throughput,
)


def _BatchSizes(spec: str) -> list[int]:
    """``"1-32,40,48"`` -> ``[1, ..., 32, 40, 48]``."""
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def _ReadPatterns(path: str, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Patterns (zero where unmeasured) and 0/1 masks from an NPZ or HDF5 file."""
    if path.endswith(".npz"):
        z = np.load(path)
        data, mask = z["data"][:n], z["mask"][:n]
    else:
        import h5py

        with h5py.File(path, "r") as f:
            data, mask = f["input"][:n], f["mask"][:n]
    mask = mask.astype(np.float32)
    return data.astype(np.float32) * mask, mask


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", help="checkpoint to build an engine of (e.g. pretrained/k2rnn.pt)")
    ap.add_argument("--out", "--engine", dest="engine", required=True, help="engine file")
    ap.add_argument("--opt-batch", type=int, default=None, help="default: 3 k2rNN, 8 k2rNN-S")
    ap.add_argument("--max-batch", type=int, default=64, help="largest batch size of the engine")
    ap.add_argument("--data-root", help="EMNIST and CIFAR-100 (calibration patterns)")
    ap.add_argument("--mask-root", help="mask libraries (calibration patterns)")
    ap.add_argument("--calibration", help="calibration patterns from a file instead")
    ap.add_argument("--work-dir", help="keep the intermediate ONNX graphs here")
    ap.add_argument("--benchmark", action="store_true", help="measure the throughput")
    ap.add_argument("--batches", default="1-32,40,48,56,64", help="benchmark batch sizes")
    ap.add_argument("--data", help="benchmark patterns (HDF5 test set; default: random)")
    ap.add_argument("--json", help="write the benchmark results to this JSON file")
    ap.add_argument("--device", type=int, default=0, help="CUDA device")
    a = ap.parse_args()
    if not a.model and not a.benchmark:
        ap.error("give --model to build an engine and/or --benchmark")
    torch.cuda.set_device(a.device)

    if a.model:
        if a.calibration:
            calibration = _ReadPatterns(a.calibration)
        elif a.data_root and a.mask_root:
            calibration = CalibrationPatterns(a.data_root, a.mask_root)
        else:
            ap.error("give --data-root and --mask-root, or --calibration")
        BuildOptimizedEngine(
            a.model, a.engine, calibration, a.opt_batch, a.max_batch, a.work_dir, log=print
        )

    if a.benchmark:
        engine = EngineModel(a.engine, device=a.device)
        batches = [b for b in _BatchSizes(a.batches) if b <= engine.max_batch]
        n = max(batches)
        if a.data:
            data, mask = (torch.from_numpy(v) for v in _ReadPatterns(a.data, n))
        else:  # throughput does not depend on the values
            g = torch.Generator().manual_seed(0)
            mask = (torch.rand(n, 1, 512, 512, generator=g) > 0.05).float()
            data = torch.poisson(torch.rand(n, 1, 512, 512, generator=g) * 4, generator=g) * mask
        data, mask = data.cuda(), mask.cuda()
        rows = Throughput(engine, data, mask, batches, log=print)
        best = max(rows, key=lambda b: rows[b]["patterns_per_s"])
        print(f"best: {rows[best]['patterns_per_s']} patterns/s at batch size {best}")
        if a.json:
            import tensorrt

            info = {
                "engine": os.path.basename(a.engine),
                "gpu": torch.cuda.get_device_name(a.device),
                "tensorrt": tensorrt.__version__,
                "best_batch": best,
                "best_patterns_per_s": rows[best]["patterns_per_s"],
                "batches": rows,
            }
            with open(a.json, "w") as f:
                json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
