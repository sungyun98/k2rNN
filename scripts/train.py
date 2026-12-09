"""Train k2rNN or k2rNN-S on Diffraction model V2.

Prepare the mask libraries and the validation set once (``scripts/make_datasets.py``), then run,
for example on one node with four GPUs:

    torchrun --nproc_per_node 4 scripts/train.py --model k2rnn --out runs/k2rnn \\
        --data-root DATASETS --mask-root MASKS --valid MASKS/valid.h5 --batch-per-gpu 40

The paper's settings: 320,000 steps of 160 patterns in total (e.g. 4 GPUs x 40, or 16 GPUs x 10;
GPUs with less memory may use a smaller ``--batch-per-gpu`` or ``--accum``), learning rate
5e-4, EMA 0.9995; k2rNN-S with ``--sync-bn --collapse-guard 5000``. Several nodes: add
``--nnodes``, ``--node_rank`` and ``--rdzv_endpoint`` to ``torchrun`` as usual. A run resumes from
``<out>/last.pt`` when started again with the same ``--out``.
"""

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from k2rnn.data import TrainStream, ValidationSet  # noqa: E402
from k2rnn.diffraction import DiffractionModelV2Config  # noqa: E402
from k2rnn.model import CONFIGS, K2rNN  # noqa: E402
from k2rnn.train import Collapsed, Train, TrainConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", choices=sorted(CONFIGS), default="k2rnn")
    ap.add_argument("--out", required=True, help="output directory (checkpoints and log)")
    ap.add_argument(
        "--data-root", required=True, help="directory with EMNIST/ and cifar-100-python/"
    )
    ap.add_argument("--mask-root", required=True, help="directory with the mask libraries")
    ap.add_argument("--valid", required=True, help="validation set (HDF5, make_datasets.py valid)")
    ap.add_argument(
        "--backbone-weights",
        default="hub",
        help="pretrained VFM backbone: 'hub' (download through timm) or a local model.safetensors",
    )
    ap.add_argument("--steps", type=int, default=320_000)
    ap.add_argument("--batch-per-gpu", type=int, default=40)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--n-valid", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sync-bn", action="store_true")
    ap.add_argument("--collapse-guard", type=int, default=0)
    ap.add_argument("--max-restarts", type=int, default=5, help="restarts after `Collapsed`")
    ap.add_argument(
        "--photons",
        nargs=2,
        type=float,
        default=(1e5, 1e7),
        metavar=("LO", "HI"),
        help="photon range of the training patterns, log-uniform (default: the paper's "
        "1e5 1e7; the low-photon-enhanced models: 1e3 1e7). Every other setting of "
        "diffraction model V2 is unchanged.",
    )
    a = ap.parse_args()
    if not 0 < a.photons[0] <= a.photons[1]:
        ap.error("--photons: 0 < LO <= HI")

    sim = DiffractionModelV2Config(photons=tuple(a.photons))

    def StreamFn(device, seed):
        return TrainStream(a.data_root, a.mask_root, device, seed=seed, cfg=sim)

    def ValidFn(device, n):
        return ValidationSet(a.valid, device, n)

    seed = a.seed
    for attempt in range(a.max_restarts + 1):
        cfg = TrainConfig(
            out_dir=a.out,
            steps=a.steps,
            batch=a.batch_per_gpu,
            accum=a.accum,
            lr=a.lr,
            warmup=a.warmup,
            ema=a.ema,
            eval_every=a.eval_every,
            n_valid=a.n_valid,
            seed=seed,
            sync_bn=a.sync_bn,
            collapse_guard=a.collapse_guard,
        )
        torch.manual_seed(seed)  # the parameter initialization (the same on every rank)
        model = K2rNN(CONFIGS[a.model], backbone_weights=a.backbone_weights)
        if (
            int(os.environ.get("RANK", "0")) == 0
        ):  # the simulator settings of the run, for the record
            os.makedirs(a.out, exist_ok=True)
            with open(os.path.join(a.out, "simulator.json"), "w") as f:
                json.dump({"photons": list(a.photons), "config": str(sim)}, f, indent=1)
        try:
            Train(model, cfg, StreamFn, ValidFn)
            return
        except Collapsed as e:  # start again from scratch with the next seed
            print(f"{e}; restarting with seed {seed + 1} ({attempt + 1}/{a.max_restarts})")
            last = os.path.join(a.out, "last.pt")
            if int(os.environ.get("RANK", "0")) == 0 and os.path.exists(last):
                os.remove(last)
            if dist.is_initialized():
                dist.barrier()
            seed += 1
    raise RuntimeError("the output collapsed in every attempt")


if __name__ == "__main__":
    main()
