"""Training of k2rNN and k2rNN-S on patterns generated on the fly by Diffraction model V2.

Optimization (Methods, "Training"): AdamW with a learning rate of 5e-4 (0.2 times that for the
pretrained VFM backbone), weight decay 1e-4, gradient clipping at 1.0, linear warm-up over
1,000 steps and cosine decay to zero, and an exponential moving average (EMA) of the weights
with decay 0.9995. Every step draws new patterns; the EMA weights are validated on 500 fixed
validation patterns every ``eval_every`` steps and the checkpoint with the highest mean PSNR is
kept as ``best.pt``.

Multi-GPU training uses ``torchrun``: every rank draws its own patterns, and the gradients are
averaged with one all-reduce per step, weighted by each rank's number of patterns, so that GPUs
with different memory can run different per-GPU batches (``--batch-per-gpu``). The result is the
gradient of one batch of the total size.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist

from .losses import TrainingLoss
from .model import K2rNN, K2rNNConfig

__all__ = ["Collapsed", "Train", "TrainConfig"]


@dataclass
class TrainConfig:
    """Training settings (defaults: the paper's).

    Attributes
    ----------
    out_dir : str
        Directory for ``best.pt``, ``last.pt`` and the log ``train.jsonl``.
    steps : int
        Optimizer steps.
    batch : int
        Patterns per GPU and micro-batch (may differ between ranks).
    accum : int
        Micro-batches per step (gradient accumulation).
    lr, backbone_lr_scale, weight_decay, warmup, grad_clip, ema : float
        Optimizer settings.
    n_valid, eval_every : int
        Validation patterns and interval.
    seed : int
        Seed of the data streams (rank r of a run starting at step s draws with seed
        ``seed + s + 7919 r``); scripts/train.py also seeds the parameter initialization with it
        (the model is built before `Train`).
    sync_bn : bool
        Synchronize BatchNorm statistics over the ranks (k2rNN-S: StarNet has BatchNorm).
    collapse_guard : int
        If > 0: stop with `Collapsed` at this step if the refined L1 stayed at 1.0 (an all-zero
        output) in every 100-step record since step 1,000; restart with another seed.
    tf32 : bool
        Allow TF32 matrix multiplications and convolutions.
    ckpt_minutes : float
        Interval of the time-based ``last.pt`` checkpoints (also written at every validation).
    """

    out_dir: str
    steps: int = 320_000
    batch: int = 16
    accum: int = 1
    lr: float = 5e-4
    backbone_lr_scale: float = 0.2
    weight_decay: float = 1e-4
    warmup: int = 1000
    grad_clip: float = 1.0
    ema: float = 0.9995
    n_valid: int = 500
    eval_every: int = 1000
    seed: int = 0
    sync_bn: bool = False
    collapse_guard: int = 0
    tf32: bool = True
    ckpt_minutes: float = 30.0


class Collapsed(RuntimeError):
    """The output stayed all zero early in training (the rectified read-out received no
    gradient); restarting with another seed resolves it."""


def _LearningRate(cfg: TrainConfig, step: int) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    p = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * p))


@torch.no_grad()
def Validate(model: K2rNN, valid, batch: int = 32) -> dict:
    """Mean PSNR and SSIM (aligned, least-squares scaled) on a validation set.

    ``valid.Batches(batch)`` must yield ``(data, mask, target)`` on the model's device.
    """
    from .metrics import PSNR, SSIM, Align, LeastSquaresScale

    model.eval()
    psnr, ssim = [], []
    for d, m, t in valid.Batches(batch):
        out = LeastSquaresScale(Align(model(d, m).float(), t), t)
        psnr.append(PSNR(out, t))
        ssim.append(SSIM(out, t))
    model.train()
    return {"psnr": float(torch.cat(psnr).mean()), "ssim": float(torch.cat(ssim).mean())}


class _Log:
    def __init__(self, path: str | None):
        self.f = open(path, "a") if path else None  # noqa: SIM115 (kept open during training)

    def Write(self, rec: dict) -> None:
        if self.f:
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()

    def Close(self) -> None:
        if self.f:
            self.f.close()


def Train(model: K2rNN, cfg: TrainConfig, stream_fn, valid_fn, device: str = "cuda") -> None:
    """Train a model (single GPU, or one rank of a ``torchrun`` launch).

    Parameters
    ----------
    model : K2rNN
        The model, with the pretrained VFM backbone loaded (``backbone_weights``).
    cfg : TrainConfig
        Training settings.
    stream_fn : callable
        ``stream_fn(device, seed)`` returns the training stream: an object with
        ``Sample(batch) -> (data, mask, target)`` and a ``generator`` attribute
        (`torch.Generator`, saved for resuming).
    valid_fn : callable
        ``valid_fn(device, n)`` returns the validation set (an object with ``Batches(batch)``).
    device : str
        Device for single-GPU training (ignored under ``torchrun``).
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        device = f"cuda:{local}"
        if not dist.is_initialized():
            dist.init_process_group("nccl")
    main = rank == 0
    per_rank = cfg.batch * cfg.accum  # this rank's patterns per step
    total, uneven = per_rank * world, False
    if world > 1:
        bt = torch.tensor([per_rank, per_rank, -per_rank], dtype=torch.float64, device=device)
        sums = bt[:1].clone()
        dist.all_reduce(sums)
        dist.all_reduce(bt[1:], op=dist.ReduceOp.MAX)
        total, uneven = int(sums.item()), int(bt[1].item()) != -int(bt[2].item())
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
    torch.backends.cudnn.allow_tf32 = cfg.tf32
    os.makedirs(cfg.out_dir, exist_ok=True)
    log = _Log(os.path.join(cfg.out_dir, "train.jsonl") if main else None)
    log.Write(
        {"config": asdict(cfg), "model": asdict(model.config), "world": world, "batch_total": total}
    )

    if cfg.sync_bn and world > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    if world > 1:
        for p in model.state_dict().values():
            dist.broadcast(p, 0)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if cfg.ema > 0 else None
    vfm = {id(p) for p in model.VFMParameters()}
    groups = [
        {"params": [p for p in params if id(p) in vfm], "lr_scale": cfg.backbone_lr_scale},
        {"params": [p for p in params if id(p) not in vfm]},
    ]
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)

    start, best = 0, -1e9
    last = os.path.join(cfg.out_dir, "last.pt")
    resume = os.path.exists(last)
    if world > 1:  # rank 0 decides
        r = torch.tensor([float(resume)], device=device)
        dist.broadcast(r, 0)
        resume = bool(r.item())
    state = None
    if resume:
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if ema is not None and state.get("ema") is not None:
            ema = {k: v.to(device) for k, v in state["ema"].items()}
        start, best = state["step"] + 1, state.get("best", -1e9)
        log.Write({"resume": start, "best": best})
    if start >= cfg.steps:
        log.Close()
        return
    stream = stream_fn(device, cfg.seed + start + 7919 * rank)
    if state is not None and "rng" in state and world == 1:
        rng = {k: (v.cpu() if v is not None else None) for k, v in state["rng"].items()}
        torch.set_rng_state(rng["cpu"])
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state(rng["cuda"])
        if rng.get("data") is not None:
            stream.generator.set_state(rng["data"])
    valid = valid_fn(device, cfg.n_valid) if main else None

    def SaveLast(step: int) -> None:
        if not main:
            return
        rng = {
            "cpu": torch.get_rng_state(),
            "data": stream.generator.get_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        }
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "step": step,
                "best": best,
                "rng": rng,
                "config": asdict(cfg),
                "model_config": asdict(model.config),
                "ema": ema,
            },
            last,
        )

    @contextlib.contextmanager
    def EMAWeights():
        if ema is None:
            yield model.state_dict()
            return
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        try:
            yield ema
        finally:
            model.load_state_dict(backup)

    # a step with a non-finite gradient (the same on every rank) is skipped: no optimizer or EMA
    # update, BatchNorm statistics restored; 100 such steps in a row stop the run
    bn_stats = [
        b
        for mod in model.modules()
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)
        for b in (mod.running_mean, mod.running_var, mod.num_batches_tracked)
        if b is not None
    ]
    t0 = t_ck = time.time()
    acc, acc_n, skipped, skipped_row, alive = {}, 0, 0, 0, False
    for step in range(start, cfg.steps):
        for g in opt.param_groups:
            g["lr"] = _LearningRate(cfg, step) * g.get("lr_scale", 1.0)
        bn_keep = [b.clone() for b in bn_stats]
        opt.zero_grad(set_to_none=True)
        if cfg.accum > 1:
            loss, logs = 0.0, {}
            for _ in range(cfg.accum):
                d, m, t = stream.Sample(cfg.batch)
                li, lg = TrainingLoss(model, d, m, t)
                (li / cfg.accum).backward()
                loss = loss + li.detach() / cfg.accum
                for k, v in lg.items():
                    logs[k] = logs.get(k, 0.0) + v / cfg.accum
        else:
            d, m, t = stream.Sample(cfg.batch)
            loss, logs = TrainingLoss(model, d, m, t)
            loss.backward()
        if world > 1:  # average the gradients over the ranks, weighted by their patterns
            grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
            flat = torch._utils._flatten_dense_tensors(grads)
            if uneven:
                flat *= per_rank
                dist.all_reduce(flat)
                flat /= total
            else:
                dist.all_reduce(flat)
                flat /= world
            for p, g in zip(
                params, torch._utils._unflatten_dense_tensors(flat, grads), strict=True
            ):
                p.grad = g
        gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        bad = not bool(torch.isfinite(gn))
        if bad:
            with torch.no_grad():
                for b, k in zip(bn_stats, bn_keep, strict=True):
                    b.copy_(k)
            skipped, skipped_row = skipped + 1, skipped_row + 1
            if skipped_row >= 100:
                raise RuntimeError(f"{skipped_row} steps in a row with a non-finite gradient")
        else:
            skipped_row = 0
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema[k].mul_(cfg.ema).add_(v.detach(), alpha=1 - cfg.ema)
                        else:
                            ema[k].copy_(v)
            for k, v in {"loss": float(loss.detach()), "gnorm": gn.item(), **logs}.items():
                acc[k] = acc.get(k, 0.0) + v
            acc_n += 1
        if (step + 1) % 100 == 0:
            rec = {"step": step + 1, "lr": _LearningRate(cfg, step), "sec": time.time() - t0}
            rec.update({k: v / max(acc_n, 1) for k, v in acc.items()})
            if skipped:
                rec["skipped"] = skipped
            log.Write(rec)
            acc, acc_n = {}, 0
            if cfg.collapse_guard and 1000 <= step + 1 <= cfg.collapse_guard:
                alive = alive or rec.get("l1_refined", 0.0) < 0.999
                if step + 1 == cfg.collapse_guard:
                    dead = torch.tensor([0.0 if alive else 1.0], device=device)
                    if world > 1:
                        dist.broadcast(dead, 0)
                    if dead.item():
                        log.Write({"collapsed": step + 1, "seed": cfg.seed})
                        log.Close()
                        raise Collapsed(
                            f"refined L1 at 1.0 until step {step + 1} (seed {cfg.seed})"
                        )
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            if main:
                with EMAWeights() as w:
                    v = Validate(model, valid)
                    log.Write({"step": step + 1, "valid": v, "sec": time.time() - t0})
                    print(f"step {step + 1}: validation PSNR {v['psnr']:.2f} dB, "
                          f"SSIM {v['ssim']:.4f}", flush=True)  # fmt: skip
                    if v["psnr"] > best:
                        best = v["psnr"]
                        weights = {k: x.detach().clone() for k, x in w.items()}
                        torch.save(
                            {
                                "config": asdict(_PlainConfig(model)),
                                "model_state_dict": _PlainStateDict(weights),
                                "steps_run": step + 1,
                                "valid": v,
                            },
                            os.path.join(cfg.out_dir, "best.pt"),
                        )
                SaveLast(step)
            if world > 1:
                dist.barrier()
            t_ck = time.time()
        elif time.time() - t_ck > 60 * cfg.ckpt_minutes:
            SaveLast(step)
            t_ck = time.time()
    log.Close()
    if world > 1:
        dist.destroy_process_group()


def _PlainConfig(model: torch.nn.Module) -> K2rNNConfig:
    return model.config


def _PlainStateDict(sd: dict) -> dict:
    """State dict loadable into a plain `K2rNN` (SyncBatchNorm keeps the BatchNorm key names)."""
    return {k: v.cpu() for k, v in sd.items()}
