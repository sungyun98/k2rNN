"""In-process GPU work of CDI Workbench: k2rNN on single patterns (Refine, run viewer), the data-consistency metrics
<RF>q and <D>q, the iterative refinement trials (``phaseretrieval.PhaseRetrieval``), the support and mask helpers, the
refinement store and the run viewer's in-memory runs. Most of it runs on the first GPU of the configuration's ``gpus``;
a trial with several starts is spread over the selected GPUs; one lock serializes the GPU work.
"""

import contextlib
import json
import os
import threading
import time

import numpy as np

from workbench.lib.gpu import native_bf16

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository root
DEFAULT_MODEL = os.path.join("pretrained", "k2rnn.pt")  # relative to the repository root
MODEL_NAME = "k2rNN"
GPU_LOCK = threading.Lock()

# the PhaseRetrieval parameters (demo.ipynb of the package; the paper's HIO settings for HIO / RAAR): one dictionary
# per algorithm is accepted (keywords an algorithm does not use are ignored)
ALGORITHMS = ["GPS-R", "GPS-F", "HIO", "RAAR"]
SCHEDULES = (
    "beta",
    "sigma",
    "t",
    "s",
)  # constant, or (ratio_0, value_0, ratio_1, value_1, ...) over the iterations
DEFAULT_PARAMS = {
    "error": "R",
    "beta": 0.9,
    "beta_type": "const",
    "beta_lim": 1,
    "boundary_push": 0.1,
    "sigma": [0, 0.1, 0.4, 1],  # 0.1 from the start, 1 from 40 % of the iterations
    "alpha_count": 5,  # GPS filter stages
    "t": 1,
    "s": 0.9,
    "shrinkwrap": False,
    "sigma_initial": 3,
    "sigma_limit": 1.5,
    "ratio_update": 0.01,
    "threshold": 0.2,
    "interval": 50,
    "error_interval": 1,
    "fit_every": 10,  # with a fitted internal error (RQ / DQ), the iterate is sampled every this many iterations
}
FITTED_ERRORS = {"RQ": "rq", "DQ": "dq"}  # the fitted metrics usable as the internal error


# ---------- device ---------------------------------------------------------------------------------------------------
def visible_index(physical: int) -> int:
    """cuda index in this process of a physical GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID; CUDA_VISIBLE_DEVICES of the server)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not vis:
        return int(physical)
    ids = [int(x) for x in vis.split(",") if x.strip() != ""]
    if int(physical) not in ids:
        raise ValueError(
            f"GPU {physical} is not visible to the GUI server (CUDA_VISIBLE_DEVICES={vis})"
        )
    return ids.index(int(physical))


def physical_index(d) -> int:
    """The nvidia-smi index of a cuda device of this process (the inverse of ``visible_index``)."""
    vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip() != ""]
    i = int(str(d).split(":")[1]) if ":" in str(d) else 0
    return int(vis[i]) if i < len(vis) else i


def device(cfg) -> str:
    """The first selected GPU; GPUs this computer lacks (a
    configuration from another computer) are skipped, none left: the first GPU the server sees."""
    for g in sorted(int(x) for x in str(cfg.get("gpus") or "").split(",") if x.strip().isdigit()):
        try:
            return f"cuda:{visible_index(g)}"
        except ValueError:
            continue
    return "cuda:0"


# ---------- k2rNN --------------------------------------------------------------------------------------------------
_MODEL: dict = {}


def model_path(cfg=None) -> str:
    """The k2rNN checkpoint: the configuration's ``model_path``, else $CDI_WORKBENCH_MODEL, else
    pretrained/k2rnn.pt; a relative path is taken relative to the repository root."""
    p = str((cfg or {}).get("model_path") or os.environ.get("CDI_WORKBENCH_MODEL") or DEFAULT_MODEL)
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def model(dev: str, cfg=None):
    """k2rNN on ``dev`` (loaded once per device and checkpoint) and its precision."""
    path = model_path(cfg)
    if _MODEL.get("dev") != dev or _MODEL.get("path") != path:
        import torch

        from k2rnn import LoadModel

        if not os.path.isfile(path):
            raise FileNotFoundError(f"no k2rNN checkpoint at {path} (configuration: k2rNN checkpoint, or "
                                    "CDI_WORKBENCH_MODEL)")  # fmt: skip
        _MODEL.clear()
        # the FP32 parts in full FP32 (no TF32), as step 6
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        bf16 = str(dev).startswith("cuda") and native_bf16(torch.device(dev))
        if str(dev).startswith("cuda"):
            torch.cuda.set_device(torch.device(dev))
        # k2rNN applies BF16 autocast itself on CUDA; on GPUs without native BF16 it runs in FP32
        _MODEL.update(dev=dev, path=path, f=LoadModel(path, dev).SetPrecision(bf16), bf16=bf16,
                      prec="bf16 autocast" if bf16 else "fp32")  # fmt: skip
    return _MODEL["f"]


def reconstruct(patterns: np.ndarray, masks: np.ndarray, dev: str, cfg=None) -> dict:
    """(N, 512, 512) photons (background-subtracted or not) and valid masks -> k2rNN's (N, 64, 64) outputs and
    their min-cut placements (float32)."""
    import torch

    from workbench.lib.realspace import mincut_shift

    with GPU_LOCK:
        f = model(dev, cfg)
        t0 = time.time()
        xs = torch.from_numpy(np.nan_to_num(np.asarray(patterns, np.float32)))[:, None].to(dev)
        ms = torch.from_numpy(np.asarray(masks, bool))[:, None].to(dev)
        with torch.no_grad():
            o = f(xs, ms).float()[:, 0].cpu().numpy()
    sh = mincut_shift(np.clip(o, 0, None))
    view = np.stack([np.roll(x, (int(y), int(xx)), (-2, -1)) for x, (y, xx) in zip(o, sh)])
    return {"out": o.astype(np.float32), "view": view.astype(np.float32), "shift": [list(map(int, s)) for s in sh],
            "seconds": time.time() - t0, "precision": _MODEL.get("prec")}  # fmt: skip


def quality(objs, raw, valid, bg, dev) -> list[dict]:
    """<D>q, <RF>q and the fitted coherence length sigma of objects (N, 64, 64) against the raw counts (512 x 512
    photons) with the run's template as a known background (``bg``; None without one), as step 6
    (``k2rnn.metrics``, FP32)."""
    with GPU_LOCK:
        return _quality(objs, raw, valid, bg, dev)


def _quality(objs, raw, valid, bg, dev) -> list[dict]:
    """``quality`` without the GPU lock (``refine`` holds it and calls this on each worker's device)."""
    import torch

    from k2rnn.metrics import DevianceShells, FitPartialCoherence, ModelIntensity, RFactorShells

    o = torch.from_numpy(np.asarray(objs, np.float32))[:, None].to(dev)
    n = len(o)
    kr = (
        torch.from_numpy(np.nan_to_num(np.asarray(raw, np.float32)))[None, None]
        .to(dev)
        .expand(n, 1, -1, -1)
        .contiguous()
    )
    ms = (
        torch.from_numpy(np.asarray(valid, bool))[None, None]
        .to(dev)
        .expand(n, 1, -1, -1)
        .contiguous()
    )
    b = None if bg is None else torch.from_numpy(np.nan_to_num(np.asarray(bg, np.float32)))[None, None].to(dev).expand(
        n, 1, -1, -1).contiguous()  # fmt: skip
    # the batch at once, as step 6 (one pattern at a time rounds within ~1e-3 relative)
    with torch.no_grad():
        sig = FitPartialCoherence(o, kr, ms, b)
        lam = ModelIntensity(o, kr, ms, sig, b)
        dq = torch.nanmean(DevianceShells(lam, kr, ms), dim=1)
        rq = torch.nanmean(RFactorShells(lam, kr, ms), dim=1)
    return [{"dq": float(dq[j]), "rq": float(rq[j]), "sigma": float(sig[j])} for j in range(n)]


def unfitted(objs, pattern, meas) -> list[dict]:
    """Unfitted metrics of objects (N, 64, 64) against the background-subtracted pattern (photons, 512 x 512) over the
    measured, unmasked bins ``meas`` (for the export): a = |F x| (centred far field), one least-squares scale s
    of a to sqrt(I) (I = pattern clamped at 0); R_F = sum |s a - sqrt(I)| / sum sqrt(I); NLL = mean over the bins
    with I > 1 of lam - I log lam + log I! (lam = (s a)^2; Poisson, with the Stirling term as PhaseRetrieval)."""
    import torch

    from k2rnn.physics import FarField as far_field

    with torch.no_grad():
        x = torch.from_numpy(np.asarray(objs, np.float32))[:, None]
        a = torch.abs(far_field(x))[:, 0].double()
        i0 = torch.from_numpy(np.clip(np.nan_to_num(np.asarray(pattern, np.float64)), 0, None))
        m = torch.from_numpy(np.asarray(meas, bool))
        a0 = torch.sqrt(i0)
        out = []
        for k in range(len(a)):
            ak = a[k][m]
            s = float((ak * a0[m]).sum() / (ak * ak).sum().clamp(min=1e-30))
            rf = float(torch.abs(s * ak - a0[m]).sum() / a0[m].sum().clamp(min=1e-30))
            sel = m & (i0 > 1)
            lam = (s * a[k][sel]) ** 2
            ii = i0[sel]
            nll = (
                float((lam - ii * torch.log(lam.clamp(min=1e-30)) + torch.lgamma(ii + 1)).mean())
                if sel.any()
                else float("nan")
            )
            out.append({"rf": rf, "nll": nll, "scale": s})
    return out


def object_pattern(obj64, pattern, meas) -> dict:
    """The object's diffraction intensity A = |F x|^2 (centred, 512 x 512) scaled to the background-subtracted
    pattern I by one least-squares factor s over the measured, unmasked bins: model = s A; the Poisson-normalised
    residual z = (I - model) / sqrt(model + 1)."""
    import torch

    from k2rnn.physics import Intensity as intensity

    with torch.no_grad():
        a = (
            intensity(torch.from_numpy(np.asarray(obj64, np.float32))[None, None])[0, 0]
            .double()
            .numpy()
        )
    i0 = np.clip(np.nan_to_num(np.asarray(pattern, np.float64)), 0, None)
    m = np.asarray(meas, bool)
    s = float((a[m] * i0[m]).sum() / max((a[m] * a[m]).sum(), 1e-30))
    model = s * a
    z = (i0 - model) / np.sqrt(model + 1.0)
    return {
        "model": model.astype(np.float32),
        "z": np.where(m, z, np.nan).astype(np.float32),
        "scale": s,
    }


# ---------- supports, masks, contours -------------------------------------------------------------------------------
def li_support(img: np.ndarray) -> np.ndarray:
    """The Li support of an image; where it is empty (a constant image: nothing above the threshold), its positive
    pixels (a refinement needs a support)."""
    from workbench.lib.realspace import li_support as li

    x = np.nan_to_num(np.clip(np.asarray(img, np.float64), 0, None))
    s = np.asarray(li(x[None])[0], bool)
    return s if s.any() else x > 0


def contours(mask: np.ndarray, tol: float = 0.6) -> list[list[list[float]]]:
    """Polygons (lists of [x, y] in pixel-centre coordinates) of a binary mask's boundaries (marching squares at
    0.5, simplified with tolerance ``tol`` px)."""
    from skimage.measure import approximate_polygon, find_contours

    m = np.pad(np.asarray(mask, float), 1)
    out = []
    for c in find_contours(m, 0.5):
        c = approximate_polygon(c, tol) - 1.0
        if len(c) >= 3:
            out.append([[float(p[1]), float(p[0])] for p in c])
    return out


# ---------- refinement -----------------------------------------------------------------------------------------------
def _to_pr(data, mask):
    """Centred masked intensities -> PhaseRetrieval's amplitude and ``unknown`` map (unshifted layout)."""
    import torch

    amp = torch.fft.ifftshift(torch.sqrt(data.clamp(min=0)), dim=(-2, -1))
    unknown = torch.fft.ifftshift(~mask, dim=(-2, -1)).to(amp.dtype)
    return amp, unknown


def window_shift(obj, sup, PAD, OBJ):
    """(dy, dx) of the 64 x 64 window that keeps a refined object: (0, 0) while the window centred in the grid
    (the model's frame) holds its whole support; else the window with the largest sum of the object (clamped at 0;
    an integral image over all integer offsets), among equal ones the one that centres the support's bounding box."""
    import torch

    if int(sup.sum()) == int(sup[PAD : PAD + OBJ, PAD : PAD + OBJ].sum()):
        return 0, 0
    o = obj.clamp(min=0).double()
    ii = torch.nn.functional.pad(o.cumsum(0).cumsum(1), (1, 0, 1, 0))
    w = (
        ii[OBJ:, OBJ:] - ii[:-OBJ, OBJ:] - ii[OBJ:, :-OBJ] + ii[:-OBJ, :-OBJ]
    )  # w[r0, c0]: the window at (r0, c0)
    m = float(w.max())
    if m <= 0:
        return 0, 0
    cand = torch.nonzero(w >= m * (1 - 1e-9)).double()
    rows, cols = torch.nonzero(sup.any(1)).double(), torch.nonzero(sup.any(0)).double()
    rc = (rows.min() + rows.max() + 1) / 2 - OBJ / 2
    cc = (cols.min() + cols.max() + 1) / 2 - OBJ / 2
    r0, c0 = (
        cand[int(torch.argmin((cand[:, 0] - rc) ** 2 + (cand[:, 1] - cc) ** 2))].long().tolist()
    )
    return r0 - PAD, c0 - PAD


def auto_batch(devices, h: int = 512, w: int = 512, n_seeds=None, free=None) -> int:
    """Refine's batch per GPU: PhaseRetrieval's ``OptimalBatchSize`` (the L2-cache batch if it fills two waves of
    thread blocks, else the smallest batch whose kernels outlast the kernel launch; at most ``n_seeds`` and what its 16
    arrays per start leave of the free memory). The smallest over the devices."""
    from phaseretrieval import OptimalBatchSize

    # ``free`` {device: bytes} (e.g. from nvidia-smi): no CUDA memory query, so a page visit makes no CUDA context
    return min(
        OptimalBatchSize(h, w, d, n_seeds=n_seeds, free_memory=(free or {}).get(d)) for d in devices
    )


def balanced_batch(batch: int, n: int, n_dev: int) -> int:
    """A batch of at most ``batch`` that gives every device as many batches (as PhaseRetrieval's ``_balanced``)."""
    nb = -(-n // batch)
    nb = max(n_dev, -(-nb // n_dev) * n_dev)
    return max(1, -(-n // nb))


def vram_batch(devices, h: int = 512, w: int = 512, fitted: bool = False) -> dict:
    """The most starts per batch that fit in each device's free GPU memory: (85 % of the free memory
    - the fixed part) / the memory per start. Free = the device's free memory (other processes, e.g. the VLM, counted)
    after this process's unused cache is released. At 512 x 512 a start takes 18-19 MiB (9-9.6 complex arrays of the
    grid, ShrinkWrap included); a fitted internal error's scoring after the iterations peaks at ~0.6 GiB whatever the
    batch; taken as 10 arrays and 64 MiB, or 12 arrays and ``VRAM_FIXED_FITTED`` (``vram_cap``).
    -> {device: cap (0: none fits), free GiB}."""
    import torch

    out = {}
    for d in devices:
        if not str(d).startswith("cuda"):
            out[str(d)] = {"cap": 1 << 30, "free_gib": None}
            continue
        torch.cuda.synchronize(d)
        with torch.cuda.device(d):
            torch.cuda.empty_cache()  # this process's unused cache back to the device: free = what a new batch can get
        free, _ = torch.cuda.mem_get_info(torch.device(d))
        out[str(d)] = {"cap": vram_cap(free, h, w, fitted), "free_gib": round(free / 2**30, 2)}
    return out


def vram_cap(free: float, h: int = 512, w: int = 512, fitted: bool = False) -> int:
    """The starts per batch that fit in ``free`` bytes (``vram_batch``; also the page's estimate from nvidia-smi)."""
    per = (12 if fitted else 10) * h * w * 8
    fixed = (VRAM_FIXED_FITTED if fitted else 64) * 2**20
    return max(0, int((0.85 * free - fixed) // per))


VRAM_FIXED_FITTED = 768  # MiB: the scoring of a fitted error's samples after the batch's arrays are freed (chunks of 32
# at 512 x 512 peak at ~0.6 GiB)


def refine(
    pattern,
    valid,
    user_mask,
    support64,
    init64,
    algorithm,
    params,
    n_iter,
    dev,
    init="model",
    n_seed=1,
    seed=0,
    init_shift=(0, 0),
    phase_ratio=0.0,
    devices=None,
    batch_size=None,
    fit_data=None,
    progress=None,
) -> dict:
    """One refinement trial: ``pattern`` (512 x 512 photons, centred), ``valid`` its measured bins, ``user_mask``
    the bins masked by hand (True = treated as unknown), ``support64`` (64 x 64 bool) in the window of
    ``init64`` (the model's output in the same placement); init: "model" (the Fourier phase of ``init64``) or
    "random" (``n_seed`` random starts); ``init_shift``: where ``init64`` lies relative to the
    model's frame (a shifted trial); ``phase_ratio``: with init "model", ``n_seed`` starts whose Fourier phases
    are those of ``init64`` plus uniform random phases in +-phase_ratio pi (1: the full range).
    the starts run in batches of ``batch_size`` (None: ``auto_batch``, balanced over the devices; at most
    ``vram_batch``, what fits in every device's free memory; a device without room for one start is left out), dealt
    out in turn over ``devices``
    (cuda devices of this process; None: ``dev``), one thread per device; the starting phases are drawn first, from one
    generator as before, so a seed gives the same starts whatever the devices and the batch size. A fitted internal
    error (``params["error"]`` in FITTED_ERRORS, with ``fit_data`` = (raw counts, measured bins, template)):
    PhaseRetrieval runs with R, and the current iterate of every start is sampled every ``fit_every`` iterations (and
    at the last check); each batch's samples are scored on its device (fitted <D>q / <RF>q as ``quality``) and every
    start keeps its sampled iterate of the lowest metric. ``progress(message)``: after each batch.
    -> per start: the iterate with the lowest error in its 64 x 64 window (objects), its support (supports), the
    window's shift (dy, dx) from the model's frame (shifts), the support pixels outside the window, the error
    (errors) and its path (paths: lists, None where not computed); seconds; parameters; devices (those left out: full);
    batch size, the auto (or asked) one, the free-memory cap and whether it limited the batch. On identical GPUs a
    start's result does not depend on the batch or the devices (up to float rounding in the errors)."""
    import copy
    import math

    import torch
    from phaseretrieval import PhaseRetrieval

    from k2rnn.physics import FFT2C as fft2c
    from k2rnn.physics import OBJ, PAD
    from k2rnn.physics import PadObject as pad_obj

    p = copy.deepcopy(DEFAULT_PARAMS)
    p.update({k: v for k, v in (params or {}).items() if k in DEFAULT_PARAMS})
    fitted, err_choice = p["error"] in FITTED_ERRORS, p["error"]
    if fitted:
        if fit_data is None:
            raise ValueError("a fitted internal error needs the raw counts (fit_data)")
        p["error"] = (
            "R"  # PhaseRetrieval's own error (its restarts from the best iterate); the fitted one is sampled
        )
    for k in SCHEDULES:
        if isinstance(p[k], list):
            p[k] = tuple(p[k]) if len(p[k]) > 2 else p[k][-1]  # one (0, value) row = a constant
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm}")
    p["algorithm"] = algorithm
    devs = [str(d) for d in (devices or [dev])]
    pat = torch.from_numpy(np.nan_to_num(np.asarray(pattern, np.float32)))[None, None]
    meas0 = torch.from_numpy(np.asarray(valid, bool) & ~np.asarray(user_mask, bool))[None, None]
    sup0 = torch.from_numpy(np.asarray(support64, np.float32))[None, None]
    H, W = pat.shape[-2:]
    many = init == "random" or phase_ratio > 0
    n = int(n_seed) if many else 1
    with GPU_LOCK:
        t0 = time.time()
        # the batch (asked for, else auto), at most what fits in every device's free memory (vram_batch: also the
        # fitted error's extra memory, which OptimalBatchSize's 16 arrays per start do not cover); auto: balanced over
        # the devices (each as many batches)
        vb = vram_batch(devs, H, W, fitted)  # first: it releases this process's unused cache
        dropped = [
            d for d in devs if vb[d]["cap"] < 1
        ]  # a GPU filled by others (e.g. the VLM, a step) is left out
        if len(dropped) == len(devs):
            raise RuntimeError("not enough free GPU memory for one start: " + ", ".join(
                f"{d} {v['free_gib']} GiB free" for d, v in vb.items()))  # fmt: skip
        devs = [d for d in devs if d not in dropped]
        cap = min(vb[d]["cap"] for d in devs)
        want = int(batch_size) if batch_size else auto_batch(devs, H, W, n)
        bs = max(1, min(n, want, cap))
        limited = cap < min(n, want)
        if not batch_size:
            bs = balanced_batch(bs, n, len(devs))
        nb = -(-n // bs)
        # the starting phases (angles, on the CPU), drawn as before the same starts whatever the split
        if init == "model":
            x0 = pad_obj(torch.from_numpy(np.array(init64, np.float32))[None, None].to(devs[0]))
            x0 = torch.roll(
                x0, tuple(int(v) for v in init_shift), (-2, -1)
            )  # a shifted trial at its place in the grid
            ang = torch.angle(fft2c(x0)).cpu()
            if phase_ratio > 0:  # warm starts with random phases in +-phase_ratio pi added
                g = torch.Generator(device="cpu").manual_seed(int(seed))
                # in place, in the original order of the operations ((r - 0.5) * 2 * pi * ratio, then + ang): the same
                # float32 roundings, so a recorded seed gives the same starts as before
                ang = (
                    torch.rand(n, 1, H, W, generator=g)
                    .sub_(0.5)
                    .mul_(2)
                    .mul_(math.pi)
                    .mul_(float(phase_ratio))
                    .add_(ang)
                )
        else:
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            ang = (
                torch.rand(n, 1, H, W, generator=g).mul_(2).mul_(math.pi)
            )  # in place (500 starts are 0.5 GB), the original order
        sw = bool(p.get("shrinkwrap"))
        R = {k: [None] * n for k in ("objects", "supports", "outside", "shifts", "errors", "paths")}
        done, errors_, dlock = [0], [], threading.Lock()

        # the starts' phase factors (model: polar on the device, random: on the CPU)
        def start_field(a_, d):
            if init == "model":
                ph = a_.to(d)
                return torch.fft.ifftshift(torch.polar(torch.ones_like(ph), ph), dim=(-2, -1))
            return torch.polar(torch.ones_like(a_), a_).to(d)

        def run_batch(d, s0, s1, amp, unknown, sup):
            phi = start_field(ang[s0:s1], d)
            it = PhaseRetrieval(amp, sup, unknown, **copy.deepcopy(p)).to(d)
            hist = []  # every ShrinkWrap support of the call, in order
            # bit-packed on the CPU
            hook = (
                it.shrink.register_forward_hook(
                    lambda m, i, o: hist.append(
                        np.packbits((o.detach() > 0).cpu().numpy(), axis=-1)
                    )
                )
                if sw
                else None
            )
            samples = {"iters": [], "objects": [], "supports": [], "shifts": [], "outside": []}
            if fitted:  # sample the iterate at the error checks (PhaseRetrieval itself unchanged)
                orig = it.getAmplitude  # noqa: F841 (used by capture)
                ei = max(1, int(p.get("error_interval", 1)))
                every = max(
                    1, int(p.get("fit_every", 10)) // ei
                )  # in error checks (a multiple of error_interval; 1 in the GUI)
                cs = {"depth": 0, "checks": 0}

                # the iterate (projected on the support) and the support in force, in each start's window
                def take(x, n_it):
                    xs = x[:, 0]
                    sp = (it.block.support > 0).expand(len(xs), -1, -1, -1)[:, 0]
                    sh = [window_shift(xs[b], sp[b], PAD, OBJ) for b in range(len(xs))]
                    win_ = lambda a, b, y, q: a[b, PAD + y : PAD + y + OBJ, PAD + q : PAD + q + OBJ]  # noqa: E731
                    samples["iters"].append(n_it)
                    samples["objects"].append(
                        torch.stack([win_(xs, b, y, q) for b, (y, q) in enumerate(sh)])
                        .float()
                        .cpu()
                        .numpy()
                    )
                    samples["supports"].append(
                        torch.stack([win_(sp, b, y, q) for b, (y, q) in enumerate(sh)])
                        .cpu()
                        .numpy()
                    )
                    samples["outside"].append(
                        [
                            int(sp[b].sum()) - int(win_(sp, b, y, q).sum())
                            for b, (y, q) in enumerate(sh)
                        ]
                    )
                    samples["shifts"].append([list(v) for v in sh])

                def capture(toggle=False, **kw):
                    top = cs["depth"] == 0 and not toggle
                    cs["depth"] += 1
                    try:
                        r = orig(toggle=toggle, **kw)
                        if top:
                            c = cs["checks"]
                            cs["checks"] += 1
                            n_it = min((c + 1) * ei - 1, int(n_iter) - 1)
                            if c % every == every - 1 or n_it == int(n_iter) - 1:
                                take(orig(toggle=True, **kw), n_it)
                        return r
                    finally:
                        cs["depth"] -= 1

                it.getAmplitude = capture
            try:
                with torch.no_grad():
                    out, path, state = it(int(n_iter), phi, continue_out=True, **copy.deepcopy(p))
            finally:  # also after a failure: no closure left on the module
                if fitted:
                    del it.getAmplitude  # the class's method again
                if hook is not None:
                    hook.remove()
            err = torch.nan_to_num(path, nan=math.inf).amin(dim=1)
            m_ = out.shape[0]
            sup_b = (sup > 0).expand(m_, -1, -1, -1).clone()
            if sw:
                # PhaseRetrieval returns the best iterate projected on the LAST support of ShrinkWrap, which may be a
                # later one than the support its error was measured with; each start's object is its best iterate
                # projected on the support in force at that iteration (the k-th update follows iteration k x interval - 1),
                # and that support is the trial's own
                pf = torch.nan_to_num(path, nan=math.inf)
                for b in range(m_):
                    n_best = int(
                        torch.nonzero(pf[b] <= err[b]).max()
                    )  # the last iteration at the minimum (as "le")
                    j = n_best // int(it.interval)  # updates before that iteration
                    if j > 0:
                        hb = hist[j - 1][b if hist[j - 1].shape[0] > 1 else 0]
                        sup_b[b] = torch.from_numpy(
                            np.unpackbits(hb, axis=-1, count=W).astype(bool)
                        ).to(sup_b.device)
                it.block.updateSupport(sup_b.to(sup.dtype))
                out = it.getAmplitude(z=state["z"], toggle=True)
            # every start's result: its iterate with the lowest error in a 64 x 64 window: the model's frame (the grid centre,
            # as methods.Refine) unless its support leaves it (ShrinkWrap); then object and support shifted alike
            shifts = [window_shift(out[b, 0].real, sup_b[b, 0], PAD, OBJ) for b in range(m_)]
            win = lambda a, b: a[
                b,
                0,
                PAD + shifts[b][0] : PAD + shifts[b][0] + OBJ,
                PAD + shifts[b][1] : PAD + shifts[b][1] + OBJ,
            ]  # noqa: E731
            objs = [win(out.real, b).float().cpu().numpy().astype(np.float32) for b in range(m_)]
            sups = [win(sup_b, b).cpu().numpy() for b in range(m_)]
            outs = [int(sup_b[b, 0].sum()) - int(sups[b].sum()) for b in range(m_)]
            errs = err.float().cpu().numpy().tolist()
            paths = [
                [None if not np.isfinite(v) else float(v) for v in pth]
                for pth in path.float().cpu().numpy()
            ]
            it = state = phi = out = path = sup_b = (
                None  # the batch's GPU arrays freed before the samples are scored
            )
            hist.clear()
            # each start keeps its sampled iterate of the lowest fitted metric
            if fitted and samples["iters"]:
                so, S = np.stack(samples["objects"]), len(samples["iters"])
                raw, meas, bg = fit_data
                # each start's samples scored on their own (chunks of its samples only): the fit's float32 values move by
                # ~1e-5 with what shares a chunk, which could flip a start's choice between near-tied samples, so a
                # start's best now depends on its own iterates only, whatever the batch and the devices
                M, DQ = np.full((S, m_), np.nan), np.full((S, m_), np.nan)
                for b in range(m_):
                    qs = [
                        q
                        for i in range(0, S, 32)
                        for q in _quality(so[i : i + 32, b], raw, meas, bg, d)
                    ]
                    M[:, b] = [q[FITTED_ERRORS[err_choice]] for q in qs]
                    DQ[:, b] = [q["dq"] for q in qs]
                # the lowest metric; ties by the lower <D>q, then the later iterate
                for b in range(m_):
                    mb = np.where(np.isfinite(M[:, b]), np.round(M[:, b], 4), np.inf)
                    db = np.where(np.isfinite(DQ[:, b]), np.round(DQ[:, b], 4), np.inf)
                    k = max(range(S), key=lambda s_: (-mb[s_], -db[s_], s_))
                    objs[b], sups[b], shifts[b], errs[b] = (
                        so[k, b],
                        samples["supports"][k][b],
                        samples["shifts"][k][b],
                        float(M[k, b]),
                    )
                    outs[b] = samples["outside"][k][b]
                    pth = [None] * int(n_iter)
                    for s_, it_ in enumerate(samples["iters"]):
                        pth[it_] = None if not np.isfinite(M[s_, b]) else float(M[s_, b])
                    paths[b] = pth
            for b, i in enumerate(range(s0, s1)):
                R["objects"][i], R["supports"][i], R["outside"][i], R["shifts"][i] = (
                    objs[b],
                    sups[b],
                    outs[b],
                    [int(v) for v in shifts[b]],
                )
                R["errors"][i], R["paths"][i] = float(errs[b]), paths[b]

        def worker(rank):  # the batches rank, rank + len(devs), ... on devs[rank]
            d = devs[rank]
            try:
                with torch.cuda.device(d) if d.startswith("cuda") else contextlib.nullcontext():
                    amp, unknown = _to_pr(pat.to(d), meas0.to(d))
                    sup = pad_obj(sup0.to(d))  # r-space: centred
                    for bi in range(rank, nb, len(devs)):
                        if errors_:
                            return
                        run_batch(d, bi * bs, min(n, (bi + 1) * bs), amp, unknown, sup)
                        with dlock:
                            done[0] += 1
                        if progress:
                            progress(f"batch {done[0]} / {nb} ({n} starts, {bs} per batch{f', limited by free GPU memory from {want}' if limited else ''}, "
                                     f"{len(devs)} GPU{'s' if len(devs) > 1 else ''}{f'; left out (full): {dropped}' if dropped else ''})")  # fmt: skip
            except Exception as e:  # noqa: BLE001
                errors_.append(e)

        tf32 = (
            torch.backends.cudnn.allow_tf32
        )  # off for the whole trial (PhaseRetrieval's ShrinkWrap switches it off
        torch.backends.cudnn.allow_tf32 = (
            False  # and back per call, which is not thread-safe across the workers)
        )
        try:
            if len(devs) == 1:
                worker(0)
            else:
                ths = [
                    threading.Thread(target=worker, args=(r,), daemon=True)
                    for r in range(min(len(devs), nb))
                ]
                for t_ in ths:
                    t_.start()
                for t_ in ths:
                    t_.join()
        finally:  # every batch's arrays are freed when it ends (the results are on the CPU); the allocator's
            # cache (~0.2 GiB per GPU, ~0.4 GiB with a fitted error) goes back to the devices for the other processes
            torch.backends.cudnn.allow_tf32 = tf32
            # a failed batch's frames (its GPU arrays) held by the exception's traceback
            if errors_:
                import gc
                import traceback

                for e_ in errors_:
                    traceback.clear_frames(e_.__traceback__)
                gc.collect()
            for d in devs:
                if d.startswith("cuda"):
                    with torch.cuda.device(d):
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
        if errors_:
            raise errors_[0]
    return {"objects": np.stack(R["objects"]).astype(np.float32), "errors": R["errors"], "paths": R["paths"],
            "supports": np.stack(R["supports"]), "support_outside": R["outside"], "shifts": R["shifts"],
            "seconds": time.time() - t0, "devices": devs, "devices_dropped": dropped, "batch_size": bs, "batch_asked": want,
            "batch_vram_cap": cap, "batch_limited": limited,
            "free_gib": {d: v["free_gib"] for d, v in vb.items()},
            "params": {**{k: list(v) if isinstance(v, tuple) else v for k, v in p.items()}, "error": err_choice}}  # fmt: skip


def align_stack(stack: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Images (N, 64, 64) aligned to the first: per image the integer shift and the twin (point reflection,
    equivalent for a real object) with the largest cross-correlation with the first (zero padded, not circular);
    shifted with zero fill. -> aligned stack, [{shift, twin}]."""
    from scipy.ndimage import shift as nd_shift

    x = np.asarray(stack, np.float64)
    n = x.shape[-1]
    ref = np.fft.rfft2(x[0], (2 * n, 2 * n))
    out, how = [x[0]], [{"shift": [0, 0], "twin": False}]
    for im in x[1:]:
        best = None
        for twin in (False, True):
            y = im[::-1, ::-1] if twin else im
            cc = np.fft.irfft2(ref * np.conj(np.fft.rfft2(y, (2 * n, 2 * n))), (2 * n, 2 * n))
            k = np.unravel_index(int(np.argmax(cc)), cc.shape)
            d = [
                int(v) if v < n else int(v) - 2 * n for v in k
            ]  # the shift that puts y on the reference
            if best is None or cc[k] > best[0]:
                best = (cc[k], twin, d, y)
        _, twin, d, y = best
        out.append(nd_shift(y, d, order=0, mode="constant", cval=0.0))
        how.append({"shift": d, "twin": bool(twin)})
    return np.stack(out).astype(np.float32), how


def combine_images(stack: np.ndarray, how: str) -> np.ndarray:
    """One object from aligned images (N, 64, 64): "mean" arithmetic, "geo" geometric (of the values clipped at
    1e-3 of the largest mean value), "lowrank" the rank-1 approximation (largest singular component, its mean
    weight; the sign that makes it positive)."""
    x = np.asarray(stack, np.float64)
    if how == "mean":
        return x.mean(0).astype(np.float32)
    if how == "geo":
        eps = 1e-3 * max(float(x.mean(0).max()), 1e-12)
        return np.exp(np.log(np.clip(x, eps, None)).mean(0)).astype(np.float32)
    if how == "lowrank":
        X = x.reshape(len(x), -1)
        u, sv, vt = np.linalg.svd(X, full_matrices=False)
        img = sv[0] * float(u[:, 0].mean()) * vt[0]
        img = img if img.sum() >= 0 else -img
        return img.reshape(x.shape[1:]).astype(np.float32)
    raise ValueError(f"unknown combination {how}")


def trial_parent(t: dict):
    """The trial a trial started from, None for the others."""
    if t.get("parent") is not None:
        return int(t["parent"])
    init = str(t.get("init", ""))
    return int(init.split(":")[1]) if init.startswith("trial:") else None


STORE_LOCK = threading.RLock()  # a hit's trials: read-modify-write under one lock


def _thin(path, n: int = 400) -> list:
    """An error path for the store: at most about n values, each the lowest of its bin."""
    vals = [None if v is None or not np.isfinite(v) else float(v) for v in path]
    step = max(1, -(-len(vals) // n))  # ceil: at most n values
    out = []
    for i in range(0, len(vals), step):
        b = [v for v in vals[i : i + step] if v is not None]
        out.append(min(b) if b else None)
    return out


def _dump(path, obj):
    """A JSON file written whole or not at all (tmp + replace)."""
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, default=float)
    os.replace(path + ".tmp", path)


class RefineStore:
    """Trials of a hit kept on disk until they are removed: <dir>/<key>/{mask*.npy, support*.npy (the working
    arrays per binning), trials.json (every trial's parameters, metrics and lineage), final.json, trial_<n>.npy (its
    object), trial_<n>_support.npy (its own support), trial_<n>_best.npy (the aligned best N seeds, if kept),
    trial_<n>_init_support.npy and trial_<n>_mask.npy (the support and pattern mask it started from)}."""

    def __init__(self, base: str):
        self.base = base

    def dir(self, key: str, create: bool = True) -> str:
        """The hit's folder."""
        k = str(key)
        if (
            not k
            or any(c in k for c in "/\\\0")
            or k.startswith(".")
            or ".." in k
            or not all(k.split("|"))
        ):
            raise ValueError(f"not a hit key: {key!r}")
        d = os.path.join(self.base, k.replace("|", "_"))
        if create:
            os.makedirs(d, exist_ok=True)
        return d

    def trials(self, key: str) -> list[dict]:
        f = os.path.join(self.dir(key, create=False), "trials.json")
        return json.load(open(f)) if os.path.exists(f) else []

    def add(self, key: str, res: dict, meta: dict) -> dict:
        with STORE_LOCK:
            return self._add(key, res, meta)

    def _add(self, key: str, res: dict, meta: dict) -> dict:
        d = self.dir(key)
        tr = self.trials(key)
        cf = os.path.join(
            d, "counter.json"
        )  # a removed trial's number is not given again (stale thumbnails, exports)
        last = json.load(open(cf)).get("last", 0) if os.path.exists(cf) else 0
        n = max([t["n"] for t in tr] + [last], default=0) + 1
        _dump(cf, {"last": n})
        np.save(os.path.join(d, f"trial_{n}.npy"), res["object"])
        # the trial's own support (ShrinkWrap: the one of its best iterate)
        if res.get("support") is not None:
            np.save(os.path.join(d, f"trial_{n}_support.npy"), np.asarray(res["support"], bool))
        if res.get("best_images") is not None:  # the best N starts, aligned to the best
            np.save(
                os.path.join(d, f"trial_{n}_best.npy"), np.asarray(res["best_images"], np.float32)
            )
        # the working support the trial started from (64 x 64)
        if res.get("init_support") is not None:
            np.save(
                os.path.join(d, f"trial_{n}_init_support.npy"),
                np.asarray(res["init_support"], bool),
            )
        # the pattern mask it used (512 x 512; True = treated as unknown)
        if res.get("mask") is not None:
            np.save(os.path.join(d, f"trial_{n}_mask.npy"), np.asarray(res["mask"], bool))
        t = {"n": n, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "error": res["error"], "seconds": res["seconds"],
             "path": _thin(res["path"]), **meta}  # fmt: skip
        tr.append(t)
        _dump(os.path.join(d, "trials.json"), tr)
        return t

    def object(self, key: str, n: int) -> np.ndarray:
        return np.load(os.path.join(self.dir(key, create=False), f"trial_{int(n)}.npy"))

    def support(self, key: str, n: int):
        """A trial's own support (64 x 64 bool), None if not stored."""
        f = os.path.join(self.dir(key, create=False), f"trial_{int(n)}_support.npy")
        return np.load(f) if os.path.exists(f) else None

    def trial_array(self, key: str, n: int, name: str):
        """A trial's stored input or result array, None if not stored."""
        f = os.path.join(self.dir(key, create=False), f"trial_{int(n)}_{name}.npy")
        return np.load(f) if os.path.exists(f) else None

    def best_images(self, key: str, n: int):
        """The aligned best N images of a trial, None if not kept."""
        f = os.path.join(self.dir(key, create=False), f"trial_{int(n)}_best.npy")
        return np.load(f) if os.path.exists(f) else None

    def descendants(self, key: str, n: int) -> list[int]:
        """The trials that started from trial n, directly or through others."""
        tr = self.trials(key)
        out, todo, seen = [], [int(n)], {int(n)}
        while todo:
            m = todo.pop()
            kids = [t["n"] for t in tr if trial_parent(t) == m and t["n"] not in seen]
            seen.update(kids)
            out += kids
            todo += kids
        return sorted(out)

    def final(self, key: str):
        """The trial chosen as the hit's final image (None: the k2rNN output)."""
        f = os.path.join(self.dir(key, create=False), "final.json")
        return json.load(open(f)).get("n") if os.path.exists(f) else None

    def set_final(self, key: str, n) -> None:
        if n not in (None, "model") and not any(t["n"] == int(n) for t in self.trials(key)):
            raise ValueError(f"{key} has no trial #{n}")  # a final always names an existing trial
        with STORE_LOCK:
            _dump(
                os.path.join(self.dir(key), "final.json"),
                {"key": key, "n": None if n in (None, "model") else int(n)},
            )

    def final_image(self, key: str):
        n = self.final(key)
        if n is None:
            return None
        f = os.path.join(self.dir(key, create=False), f"trial_{int(n)}.npy")
        return np.load(f) if os.path.exists(f) else None

    def keys_with_trials(self) -> list[str]:
        """The hits with at least one trial (their folders: the key with "|" -> "_"; series, run, shot from the right)."""
        out = []
        if os.path.isdir(self.base):
            for d in sorted(os.listdir(self.base)):
                f = os.path.join(self.base, d, "trials.json")
                if os.path.exists(f) and json.load(open(f)):
                    fk = os.path.join(self.base, d, "final.json")
                    key = json.load(open(fk)).get("key") if os.path.exists(fk) else None
                    out.append(key or "|".join(d.rsplit("_", 2)))
        return out

    def n_trials(self, key: str) -> int:
        f = os.path.join(self.dir(key, create=False), "trials.json")
        return len(json.load(open(f))) if os.path.exists(f) else 0

    def finals(self) -> dict:
        """All the hits with a chosen final trial: {key: n}."""
        out = {}
        if os.path.isdir(self.base):
            for d in os.listdir(self.base):
                f = os.path.join(self.base, d, "final.json")
                if os.path.exists(f):
                    x = json.load(open(f))
                    if x.get("n") is not None:
                        out[x["key"]] = x["n"]
        return out

    def remove(self, key: str, n: int | None = None) -> None:
        with STORE_LOCK:
            self._remove(key, n)

    def _remove(self, key: str, n: int | None = None) -> None:
        d = self.dir(key)
        tr = self.trials(key)
        # a trial with descendants stays (their origin)
        if n is not None and self.descendants(key, n):
            ds = self.descendants(key, n)
            raise ValueError(f"trial #{int(n)} is the start of trial{'s' if len(ds) > 1 else ''} "
                             f"{', '.join('#' + str(x) for x in ds)}: remove {'them' if len(ds) > 1 else 'it'} first")  # fmt: skip
        keep = [] if n is None else [t for t in tr if t["n"] != int(n)]
        if self.final(key) is not None and (n is None or self.final(key) == int(n)):
            self.set_final(key, None)  # the chosen final trial removed: back to the k2rNN output
        for t in tr:
            if t not in keep:
                for f in [os.path.join(d, f"trial_{t['n']}.npy")] + [
                    os.path.join(d, f"trial_{t['n']}_{x}.npy")
                    for x in ("support", "best", "init_support", "mask")
                ]:
                    if os.path.exists(f):
                        os.remove(f)
        _dump(os.path.join(d, "trials.json"), keep)

    def array(self, key: str, name: str, default=None):
        f = os.path.join(self.dir(key, create=False), f"{name}.npy")
        return np.load(f) if os.path.exists(f) else default

    def save_array(self, key: str, name: str, a) -> None:
        f = os.path.join(self.dir(key), f"{name}.npy")
        with STORE_LOCK:  # atomic (a reader never sees half an array)
            np.save(f + ".tmp.npy", np.asarray(a))
            os.replace(f + ".tmp.npy", f)


# ---------- run viewer ---------------------------------------------------------------------------------------------
FRAME_BUDGET_GB = 16.0  # raw frames of cached runs kept in memory (oldest dropped first; raw-only runs keep theirs)


def write_viewer_cache(path: str, run: dict, crops: dict, centre, binning: int) -> None:
    """The run viewer's own cache of one run (never read by the pipeline): the model input in photons per bin
    (float32, Bitshuffle-LZ4) and its valid mask at ``centre`` / ``binning``, the full-frame shot statistics and the
    viewer's calibration (gain, cut, module offsets, saturation)."""
    import h5py
    import hdf5plugin

    ids = sorted(crops)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with h5py.File(tmp, "w") as h:
        h["shot"] = np.array(ids, np.int32)
        h.create_dataset("crop", data=np.stack([np.nan_to_num(crops[i][0]) for i in ids]).astype(np.float32),
                         chunks=(1, *crops[ids[0]][0].shape), **hdf5plugin.Bitshuffle(cname="lz4"))  # fmt: skip
        h.create_dataset(
            "mask", data=np.stack([crops[i][1] for i in ids]).astype(np.uint8), compression="lzf"
        )
        h["lit"] = np.array([run["lit"][i] for i in ids], np.int64)
        h["photons"] = np.array([run["photons"][i] for i in ids], np.float64)
        h.attrs.update(series=run["series"], run=int(run["run"]), centre=[float(x) for x in centre], binning=int(binning),
                       gain=float(run["gain"]), gain_source=run["gain_source"], cut=float(run["cut"]),
                       offsets=[float(x) for x in run.get("offsets") or []],
                       saturation=np.nan if run.get("saturation") is None else float(run["saturation"]),
                       written=time.strftime("%Y-%m-%d %H:%M:%S"), lit_unit="pixels",
                       note="CDI Workbench run viewer cache (its own calibration; not read by the pipeline)")  # fmt: skip
    os.replace(tmp, path)


def read_viewer_cache(path: str) -> dict:
    import h5py

    with h5py.File(path, "r") as h:
        ids = [int(x) for x in h["shot"][()]]
        crop, mask = h["crop"][()], h["mask"][()].astype(bool)
        a = dict(h.attrs)
        out = {"ids": ids, "crops": {i: (np.where(m, c, 0.0).astype(np.float32), m) for i, c, m in zip(ids, crop, mask)},
               "lit": [int(x) for x in h["lit"][()]], "photons": [float(x) for x in h["photons"][()]]}  # fmt: skip
    sat = float(a.get("saturation", np.nan))
    out.update(centre=[float(x) for x in a["centre"]], binning=int(a["binning"]), gain=float(a["gain"]),
               gain_source=f"run viewer cache ({a.get('gain_source', '')})", cut=float(a["cut"]),
               offsets=[float(x) for x in a.get("offsets", [])], saturation=None if np.isnan(sat) else sat,
               written=str(a.get("written", "")))  # fmt: skip
    return out


class RunView:
    """One or several runs kept in memory for the viewer. A run comes from the photon cache (steps 3a / 3b, the
    pipeline's calibration), else from the run viewer's own cache, else from the raw files (workbench.lib.onsite).
    Cached runs give the model input at once; their raw frames (full frame, other binnings / centres, automatic
    centre) are read only on request (``load_frames``). Shots are numbered globally (``items``: (run index, shot
    number)); the shot number is the run's own (acquisition order, as the index)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"status": "idle"}
        self.runs, self.items, self.gen = [], [], 0

    # -- reading
    def load(
        self,
        runs,
        gain=None,
        cut=None,
        saturation=None,
        saturation_unit="raw",
        cache_dir=None,
        viewer_dir=None,
        source="auto",
        frames=False,
        save=False,
        save_centre=None,
        save_binning=2,
    ) -> None:
        """runs: [(series, run)]; source: "auto" (main cache, run viewer cache, raw files) or "raw"; frames: also
        read the raw frames of cached runs; save: write the runs read from the raw files to the run viewer cache
        (model input at ``save_centre`` / ``save_binning``)."""
        with self.lock:
            self.gen += 1
            gen = self.gen
            self.runs, self.items = [], []
            self.state = {"status": "reading", "runs": [], "progress": 0.0, "n_runs": len(runs)}
            self.opts = dict(gain=gain, cut=cut, saturation=saturation, saturation_unit=saturation_unit,
                             viewer_dir=viewer_dir, save=save, save_centre=save_centre, save_binning=save_binning)  # fmt: skip
        t0 = time.time()
        errors = []
        for k, (series, run) in enumerate(runs):
            if gen != self.gen:
                return  # a newer load
            try:
                R = self._read_run(series, int(run), cache_dir, viewer_dir, source, gen,
                                   lambda f, k=k: self._progress(gen, (k + f) / len(runs)))  # fmt: skip
            except Exception as e:  # noqa: BLE001
                errors.append(f"{series} run {run}: {type(e).__name__}: {e}")
                continue
            with self.lock:
                if gen != self.gen:
                    return
                ri = len(self.runs)
                self.runs.append(R)
                self.items += [(ri, i) for i in R["ids"]]
        with self.lock:
            if gen != self.gen:
                return
            if not self.runs:
                self.state = {"status": "error", "error": "; ".join(errors) or "no runs"}
                return
            self.state = {
                "status": "ready",
                "errors": errors,
                "seconds": time.time() - t0,
                "progress": 1.0,
            }
            self._refresh()
        if frames:
            for ri, R in enumerate(list(self.runs)):
                if R["frames"] is None and gen == self.gen:
                    self.load_frames(ri)

    def _progress(self, gen, f):
        with self.lock:
            if gen == self.gen and self.state.get("status") == "reading":
                self.state["progress"] = float(f)

    def _read_run(self, series, run, cache_dir, viewer_dir, source, gen, progress) -> dict:
        from workbench.lib import onsite as O

        t0 = time.time()
        g0, c0 = O.default_gain_and_cut()
        base = {"series": series, "run": run, "frames": None, "frames_loading": False, "frames_progress": 0.0,
                "frames_error": None, "offsets": None, "saturation": None}  # fmt: skip
        name = f"{series}_{int(run):05d}.h5"
        cf = os.path.join(cache_dir, name) if cache_dir else None
        o = self.opts
        if (
            source == "auto"
            and cf
            and os.path.exists(cf)
            and (o["gain"] not in (None, "") or g0 is not None)
        ):
            import h5py

            from workbench.steps.cache_io import binnings, read_shots

            gc = float(o["gain"]) if o["gain"] not in (None, "") else g0
            b = (
                int(o["save_binning"]) if int(o["save_binning"]) in binnings(cf) else 2
            )  # the page's binning if cached
            img, msk, keys = read_shots(cf, gc, b)
            with h5py.File(cf, "r") as h:
                bc = [float(x) for x in h.attrs.get("beam_centre", [np.nan, np.nan])]
            ids = [int(k[2]) for k in keys]
            return {**base, "source": "cache", "ids": ids, "cached": {"centre": bc, "binning": b, "kind": "cache",
                    "crops": {i: (im, mk) for im, mk, i in zip(img, msk, ids)}},
                    "lit": {i: int((im > 0.5).sum()) for im, i in zip(img, ids)}, "lit_unit": "bins",
                    "photons": {i: float(im.sum()) for im, i in zip(img, ids)}, "gain": gc,
                    "gain_source": "pipeline" if o["gain"] in (None, "") else "user", "cut": c0,
                    "saturation": self._saturation(gc), "seconds": time.time() - t0}  # fmt: skip
        vf = os.path.join(viewer_dir, name) if viewer_dir else None
        if source == "auto" and vf and os.path.exists(vf):
            v = read_viewer_cache(vf)
            return {**base, "source": "viewer cache", "ids": v["ids"], "lit_unit": "pixels",
                    "cached": {"centre": v["centre"], "binning": v["binning"], "kind": "viewer cache", "crops": v["crops"]},
                    "lit": dict(zip(v["ids"], v["lit"])), "photons": dict(zip(v["ids"], v["photons"])),
                    "gain": v["gain"], "gain_source": v["gain_source"], "cut": v["cut"], "offsets": v["offsets"],
                    "saturation": v["saturation"], "written": v["written"], "seconds": time.time() - t0}  # fmt: skip
        R = {**base, "source": "raw", "cached": None}
        self._read_frames(R, progress)
        R["ids"] = list(range(len(R["frames"])))
        R["lit"] = {i: int(np.nansum(f > 0.5)) for i, f in enumerate(R["frames"])}
        R["photons"] = {i: float(np.nansum(np.clip(f, 0, None))) for i, f in enumerate(R["frames"])}
        R["lit_unit"], R["seconds"] = "pixels", time.time() - t0
        if o["save"] and o["viewer_dir"]:  # the run viewer's own cache (checkbox "save the runs")
            try:
                b = int(o["save_binning"])
                crops = {
                    i: O.binned_crop(f, o["save_centre"], b) for i, f in enumerate(R["frames"])
                }
                write_viewer_cache(
                    os.path.join(o["viewer_dir"], name), R, crops, o["save_centre"], b
                )
                R["saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
            except Exception as e:  # noqa: BLE001
                R["save_error"] = f"{type(e).__name__}: {e}"
        return R

    def _read_frames(self, R, progress) -> None:
        """The raw frames of run R in photons (the run's gain: the pipeline's, the one entered, the viewer cache's or
        estimated from the run)."""
        from workbench.lib import onsite as O

        o = self.opts
        d, items = O.run_shots(R["series"], R["run"])
        mods = []
        for i in range(0, len(items), 8):
            mods += O.read_modules(d, items[i : i + 8])
            progress(0.8 * len(mods) / len(items))
        off = O.module_offsets(mods)
        # a raw run: the gain entered, else the pipeline's, else estimated from the run
        if R.get("gain") is None:
            g0, c0 = O.default_gain_and_cut()
            if o["gain"] not in (None, ""):
                R["gain"], R["gain_source"] = float(o["gain"]), "user"
            elif g0 is not None:
                R["gain"], R["gain_source"] = g0, "pipeline"
            else:
                g0, s0 = O.estimate_gain(mods, off)
                R["gain"], R["gain_source"], c0 = g0, "estimated from the run", 10 * s0
            R["cut"] = c0 if o["cut"] in (None, "") else float(o["cut"])
            R["saturation"] = self._saturation(R["gain"])
        R["offsets"] = [float(x) for x in off]
        R["frames"] = [O.photon_frame(m, off, R["gain"], R["cut"], R["saturation"]) for m in mods]
        progress(1.0)

    def _saturation(self, gain):
        """The configured saturation threshold in raw units (None: no saturation mask)."""
        sat = self.opts["saturation"]
        if sat in (None, ""):
            return None
        return float(sat) * gain if self.opts["saturation_unit"] == "photon" else float(sat)

    def load_frames(self, ri: int) -> None:
        """The raw frames of a cached run (on request); frames of other cached runs are dropped beyond
        FRAME_BUDGET_GB (oldest first)."""
        R = self.runs[int(ri)]
        if R["frames"] is not None or R["frames_loading"]:
            return
        gen = self.gen
        R.update(frames_loading=True, frames_error=None, frames_progress=0.0)
        self._refresh()

        def prog(f):
            R["frames_progress"] = float(f)

        try:
            self._read_frames(R, prog)
            R["frames_time"] = time.time()
            if gen == self.gen:
                self._budget(int(ri))
        except Exception as e:  # noqa: BLE001
            R["frames_error"] = f"{type(e).__name__}: {e}"
        finally:
            R["frames_loading"] = False
            with self.lock:
                if gen == self.gen:
                    self._refresh()

    def _budget(self, keep: int) -> None:
        def gb(R):
            return sum(f.nbytes for f in R["frames"]) / 1024**3 if R["frames"] is not None else 0.0

        cached = sorted((R.get("frames_time", 0), j) for j, R in enumerate(self.runs)
                        if R["cached"] and R["frames"] is not None and j != keep)  # fmt: skip
        total = sum(gb(R) for R in self.runs if R["cached"])
        for _, j in cached:
            if total <= FRAME_BUDGET_GB:
                break
            total -= gb(self.runs[j])
            self.runs[j]["frames"] = None

    def _refresh(self) -> None:
        """The state's per-run and per-shot lists from ``runs`` / ``items`` (call with the lock held)."""
        runs = []
        for R in self.runs:
            runs.append({k: R.get(k) for k in ("series", "run", "source", "gain", "gain_source", "cut", "offsets",
                                                "saturation", "seconds", "written", "saved", "save_error",
                                                "frames_loading", "frames_progress", "frames_error", "lit_unit")})  # fmt: skip
            runs[-1].update(frames=R["frames"] is not None, shots=len(R["ids"]),
                            cache_centre=R["cached"]["centre"] if R["cached"] else None,
                            cache_binning=R["cached"]["binning"] if R["cached"] else None)  # fmt: skip
        self.state.update(runs=runs, shots=len(self.items), run_of=[ri for ri, _ in self.items],
                          shot_ids=[sid for _, sid in self.items],
                          lit=[self.runs[ri]["lit"][sid] for ri, sid in self.items],
                          photons=[self.runs[ri]["photons"][sid] for ri, sid in self.items])  # fmt: skip

    def status(self) -> dict:
        with self.lock:
            if self.state.get("status") == "ready":
                self._refresh()  # the frames' progress
            elif self.state.get("status") == "reading":
                self.state["runs"] = [{"series": R["series"], "run": R["run"]} for R in self.runs]
            return json.loads(json.dumps(self.state, default=float))

    # -- per shot (global index i)
    def run_of(self, i: int) -> dict:
        return self.runs[self.items[int(i)][0]]

    def shot(self, i: int) -> int:
        return int(self.items[int(i)][1])

    def frame(self, i: int):
        R = self.run_of(i)
        if R["frames"] is None:
            what = (
                "are loading"
                if R["frames_loading"]
                else "are not loaded (the run's 'load the raw frames' button below)"
            )
            raise RuntimeError(f"the raw frames of {R['series']} run {R['run']} {what}")
        return R["frames"][self.shot(i)]

    def auto_centre(self, nominal, top=5, i=0):
        from workbench.lib import onsite as O

        R = self.run_of(i)
        if R["frames"] is None:
            raise RuntimeError(f"the automatic centre needs the raw frames of {R['series']} run {R['run']} "
                               "(the run's 'load the raw frames' button below)")  # fmt: skip
        c, rows = O.auto_centre(R["frames"], nominal, top=top)
        return {"centre": c, "shots": rows, "series": R["series"], "run": R["run"]}

    def crop(self, i: int, centre, binning: int, with_source=False):
        """The model input of shot i: from the run's cache (the photon cache: identical to step 6's input; or the viewer's)
        when the binning and the centre are the cache's, else from the raw frame."""
        from workbench.lib import onsite as O

        R, sid = self.run_of(i), self.shot(i)
        c = R["cached"]
        if (
            c
            and int(binning) == c["binning"]
            and sid in c["crops"]
            and np.allclose(centre, c["centre"], atol=1e-6)
        ):
            out, src = c["crops"][sid], c["kind"]
        else:
            out, src = O.binned_crop(self.frame(i), centre, int(binning)), "raw"
        return (*out, src) if with_source else out
