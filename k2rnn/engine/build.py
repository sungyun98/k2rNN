"""Build the optimized FP16 TensorRT engine of a k2rNN or k2rNN-S model.

Steps (`BuildOptimizedEngine` runs them all):

1. **Export** (`k2rnn.engine.export.ExportOnnx`): the model as one FP32 ONNX graph without FFTs
   or complex tensors, the physics nodes named ``physics/...``, the nodes of each spectral branch
   ``spectral/<k>/...``.
2. **Mixed precision** (`MixedPrecisionOnnx`): FP16 everywhere except the physics and every node
   whose output exceeds ``data_max`` (512) on the calibration patterns (e.g. the raw photon
   counts), with NVIDIA ModelOpt's ONNX autocast. The calibration patterns are the 4 brightest
   (most photons) of 512 patterns of diffraction model V2 from the training split, generator
   seed 7000 (`CalibrationPatterns`, `BrightestPatterns`); only the value ranges matter.
3. **Plugins** (`InsertSpectralPlugins`): each spectral branch (its matrix FFTs and its 1 x 1
   mixing) replaced by one ``k2rnn::spectral_branch`` plugin node (`k2rnn.engine.plugin`: FFTs
   with FP16 butterflies and a fused mixing kernel).
4. **Engine** (`BuildEngine`): strongly typed (the precisions of the ONNX graph), TF32 off (the
   physics in true FP32), batch sizes 1 to ``max_batch`` with the kernels tuned for
   ``opt_batch`` (3 for k2rNN, 8 for k2rNN-S: the batch sizes of the highest throughput).

Engines are specific to the TensorRT version and the GPU architecture they were built with.
"""

from __future__ import annotations

import collections
import os
import re
import tempfile
import time
from collections.abc import Callable

import numpy as np
import torch

from ..model import K2rNN, LoadModel
from .export import PHYSICS, SPECTRAL, ExportOnnx

__all__ = [
    "BrightestPatterns",
    "BuildEngine",
    "BuildOptimizedEngine",
    "CalibrationPatterns",
    "DefaultOptBatch",
    "InsertSpectralPlugins",
    "MixedPrecisionOnnx",
]

CALIBRATION_SEED = 7000  # generator seed of the calibration patterns (training split)
CALIBRATION_PATTERNS = 512
AUTOCAST_PATTERNS = 4  # the brightest calibration patterns used for the value ranges
DATA_MAX = 512.0  # nodes with larger outputs stay in FP32


def DefaultOptBatch(model: K2rNN) -> int:
    """Batch size the engine kernels are tuned for: 3 for k2rNN, 8 for k2rNN-S."""
    return 3 if model.config.patch == 8 else 8


# ---- calibration patterns --------------------------------------------------------------------
def CalibrationPatterns(
    data_root: str,
    mask_root: str,
    n: int = CALIBRATION_PATTERNS,
    seed: int = CALIBRATION_SEED,
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the calibration patterns (diffraction model V2, training split).

    Parameters
    ----------
    data_root, mask_root : str
        Directories of the sources (see `k2rnn.diffraction.SimulationSource`).
    n : int
        Number of patterns, simulated in batches of 64 from one generator.
    seed : int
        Generator seed (7000: disjoint from the training stream, the validation and the test
        sets).
    device : str or torch.device
        Device of the simulation.

    Returns
    -------
    data, mask : numpy.ndarray
        ``(n, 1, 512, 512)`` float32: masked patterns in photon counts and the 0/1 masks.
    """
    from ..diffraction import DiffractionModelV2Config, Simulate, SimulationSource

    src = SimulationSource("train", data_root, mask_root, device)
    g = torch.Generator(device=src.device).manual_seed(seed)
    xs, ms = [], []
    for s in range(0, n, 64):
        x, m, _, _ = Simulate(min(64, n - s), src, DiffractionModelV2Config(), g)
        xs.append(x.float().cpu().numpy())
        ms.append(m.float().cpu().numpy())
    return np.concatenate(xs), np.concatenate(ms)


def BrightestPatterns(
    data: np.ndarray, mask: np.ndarray, k: int = AUTOCAST_PATTERNS
) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` patterns with the most measured photons (float32 data and 0/1 masks)."""
    data, mask = np.asarray(data, np.float32), np.asarray(mask, np.float32)
    top = np.argsort(-(data * mask).sum(axis=(1, 2, 3)))[:k]
    return data[top], mask[top]


# ---- mixed precision -------------------------------------------------------------------------
def MixedPrecisionOnnx(
    src: str, dst: str, data: np.ndarray, mask: np.ndarray, data_max: float = DATA_MAX
) -> None:
    """Convert an exported FP32 ONNX graph to FP16 with FP32 physics (ModelOpt autocast).

    Parameters
    ----------
    src, dst : str
        FP32 ONNX graph from `ExportOnnx` and the output graph.
    data, mask : numpy.ndarray
        Calibration patterns ``(k, 1, 512, 512)`` (float32, 0/1 masks), run through the graph
        in one batch to find the value range of every node (e.g. `BrightestPatterns`).
    data_max : float
        Nodes whose outputs exceed this magnitude stay in FP32.
    """
    import onnx
    import onnxruntime
    from modelopt.onnx.autocast import convert_to_mixed_precision

    onnxruntime.preload_dlls()  # CUDA and cuDNN of the NVIDIA wheels for the CUDA provider
    with tempfile.TemporaryDirectory() as tmp:
        cal = os.path.join(tmp, "calibration.npz")
        np.savez(cal, data=np.asarray(data, np.float32), mask=np.asarray(mask, np.float32))
        converted = convert_to_mixed_precision(
            onnx_path=src,
            low_precision_type="fp16",
            calibration_data=cal,
            nodes_to_exclude=[rf"^{PHYSICS}/.*"],
            data_max=data_max,
            keep_io_types=True,
            providers=[f"cuda:{torch.cuda.current_device()}", "cpu"],
        )
    onnx.save(converted, dst)


# ---- plugin rewrite --------------------------------------------------------------------------
def _Between(nodes: list) -> list:
    """Nodes outside ``nodes`` on a path from one of them to another (e.g. the Split after the
    mixing and the Casts inserted by autocast)."""
    inside = {id(n) for n in nodes}

    def Reach(start: list, step: Callable) -> dict:
        seen, todo = {}, list(start)
        while todo:
            n = todo.pop()
            if id(n) in seen or id(n) in inside:
                continue
            seen[id(n)] = n
            todo += step(n)
        return seen

    def Next(n) -> list:
        return [c for t in n.outputs for c in t.outputs]

    def Prev(n) -> list:
        return [t.inputs[0] for t in n.inputs if t.inputs]

    fwd = Reach([c for n in nodes for c in Next(n)], Next)
    bwd = Reach([p for n in nodes for p in Prev(n)], Prev)
    return [fwd[k] for k in fwd.keys() & bwd.keys()]


def InsertSpectralPlugins(src: str, dst: str) -> dict[str, int]:
    """Replace every spectral branch of a mixed-precision graph by one plugin node.

    Each branch (the nodes ``spectral/<k>/...`` and the nodes between them) becomes one
    ``k2rnn::spectral_branch`` node with the weights and biases of its two 1 x 1 convolutions
    as attributes (as stored in ``src``, i.e. FP16-rounded weights), its input and output of
    the input's type (a Cast restores the type of the branch output in ``src`` if it differs).

    Returns
    -------
    dict of str to int
        Number of branches per (input type, output type).
    """
    import onnx
    import onnx_graphsurgeon as gs

    graph = gs.import_onnx(onnx.load(src))
    branches = collections.defaultdict(list)
    for n in graph.nodes:
        m = re.match(rf"^{SPECTRAL}/(\d+)/", n.name)
        if m:
            branches[int(m.group(1))].append(n)
    if not branches:
        raise ValueError(f"no spectral branch in {src}")
    kinds = collections.Counter()
    for k, nodes in sorted(branches.items()):
        extra = _Between(nodes)
        if any(n.op not in ("Split", "Cast") for n in extra):
            raise ValueError(f"branch {k}: unexpected nodes {[n.op for n in extra]}")
        nodes = nodes + extra
        inside = {id(n) for n in nodes}
        convs = [n for n in nodes if n.op == "Conv"]
        ops = collections.Counter(n.op for n in nodes)
        if len(convs) != 2 or ops["Gelu"] != 1:
            raise ValueError(f"branch {k}: not a spectral branch ({dict(ops)})")

        def Outside(t, inside: set = inside) -> bool:
            return not t.inputs or id(t.inputs[0]) not in inside

        def Constant(t) -> bool:
            return isinstance(t, gs.Constant) or (t.inputs and t.inputs[0].op == "Constant")

        xin = {t.name: t for n in nodes for t in n.inputs if Outside(t) and not Constant(t)}
        yout = {
            t.name: t
            for n in nodes
            for t in n.outputs
            if t in graph.outputs or any(id(c) not in inside for c in t.outputs)
        }
        if len(xin) != 1 or len(yout) != 1:
            raise ValueError(f"branch {k}: inputs {list(xin)}, outputs {list(yout)}")
        consts = [t for n in nodes for t in n.inputs if isinstance(t, gs.Constant)]
        # map size n from the complex-to-real matrices (n/2 + 1, n) and cuFFT's edge-column
        # term from its alternating sign (the plugin reproduces both at n = 128)
        sizes = {
            c.values.shape[1]
            for c in consts
            if c.values.ndim == 2 and c.values.shape[0] == c.values.shape[1] // 2 + 1
        }
        alt = [
            c
            for c in consts
            if c.values.ndim == 1
            and c.values.size == 128
            and np.array_equal(np.abs(c.values), np.ones(128))
            and c.values[1] == -c.values[0]
        ]
        if sizes != {128} or not alt:
            raise ValueError(f"branch {k}: map size {sizes}, cuFFT edge columns {bool(alt)}")
        ws = []
        for c in convs:
            for t in c.inputs[1:3]:
                if not isinstance(t, gs.Constant):
                    raise ValueError(f"branch {k}: non-constant convolution weights")
                ws.append(np.ascontiguousarray(np.asarray(t.values, dtype=np.float32)).ravel())
        for n in nodes:
            n.outputs.clear()
        x, y = next(iter(xin.values())), next(iter(yout.values()))
        same = np.dtype(x.dtype) == np.dtype(y.dtype)
        yp = y if same else gs.Variable(f"spectral_branch_{k}_out", dtype=x.dtype)
        graph.layer(
            op="spectral_branch",
            name=f"spectral_branch_{k}",
            inputs=[x],
            outputs=[yp],
            attrs={"plugin_namespace": "k2rnn", "w1": ws[0], "b1": ws[1], "w2": ws[2], "b2": ws[3]},
        )
        if not same:
            to = onnx.helper.np_dtype_to_tensor_dtype(np.dtype(y.dtype))
            graph.layer(
                op="Cast",
                name=f"spectral_branch_{k}_cast",
                inputs=[yp],
                outputs=[y],
                attrs={"to": to},
            )
        kinds[f"{np.dtype(x.dtype).name} -> {np.dtype(y.dtype).name}"] += 1
    graph.cleanup().toposort()
    onnx.save(gs.export_onnx(graph), dst)
    return dict(kinds)


# ---- engine ----------------------------------------------------------------------------------
def BuildEngine(
    onnx_path: str,
    plan_path: str,
    opt_batch: int,
    max_batch: int = 64,
    workspace_gib: int = 8,
) -> int:
    """Build a strongly typed TensorRT engine (TF32 off) for batch sizes 1 to ``max_batch``.

    Returns
    -------
    int
        Size of the serialized engine in bytes.
    """
    import tensorrt as trt

    from . import plugin  # noqa: F401 (registers k2rnn::spectral_branch)
    from .runtime import _Logger

    log = _Logger(trt)
    builder = trt.Builder(log)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
    if hasattr(trt.BuilderFlag, "TF32"):
        cfg.clear_flag(trt.BuilderFlag.TF32)  # the physics in true FP32
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # layer names kept (for profiling)
    profile = builder.create_optimization_profile()
    for name in ("data", "mask"):
        shapes = [(b, 1, 512, 512) for b in (1, opt_batch, max_batch)]
        profile.set_shape(name, *shapes)
    cfg.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, cfg)
    if serialized is None:
        raise RuntimeError(f"TensorRT build failed: {onnx_path}")
    os.makedirs(os.path.dirname(os.path.abspath(plan_path)), exist_ok=True)
    with open(plan_path, "wb") as f:
        f.write(serialized)
    return os.path.getsize(plan_path)


def BuildOptimizedEngine(
    model: K2rNN | str,
    plan_path: str,
    calibration: tuple[np.ndarray, np.ndarray],
    opt_batch: int | None = None,
    max_batch: int = 64,
    work_dir: str | None = None,
    log: Callable[[str], None] = print,
) -> str:
    """Build the optimized FP16 engine of a model (all steps of this module).

    Parameters
    ----------
    model : K2rNN or str
        The model or the path of its checkpoint.
    plan_path : str
        Output engine file.
    calibration : (numpy.ndarray, numpy.ndarray)
        Calibration patterns and 0/1 masks ``(n, 1, 512, 512)`` (e.g. `CalibrationPatterns`);
        the `BrightestPatterns` of them are used.
    opt_batch : int, optional
        Batch size the kernels are tuned for (default: `DefaultOptBatch`).
    max_batch : int
        Largest batch size of the engine.
    work_dir : str, optional
        Directory for the intermediate ONNX graphs (``fp32.onnx``, ``fp16.onnx``,
        ``fp16_plugins.onnx``), kept; default a temporary directory, removed.
    log : callable
        Progress messages.

    Returns
    -------
    str
        ``plan_path``.
    """
    if isinstance(model, str):
        model = LoadModel(model)
    opt_batch = opt_batch or DefaultOptBatch(model)
    tmp = None if work_dir else tempfile.TemporaryDirectory()
    d = work_dir or tmp.name
    os.makedirs(d, exist_ok=True)
    paths = {k: os.path.join(d, f"{k}.onnx") for k in ("fp32", "fp16", "fp16_plugins")}
    try:
        t = time.time()
        counts = ExportOnnx(model, paths["fp32"], max_batch)
        log(f"export: {counts} ({time.time() - t:.0f} s)")
        t = time.time()
        MixedPrecisionOnnx(paths["fp32"], paths["fp16"], *BrightestPatterns(*calibration))
        log(f"mixed precision ({time.time() - t:.0f} s)")
        kinds = InsertSpectralPlugins(paths["fp16"], paths["fp16_plugins"])
        log(f"spectral branches -> plugins: {kinds}")
        t = time.time()
        size = BuildEngine(paths["fp16_plugins"], plan_path, opt_batch, max_batch)
        log(f"{plan_path}: {size / 2**20:.0f} MiB, opt batch {opt_batch} ({time.time() - t:.0f} s)")
    finally:
        if tmp is not None:
            tmp.cleanup()
    return plan_path
