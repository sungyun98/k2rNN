"""Run an optimized FP16 engine like the PyTorch model, replayed as CUDA graphs."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import Tensor

__all__ = ["EngineModel", "Throughput"]


_LOGGER = None


def _Logger(trt):
    """One TensorRT logger per process (TensorRT keeps the first one it is given)."""
    global _LOGGER
    if _LOGGER is None:
        _LOGGER = trt.Logger(trt.Logger.WARNING)
    return _LOGGER


class EngineModel:
    """A TensorRT engine of k2rNN or k2rNN-S called like the PyTorch model.

    Parameters
    ----------
    plan : str
        Engine file (`k2rnn.engine.BuildOptimizedEngine`).
    graph : bool
        Replay the engine as a CUDA graph (default). Each input shape gets its own execution
        context, static input and output buffers and a CUDA graph, captured after one normal
        run; a call copies the inputs in, replays the graph (one launch instead of one per
        kernel; the Python code of the spectral-branch plugin runs only at the capture) and
        returns a copy of the output. Same kernels, same values as ``graph=False``.
    device : int
        CUDA device of the engine.

    Notes
    -----
    Call with ``(data, mask)`` as the PyTorch model: ``data`` ``(N, 1, 512, 512)`` in photon
    counts, ``mask`` boolean or 0/1, on the GPU or the CPU; returns ``(N, 1, 64, 64)`` FP32 on
    the device of the engine. Batches larger than the engine's largest batch size are run in
    chunks. The calls run on the engine's own stream, ordered after the work queued on the
    caller's current stream, and the caller's stream waits for the output.

    Engines are specific to the TensorRT version and the GPU architecture they were built with.
    """

    def __init__(self, plan: str, graph: bool = True, device: int = 0):
        import tensorrt as trt

        from . import plugin  # noqa: F401 (registers k2rnn::spectral_branch)

        self._trt = trt
        self.device = torch.device("cuda", device)
        with torch.cuda.device(self.device), open(plan, "rb") as f:
            runtime = trt.Runtime(_Logger(trt))
            self.engine = runtime.deserialize_cuda_engine(f.read())
            if self.engine is None:
                raise RuntimeError(f"cannot deserialize {plan} (TensorRT version or GPU mismatch?)")
            self.stream = torch.cuda.Stream(self.device)
            self.max_batch = self.engine.get_tensor_profile_shape("data", 0)[2][0]
            self.graph = graph
            self._graphs: dict = {}  # input shape -> (context, data, mask, image, graph)
            if graph:  # one device-memory block shared by the contexts (calls are serialized)
                size = self.engine.device_memory_size_v2
                self._memory = torch.empty(size, dtype=torch.uint8, device=self.device)
            # Execution contexts are made at the first call and run at once: with TensorRT 11.4,
            # an engine with the Python plugin crashes the interpreter when it is freed after a
            # context that has never run (malloc_consolidate(): invalid chunk size).
            self._context = None

    def _Bind(self, ctx, shape: tuple, data: Tensor, mask: Tensor) -> Tensor:
        """Set the input shapes and the addresses of the inputs and a new output."""
        ctx.set_input_shape("data", shape)
        ctx.set_input_shape("mask", shape)
        out = torch.empty(tuple(ctx.get_tensor_shape("image")), device=self.device)
        for name, t in (("data", data), ("mask", mask), ("image", out)):
            ctx.set_tensor_address(name, t.data_ptr())
        return out

    def _Capture(self, shape: tuple) -> tuple:
        """Execution context, static buffers and CUDA graph of one input shape."""
        trt = self._trt
        ctx = self.engine.create_execution_context(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED
        )
        ctx.set_device_memory(self._memory.data_ptr(), self._memory.numel())
        data = torch.zeros(shape, device=self.device)
        mask = torch.zeros(shape, device=self.device)
        out = self._Bind(ctx, shape, data, mask)
        torch.cuda.synchronize(self.device)
        if not ctx.execute_async_v3(self.stream.cuda_stream):  # one run before the capture
            raise RuntimeError("TensorRT execution failed")
        self.stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=self.stream, capture_error_mode="thread_local"):
            ctx.execute_async_v3(self.stream.cuda_stream)
        self._graphs[shape] = (ctx, data, mask, out, g)
        return self._graphs[shape]

    def _Run(self, data: Tensor, mask: Tensor) -> Tensor:
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)
        if self.graph:
            shape = tuple(data.shape)
            _, d, m, out, g = self._graphs.get(shape) or self._Capture(shape)
            with torch.cuda.stream(self.stream):
                d.copy_(data, non_blocking=True)
                m.copy_(mask, non_blocking=True)
                g.replay()
                res = out.clone()
        else:
            data = data.float().contiguous()
            mask = mask.float().contiguous()
            if self._context is None:
                self._context = self.engine.create_execution_context()
            res = self._Bind(self._context, tuple(data.shape), data, mask)
            if not self._context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
        cur.wait_stream(self.stream)
        for t in (data, mask, res):
            t.record_stream(self.stream)
        return res

    @torch.no_grad()
    def __call__(self, data: Tensor, mask: Tensor) -> Tensor:
        """``(N, 1, 512, 512)`` pattern and mask -> ``(N, 1, 64, 64)`` FP32 reconstruction."""
        with torch.cuda.device(self.device):
            data = data.to(self.device, torch.float32, non_blocking=True)
            mask = mask.to(self.device, torch.float32, non_blocking=True)
            outs = [
                self._Run(data[i : i + self.max_batch], mask[i : i + self.max_batch])
                for i in range(0, len(data), self.max_batch)
            ]
        return outs[0] if len(outs) == 1 else torch.cat(outs)


@torch.no_grad()
def Throughput(
    model,
    data: Tensor,
    mask: Tensor,
    batches: list[int],
    min_time: float = 0.5,
    min_calls: int = 20,
    trials: int = 3,
    log=None,
) -> dict[int, dict[str, float]]:
    """Measure patterns per second at several batch sizes.

    For each batch size: 5 warm-up calls, then ``trials`` timed trials of at least ``min_time``
    seconds and ``min_calls`` calls each, with the inputs already on the GPU; the value is the
    median over the trials.

    Parameters
    ----------
    model : callable
        ``model(data, mask)``, e.g. an `EngineModel`.
    data, mask : torch.Tensor
        At least ``max(batches)`` patterns and masks on the GPU.
    batches : list of int
        Batch sizes.
    log : callable, optional
        Called with a progress line per batch size.

    Returns
    -------
    dict
        ``{batch: {"ms_per_batch", "patterns_per_s"}}``.
    """
    res = {}
    for b in batches:
        d, m = data[:b], mask[:b]
        for _ in range(5):
            model(d, m)
        torch.cuda.synchronize()
        t = time.perf_counter()
        model(d, m)
        torch.cuda.synchronize()
        calls = max(min_calls, int(min_time / max(time.perf_counter() - t, 1e-4)))
        times = []
        for _ in range(trials):
            t = time.perf_counter()
            for _ in range(calls):
                model(d, m)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) / calls)
        s = float(np.median(times))
        res[b] = {"ms_per_batch": round(s * 1e3, 3), "patterns_per_s": round(b / s, 1)}
        if log:
            log(f"batch {b}: {res[b]['patterns_per_s']} patterns/s")
    return res
