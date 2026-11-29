"""Optimized FP16 TensorRT engines of k2rNN and k2rNN-S.

An optimized FP16 engine runs the network in FP16 and the physics (the field-to-period transform,
the k-space mixers and the output scaling) in FP32, with every spectral branch of the r-space FFC
refiner as one TensorRT plugin of hand-written FFT and mixing kernels, and is replayed as a CUDA
graph.

- `BuildOptimizedEngine` (`k2rnn.engine.build`): checkpoint -> ONNX -> mixed precision -> plugin
  rewrite -> engine; the command-line tool is ``scripts/build_engine.py``.
- `EngineModel` (`k2rnn.engine.runtime`): an engine called like the PyTorch model,
  ``(data, mask) -> (N, 1, 64, 64)``.
- `EngineExport` (`k2rnn.engine.export`): the model without FFTs or complex tensors, for ONNX.

The engine dependencies are optional (``pip install k2rnn[engine]``: TensorRT, NVIDIA ModelOpt,
ONNX, ONNX Runtime, ONNX GraphSurgeon, CuPy, Triton); they are imported only when an engine is
built or run.
"""

from .build import (
    BrightestPatterns,
    BuildEngine,
    BuildOptimizedEngine,
    CalibrationPatterns,
    DefaultOptBatch,
    InsertSpectralPlugins,
    MixedPrecisionOnnx,
)
from .export import CheckExport, EngineExport, ExportOnnx, MatrixSpectralBranch
from .runtime import EngineModel, Throughput

__all__ = [
    "BrightestPatterns",
    "BuildEngine",
    "BuildOptimizedEngine",
    "CalibrationPatterns",
    "CheckExport",
    "DefaultOptBatch",
    "EngineExport",
    "EngineModel",
    "ExportOnnx",
    "InsertSpectralPlugins",
    "MatrixSpectralBranch",
    "MixedPrecisionOnnx",
    "Throughput",
]
