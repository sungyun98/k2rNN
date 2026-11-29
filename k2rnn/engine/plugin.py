"""TensorRT plugin ``k2rnn::spectral_branch``: one spectral branch with the hand-written kernels.

The plugin is registered through TensorRT's Python plugin API (``tensorrt.plugin``) when this
module is imported; import it before building or deserializing an engine that contains it
(`k2rnn.engine.EngineModel` and `k2rnn.engine.build` do so).

Its attributes are the weights and biases of the two 1 x 1 convolutions of the mixing MLP (FP32,
flattened; channels ordered [Re 0..C-1, Im 0..C-1]). The input and output are ``(B, C, 128, 128)``
of one type (FP16 in the optimized FP16 engines; an FP32 input is computed in FP16 in between).

The Python code of the plugin runs at every enqueue, so an engine with this plugin is meant to be
replayed as a CUDA graph: the Python code then runs once, when the graph is captured, and every
replay launches only the captured kernels.
"""

import numpy as np
import numpy.typing as npt
import tensorrt.plugin as trtp
import torch

from .kernels import SpectralBranch

__all__ = ["PLUGIN"]

PLUGIN = "k2rnn::spectral_branch"
_weights: dict = {}  # attribute bytes -> weights on the GPU


@trtp.register(PLUGIN)
def _Describe(
    x: trtp.TensorDesc,
    w1: npt.NDArray[np.float32],
    b1: npt.NDArray[np.float32],
    w2: npt.NDArray[np.float32],
    b2: npt.NDArray[np.float32],
) -> tuple[trtp.TensorDesc]:
    return x.like()


@trtp.impl(PLUGIN)
def _Enqueue(
    x: trtp.Tensor,
    w1: npt.NDArray[np.float32],
    b1: npt.NDArray[np.float32],
    w2: npt.NDArray[np.float32],
    b2: npt.NDArray[np.float32],
    outputs: tuple[trtp.Tensor],
    stream: int,
) -> None:
    key = (w1.tobytes(), b1.tobytes(), w2.tobytes(), b2.tobytes())
    if key not in _weights:  # on the GPU once (the first enqueue, before any graph capture)
        c2 = b1.size
        _weights[key] = (
            torch.tensor(w1.reshape(c2, c2), device="cuda").half(),
            torch.tensor(b1, device="cuda").float(),
            torch.tensor(w2.reshape(c2, c2), device="cuda").half(),
            torch.tensor(b2, device="cuda").float(),
        )
    xt = torch.as_tensor(x, device="cuda")
    yt = torch.as_tensor(outputs[0], device="cuda")
    with torch.cuda.stream(torch.cuda.ExternalStream(stream)):
        if xt.dtype == torch.float16:
            SpectralBranch(xt, *_weights[key], yt, stream)
        else:  # an FP32 boundary: the kernels in FP16 in between
            y16 = torch.empty(xt.shape, device="cuda", dtype=torch.float16)
            SpectralBranch(xt.half().contiguous(), *_weights[key], y16, stream)
            yt.copy_(y16)
