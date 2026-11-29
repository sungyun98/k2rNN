"""Precision choice on the GPUs.

Native BF16 needs a compute capability of at least 8.0 (Ampere or newer).
``torch.cuda.is_bf16_supported()`` also returns True on older GPUs through emulation, which is far
slower, so it is not used here.

BF16 is the models' own format (the Qwen3.5-9B checkpoint; the BF16 parts of k2rNN, which runs
them in BF16 autocast on CUDA); on GPUs without native BF16 they are cast up to FP32. FP16 is for
tests of the VLM only, or when FP32 does not fit into the GPU memory.

``"auto"`` (the default):

- k2rNN (``"model"``): its BF16 parts in BF16 on native-BF16 GPUs, else FP32;
- the vision encoder of the VLM (``"vision"``, the step-6 embeddings, about 2 GB in FP32): BF16,
  else FP32;
- the full VLM (``"vlm"``: group naming and the GUI's assistant; about 37.5 GB in FP32, 18.6 GB in
  BF16 or FP16 with a long prompt): BF16, else FP32 spread over the given GPUs if their free memory
  allows, else FP16 (noted).

Stored data are FP32 either way.
"""

from __future__ import annotations

VLM_FP32_GB = 40.0  # the full Qwen3.5-9B in FP32 with a long prompt, with a margin
VLM_FP16_GB = 20.0
VLM_FP32_WEIGHTS_GB = 36.0  # Qwen3.5-9B's weights in FP32 (GiB)
VLM_HEADROOM_GB = 6.0  # per GPU, kept free of weights for the activations of long answers


def native_bf16(device=None) -> bool:
    """True if the CUDA device computes BF16 natively (compute capability >= 8)."""
    import torch

    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device)[0] >= 8


def free_gb(devices) -> float:
    """Free memory of the given CUDA devices together, in GiB."""
    import torch

    return sum(torch.cuda.mem_get_info(d)[0] for d in devices) / 1024**3


def resolve(prec: str, kind: str, device=None) -> str:
    """Resolve a precision.

    Parameters
    ----------
    prec : str
        ``"fp32"``, ``"bf16"``, ``"fp16"`` or ``"auto"``.
    kind : str
        ``"model"`` or ``"vision"`` (for the full VLM see `vlm_plan`).
    device : int or None
        CUDA device.

    Returns
    -------
    str
        ``prec``, or for ``"auto"``: ``"bf16"`` on native-BF16 GPUs, else ``"fp32"``.
    """
    if prec != "auto":
        return prec
    return "bf16" if native_bf16(device) else "fp32"


def vlm_plan(prec: str, devices: list) -> dict:
    """Precision and placement of the full VLM over CUDA devices.

    Parameters
    ----------
    prec : str
        ``"auto"``, ``"bf16"``, ``"fp16"`` or ``"fp32"``.
    devices : list of int
        CUDA device indices.

    Returns
    -------
    dict
        ``{"prec", "device_map", "max_memory", "note"}``. ``auto``: BF16 on one native-BF16 GPU;
        else FP32 spread over the devices if they have the free memory; else FP16 on one device
        (a test precision, noted).
    """
    devs = list(devices)
    caps = {d: free_gb([d]) - VLM_HEADROOM_GB for d in devs}  # room for the weights per GPU
    if prec == "auto":
        if native_bf16(devs[0]):
            prec = "bf16"
        elif sum(max(0.0, c) for c in caps.values()) >= VLM_FP32_WEIGHTS_GB:
            prec = "fp32"
        else:
            note = (
                f"FP16 (test precision): FP32 needs ~{VLM_FP32_WEIGHTS_GB:.0f} GB of weights plus "
                f"{VLM_HEADROOM_GB:.0f} GB free per GPU, {free_gb(devs):.0f} GB free"
            )
            return {
                "prec": "fp16",
                "device_map": f"cuda:{devs[0]}",
                "max_memory": None,
                "note": note,
            }
    if prec == "fp32" and len(devs) > 1:
        mm = {d: f"{max(1, int(caps[d]))}GiB" for d in devs}  # weights up to free - headroom
        return {
            "prec": prec,
            "device_map": "auto",
            "max_memory": mm,
            "note": f"FP32 over GPUs {devs}",
        }
    return {
        "prec": prec,
        "device_map": f"cuda:{devs[0]}",
        "max_memory": None,
        "note": f"{prec.upper()} on GPU {devs[0]}",
    }
