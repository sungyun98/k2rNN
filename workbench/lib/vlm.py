"""The optional vision-language model (VLM) and the vision encoder of step 6.

CDI Workbench uses Qwen3.5-9B for two optional tasks:

- the real-space embeddings of step 6, used by the grouping (step 7), the recommendations and the
  delay tree. Only the **vision encoder** is needed (456 M parameters, 0.85 GiB in BF16, not the
  18 GiB of the full model): ``python -m workbench.lib.vlm get-encoder --out DIR`` downloads only
  the encoder's part of the checkpoint (HTTP range requests) and extracts it. Without a vision
  encoder, step 6 stores the k2rNN pattern embedding (the pooled features of its VFM backbone,
  which describe the diffraction pattern, not the reconstruction) instead;
- the names of the groups and the assistant of the GUI (the full model; ``CDI_VLM_PATH``).

Environment variables
---------------------
CDI_ENCODER
    ``auto`` (default): use the vision encoder if one is found (``CDI_ENCODER_PATH``, else
    ``CDI_VLM_PATH``) and ``transformers`` can be imported; ``off``: never; ``on``: required (a
    step stops if it is unavailable).
CDI_ENCODER_PATH
    A directory made by ``get-encoder`` (``vision_encoder.safetensors``, ``config.json``,
    ``preprocessor_config.json``) or a full Hugging Face checkpoint. Default: ``CDI_VLM_PATH``.
CDI_VLM
    ``auto`` (default): use the full VLM if ``CDI_VLM_PATH`` is set, the directory exists and
    ``transformers`` can be imported; ``off``: never; ``on``: required.
CDI_VLM_PATH
    The local directory of the full Hugging Face checkpoint (e.g. a download of
    ``Qwen/Qwen3.5-9B``). No default: unset means no VLM.
"""

from __future__ import annotations

import json
import os
import struct

import numpy as np

MODE = (os.environ.get("CDI_VLM") or "auto").strip().lower()
PATH = os.environ.get("CDI_VLM_PATH") or ""
ENCODER_MODE = (os.environ.get("CDI_ENCODER") or "auto").strip().lower()
ENCODER_PATH = os.environ.get("CDI_ENCODER_PATH") or PATH
ENCODER_FILE = "vision_encoder.safetensors"  # the weights extracted by `GetEncoder`
DEFAULT_REPO = "Qwen/Qwen3.5-9B"  # the VLM of the paper
_PREFIX = "model.visual."  # the vision encoder's weights inside the full checkpoint
_OFF, _ON = ("off", "0", "false", "no"), ("on", "1", "true", "yes")


def VLMStatus() -> tuple[bool, str]:
    """Whether the VLM can be used, and why not.

    Returns
    -------
    tuple
        ``(available, reason)``; ``reason`` is empty when available.

    Raises
    ------
    SystemExit
        If ``CDI_VLM=on`` and the VLM is unavailable.
    """
    if MODE in ("off", "0", "false", "no"):
        return False, "disabled (CDI_VLM=off)"
    why = ""
    if not PATH:
        why = "CDI_VLM_PATH is not set"
    elif not os.path.isdir(PATH):
        why = f"CDI_VLM_PATH not found: {PATH}"
    else:
        try:
            import transformers  # noqa: F401
        except ImportError:
            why = "transformers is not installed (pip install 'k2rnn[vlm]')"
    if why and MODE in ("on", "1", "true", "yes"):
        raise SystemExit(f"the VLM is required (CDI_VLM=on) but unavailable: {why}")
    return not why, why


def VLMName() -> str:
    """The VLM's name for the summaries (the checkpoint directory's name)."""
    return os.path.basename(os.path.normpath(PATH)) if PATH else ""


def EncoderStatus() -> tuple[bool, str]:
    """Whether the vision encoder of step 6 can be used, and why not.

    Returns
    -------
    tuple
        ``(available, reason)``; ``reason`` is empty when available.

    Raises
    ------
    SystemExit
        If ``CDI_ENCODER=on`` and the encoder is unavailable.
    """
    if ENCODER_MODE in _OFF:
        return False, "disabled (CDI_ENCODER=off)"
    why = ""
    if not ENCODER_PATH:
        why = "no vision encoder (set CDI_ENCODER_PATH, e.g. from `python -m workbench.lib.vlm get-encoder`)"
    elif not os.path.isdir(ENCODER_PATH):
        why = f"vision encoder directory not found: {ENCODER_PATH}"
    elif not any(
        os.path.exists(os.path.join(ENCODER_PATH, f))
        for f in (ENCODER_FILE, "model.safetensors.index.json", "model.safetensors")
    ):
        why = f"no vision encoder weights in {ENCODER_PATH}"
    else:
        try:
            import transformers  # noqa: F401
        except ImportError:
            why = "transformers is not installed (pip install 'k2rnn[vlm]')"
    if why and ENCODER_MODE in _ON:
        raise SystemExit(f"the vision encoder is required (CDI_ENCODER=on) but unavailable: {why}")
    return not why, why


def EncoderName() -> str:
    """The vision encoder's source for the summaries (e.g. ``Qwen/Qwen3.5-9B``)."""
    if not ENCODER_PATH:
        return ""
    meta = os.path.join(ENCODER_PATH, "encoder.json")
    if os.path.exists(meta):
        with open(meta) as f:
            return json.load(f).get("source", "")
    return os.path.basename(os.path.normpath(ENCODER_PATH))


def _EncoderWeights(repo: str) -> dict:
    """The vision encoder's weights (keys without the checkpoint prefix) from an extracted file or
    from the shards of a full checkpoint."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    if os.path.exists(os.path.join(repo, ENCODER_FILE)):
        return load_file(os.path.join(repo, ENCODER_FILE))
    index = os.path.join(repo, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            shards = sorted(
                {v for k, v in json.load(f)["weight_map"].items() if k.startswith(_PREFIX)}
            )
    else:
        shards = ["model.safetensors"]
    sd = {}
    for shard in shards:
        with safe_open(os.path.join(repo, shard), framework="pt") as f:
            sd.update(
                {k[len(_PREFIX) :]: f.get_tensor(k) for k in f.keys() if k.startswith(_PREFIX)}
            )
    return sd


class VisionEncoder:
    """The VLM's vision encoder alone (after its 2 x 2 merger), pooled to the token mean and std.

    Only the vision tower is built (``AutoModel.from_config(vision_config)``, as inside the full
    model) and only its weights are read from the checkpoint: the same weights and outputs as in
    the full model, without loading the language model.

    Parameters
    ----------
    dev : str or torch.device
        Device.
    dtype : torch.dtype
        Precision of the encoder.
    repo : str or None
        A directory made by `GetEncoder` or a full checkpoint (default ``CDI_ENCODER_PATH``).
    """

    def __init__(self, dev, dtype, repo: str | None = None):
        from transformers import AutoConfig, AutoImageProcessor, AutoModel

        repo = repo or ENCODER_PATH
        if not repo:
            raise SystemExit("no vision encoder: set CDI_ENCODER_PATH (or CDI_VLM_PATH)")
        self.image_processor = AutoImageProcessor.from_pretrained(repo)
        cfg = AutoConfig.from_pretrained(repo)
        visual = AutoModel.from_config(cfg.vision_config)
        visual.load_state_dict(_EncoderWeights(repo), strict=True)
        self.visual = visual.to(dtype).to(dev).eval()
        self.dtype = dtype
        self.dev = dev
        self.dim = 2 * cfg.vision_config.out_hidden_size

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Embed images.

        Parameters
        ----------
        x : numpy.ndarray
            Grey images ``(N, n, n)`` in [0, 1].

        Returns
        -------
        numpy.ndarray
            ``(N, dim)`` float32: the mean and the standard deviation over the image tokens.
        """
        import torch
        from PIL import Image

        ims = [
            Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8))
            .resize((224, 224), Image.BILINEAR)
            .convert("RGB")
            for im in x
        ]
        inp = self.image_processor(images=ims, return_tensors="pt")
        pv = inp["pixel_values"].to(self.dev).to(self.dtype)
        thw = inp["image_grid_thw"].to(self.dev)
        with torch.no_grad():  # as the full model's image features: the merger's output per image
            emb = self.visual(pv, grid_thw=thw, return_dict=True).pooler_output
            f = torch.split(emb, (thw.prod(-1) // self.visual.spatial_merge_size**2).tolist())
        return (
            torch.stack([torch.cat([t.float().mean(0), t.float().std(0)]) for t in f]).cpu().numpy()
        )


# ---- get-encoder --------------------------------------------------------------------------------
_SMALL_FILES = ("config.json", "preprocessor_config.json")


def _RangeFetch(url: str, a: int, b: int, headers: dict, tries: int = 20) -> bytes:
    """Bytes ``[a, b)`` of a file on the Hugging Face Hub (HTTP range request, with retries)."""
    import time

    import requests

    for t in range(tries):
        try:
            r = requests.get(url, headers={**headers, "Range": f"bytes={a}-{b - 1}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == b - a:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(min(1 + t, 10))
    raise SystemExit(f"download failed: bytes {a}-{b} of {url}")


def _FetchEncoderTensors(repo: str, shard: str) -> dict:
    """The vision encoder's tensors (prefix stripped) of one checkpoint file on the Hub, fetched
    with range requests: the safetensors header, then only the encoder's byte range."""
    import concurrent.futures

    import torch
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    from safetensors.torch import load as load_bytes

    url, headers = hf_hub_url(repo, shard), build_hf_headers()
    n = struct.unpack("<Q", _RangeFetch(url, 0, 8, headers))[0]
    header = json.loads(_RangeFetch(url, 8, 8 + n, headers))
    header.pop("__metadata__", None)
    vis = {k: v for k, v in header.items() if k.startswith(_PREFIX)}
    if not vis:
        return {}
    lo = min(v["data_offsets"][0] for v in vis.values())
    hi = max(v["data_offsets"][1] for v in vis.values())
    step = 8 << 20
    parts = [(8 + n + a, 8 + n + min(a + step, hi)) for a in range(lo, hi, step)]
    print(f"downloading {(hi - lo) / 2**30:.2f} GiB of {shard} ({repo}) ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        data = b"".join(ex.map(lambda p: _RangeFetch(url, *p, headers), parts))
    # a valid safetensors blob of the encoder's tensors alone (offsets relative to ``lo``)
    sub = {k: {"dtype": v["dtype"], "shape": v["shape"],
               "data_offsets": [v["data_offsets"][0] - lo, v["data_offsets"][1] - lo]}
           for k, v in vis.items()}  # fmt: skip
    hb = json.dumps(sub, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    sd = load_bytes(struct.pack("<Q", len(hb)) + hb + data)
    return {k[len(_PREFIX) :]: torch.as_tensor(v) for k, v in sd.items()}


def GetEncoder(out: str, repo: str = DEFAULT_REPO, source: str | None = None) -> str:
    """Extract the vision encoder of a Qwen3.5 checkpoint into ``out``.

    Only what the encoder needs is downloaded from the Hugging Face Hub: ``config.json``,
    ``preprocessor_config.json`` and, with HTTP range requests, only the byte range of the
    checkpoint file(s) that holds the encoder's tensors (for Qwen3.5-9B 0.85 GiB of the 18 GiB),
    unless ``source`` names a local full checkpoint to extract from.

    Parameters
    ----------
    out : str
        Output directory: ``vision_encoder.safetensors`` (the weights in their stored precision),
        ``config.json``, ``preprocessor_config.json`` and ``encoder.json`` (source, parameters).
    repo : str
        Hugging Face repository (default: Qwen/Qwen3.5-9B, the VLM of the paper;
        ``Qwen/Qwen3.5-0.8B`` gives a lighter encoder with different embeddings).
    source : str or None
        A local copy of the full checkpoint to extract from instead of downloading.

    Returns
    -------
    str
        ``out``.
    """
    import shutil

    from safetensors.torch import save_file

    os.makedirs(out, exist_ok=True)
    if source is not None:
        sd = _EncoderWeights(source)
        for name in _SMALL_FILES:
            shutil.copyfile(os.path.join(source, name), os.path.join(out, name))
    else:
        from huggingface_hub import hf_hub_download

        for name in _SMALL_FILES:
            shutil.copyfile(hf_hub_download(repo, name), os.path.join(out, name))
        try:
            with open(hf_hub_download(repo, "model.safetensors.index.json")) as f:
                wm = json.load(f)["weight_map"]
            shards = sorted({v for k, v in wm.items() if k.startswith(_PREFIX)})
        except Exception:  # a single-file checkpoint
            shards = ["model.safetensors"]
        sd = {}
        for shard in shards:
            sd.update(_FetchEncoderTensors(repo, shard))
    if not sd:
        raise SystemExit(f"no vision encoder weights ({_PREFIX}*) in {source or repo}")
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(out, ENCODER_FILE))
    n = sum(v.numel() for v in sd.values())
    with open(os.path.join(out, "encoder.json"), "w") as f:
        json.dump({"source": repo, "tensors": len(sd), "parameters": n}, f, indent=1)
    print(f"vision encoder of {repo}: {n / 1e6:.0f} M parameters -> {out}", flush=True)
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Vision encoder of the VLM for step 6.")
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("get-encoder", help="download and extract only the vision encoder")
    g.add_argument("--out", required=True, help="output directory (then CDI_ENCODER_PATH)")
    g.add_argument("--repo", default=DEFAULT_REPO, help=f"Hugging Face repository ({DEFAULT_REPO})")
    g.add_argument(
        "--source", help="extract from this local full checkpoint instead of downloading"
    )
    a = ap.parse_args()
    if a.cmd == "get-encoder":
        GetEncoder(a.out, a.repo, a.source)


if __name__ == "__main__":
    main()
