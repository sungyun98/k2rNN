"""Extraction of the VLM's vision encoder and the encoder settings (no download, no model)."""

import importlib
import json
import os

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file  # noqa: E402


def _FakeCheckpoint(root):
    """A sharded checkpoint with vision-encoder and language-model tensors."""
    os.makedirs(root)
    save_file(
        {"model.visual.a": torch.ones(2), "model.language.x": torch.zeros(3)},
        f"{root}/s1.safetensors",
    )
    save_file(
        {"model.visual.b": torch.arange(4.0), "lm_head.w": torch.zeros(1)}, f"{root}/s2.safetensors"
    )
    wm = {"model.visual.a": "s1.safetensors", "model.language.x": "s1.safetensors",
          "model.visual.b": "s2.safetensors", "lm_head.w": "s2.safetensors"}  # fmt: skip
    with open(f"{root}/model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": wm}, f)
    for name in ("config.json", "preprocessor_config.json"):
        with open(f"{root}/{name}", "w") as f:
            f.write("{}")


def test_get_encoder_from_local_checkpoint(tmp_path):
    from workbench.lib import vlm as V

    _FakeCheckpoint(str(tmp_path / "full"))
    out = V.GetEncoder(str(tmp_path / "enc"), repo="org/model", source=str(tmp_path / "full"))
    sd = load_file(os.path.join(out, V.ENCODER_FILE))
    assert set(sd) == {"a", "b"} and torch.equal(sd["b"], torch.arange(4.0))
    meta = json.load(open(os.path.join(out, "encoder.json")))
    assert meta == {"source": "org/model", "tensors": 2, "parameters": 6}
    assert os.path.exists(os.path.join(out, "preprocessor_config.json"))


def test_encoder_settings(tmp_path, monkeypatch):
    from workbench.lib import vlm as V

    _FakeCheckpoint(str(tmp_path / "full"))
    enc = V.GetEncoder(str(tmp_path / "enc"), repo="org/model", source=str(tmp_path / "full"))
    for k in ("CDI_ENCODER", "CDI_ENCODER_PATH", "CDI_VLM", "CDI_VLM_PATH"):
        monkeypatch.delenv(k, raising=False)
    V = importlib.reload(V)
    ok, why = V.EncoderStatus()
    assert not ok and "CDI_ENCODER_PATH" in why
    monkeypatch.setenv("CDI_ENCODER_PATH", enc)
    V = importlib.reload(V)
    pytest.importorskip("transformers")
    assert V.EncoderStatus() == (True, "") and V.EncoderName() == "org/model"
    monkeypatch.setenv("CDI_ENCODER", "off")
    V = importlib.reload(V)
    assert V.EncoderStatus()[0] is False
    monkeypatch.setenv("CDI_ENCODER", "on")
    monkeypatch.setenv("CDI_ENCODER_PATH", str(tmp_path / "missing"))
    V = importlib.reload(V)
    with pytest.raises(SystemExit, match="required"):
        V.EncoderStatus()
    for k in ("CDI_ENCODER", "CDI_ENCODER_PATH"):
        monkeypatch.delenv(k)
    importlib.reload(V)


def test_get_encoder_range_download(tmp_path, monkeypatch):
    """The Hub path: only the encoder's byte range of each shard is fetched (from local files)."""
    import huggingface_hub
    import huggingface_hub.utils

    from workbench.lib import vlm as V

    full = tmp_path / "full"
    _FakeCheckpoint(str(full))
    asked = []

    def fetch(url, a, b, headers, tries=20):
        asked.append((url, a, b))
        with open(url, "rb") as f:
            f.seek(a)
            return f.read(b - a)

    monkeypatch.setattr(V, "_RangeFetch", fetch)
    monkeypatch.setattr(huggingface_hub, "hf_hub_url", lambda repo, name: str(full / name))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name: str(full / name))
    monkeypatch.setattr(huggingface_hub.utils, "build_hf_headers", lambda: {})
    out = V.GetEncoder(str(tmp_path / "enc"), repo="org/model")
    sd = load_file(os.path.join(out, V.ENCODER_FILE))
    assert set(sd) == {"a", "b"}
    assert torch.equal(sd["a"], torch.ones(2)) and torch.equal(sd["b"], torch.arange(4.0))
    # per shard: the header length, the header, then only the encoder's bytes (8 and 16 bytes)
    assert sorted(a for _, a, _ in asked).count(0) == 2 and len(asked) == 6
    assert sorted(b - a for _, a, b in asked if a > 8) == [8, 16]
