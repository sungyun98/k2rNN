"""Export of selected hits from the Refine tab: per hit the metadata, the patterns, the model images, every
refinement trial with its parameters and the fitted and unfitted metrics; floats in FP32, masks as uint8.

Formats: HDF5 (.h5; a group per hit, attributes for the metadata, JSON strings for nested values), MATLAB (.mat, v5
via scipy; a struct per hit, nested values as JSON strings), NumPy (.npz; keys "<group>/<name>", the metadata as a
JSON string) and PyTorch (.pt; dicts of tensors). Mode "per_shot": one file per hit named
<series>_run<run>_shot<shot>.<ext>; mode "single": all hits in one file (<name>.<ext>).
"""

import json
import os
import re
import time

import numpy as np

EXT = {"h5": "h5", "mat": "mat", "npz": "npz", "pt": "pt"}


def shot_id(meta) -> str:
    return f"{meta['series']}_run{int(meta['run']):05d}_shot{int(meta['shot']):05d}"


def _f32(x):
    a = np.asarray(x)
    return a.astype(np.float32) if a.dtype.kind == "f" else a


def _unique(path):
    """The path, or one with the time and a counter (two exports in the same second do not overwrite each other)."""
    if not os.path.exists(path):
        return path
    b, e = os.path.splitext(path)
    k, out = 1, f"{b}_{time.strftime('%Y%m%d_%H%M%S')}{e}"
    while os.path.exists(out):
        k += 1
        out = f"{b}_{time.strftime('%Y%m%d_%H%M%S')}_{k}{e}"
    return out


def _write_h5(path, recs):
    import h5py

    with h5py.File(path, "w") as f:
        f.attrs["format"] = "CDI Workbench export; floats FP32"
        for r in recs:
            g = f.create_group(shot_id(r["meta"]))
            for k, v in r["meta"].items():
                g.attrs[k] = (json.dumps(v, default=float) if isinstance(v, (dict, list)) else "" if v is None
                              else np.float32(v) if isinstance(v, float) else v)  # fmt: skip
            for k, v in r["arrays"].items():
                g.create_dataset(k, data=_f32(v), compression="gzip", compression_opts=4)
            for k, v in r["model"].items():
                g.attrs[f"model_{k}"] = (
                    "" if v is None else np.float32(v) if isinstance(v, float) else v
                )  # None is no attribute value
            t = g.create_group("trials")
            for k, v in r["trials"].items():
                if isinstance(v, np.ndarray):
                    t.create_dataset(k, data=_f32(v), compression="gzip", compression_opts=4)
                else:
                    t.create_dataset(k, data=np.array(v, dtype=h5py.string_dtype()))


def _mat_struct(r):
    d = {"meta": {k: ("" if v is None else json.dumps(v, default=float) if isinstance(v, (dict, list))
                      else np.float32(v) if isinstance(v, float) else v) for k, v in r["meta"].items()}}  # fmt: skip
    d.update({k: _f32(v) for k, v in r["arrays"].items()})
    d["model"] = {k: (np.float32(v) if isinstance(v, float) else v) for k, v in r["model"].items()}
    d["trials"] = {
        k: (_f32(v) if isinstance(v, np.ndarray) else np.array(v, dtype=object))
        for k, v in r["trials"].items()
    }
    return d


def _write_mat(path, recs, single):
    from scipy.io import savemat

    if single:
        cell = np.empty(len(recs), dtype=object)
        for i, r in enumerate(recs):
            cell[i] = _mat_struct(r)
        names = np.array([shot_id(r["meta"]) for r in recs], dtype=object)
        savemat(
            path, {"shots": cell, "shot_ids": names}, do_compression=True, long_field_names=True
        )
    else:
        savemat(path, {"shot": _mat_struct(recs[0])}, do_compression=True, long_field_names=True)


def _npz_items(r, pre):
    out = {f"{pre}meta": np.array(json.dumps(r["meta"], default=float))}
    out.update({f"{pre}{k}": _f32(v) for k, v in r["arrays"].items()})
    out[f"{pre}model"] = np.array(json.dumps(r["model"], default=float))
    for k, v in r["trials"].items():
        out[f"{pre}trials/{k}"] = _f32(v) if isinstance(v, np.ndarray) else np.array(v)
    return out


def _write_npz(path, recs, single):
    items = {}
    for r in recs:
        items.update(_npz_items(r, f"{shot_id(r['meta'])}/" if single else ""))
    np.savez_compressed(path, **items)


def _pt_dict(r):
    import torch

    def t(v):
        return torch.from_numpy(np.ascontiguousarray(_f32(v))) if isinstance(v, np.ndarray) else v

    return {"meta": r["meta"], **{k: t(v) for k, v in r["arrays"].items()}, "model": r["model"],
            "trials": {k: t(v) for k, v in r["trials"].items()}}  # fmt: skip


def _write_pt(path, recs, single):
    import torch

    torch.save(
        {"shots": {shot_id(r["meta"]): _pt_dict(r) for r in recs}} if single else _pt_dict(recs[0]),
        path,
    )


def write(recs, fmt, mode, outdir, name="refine_export"):
    """Write the records; returns the written paths (existing files are not overwritten: a time stamp is added)."""
    if fmt not in EXT:
        raise ValueError(f"unknown format {fmt}")
    os.makedirs(outdir, exist_ok=True)
    groups = [recs] if mode == "single" else [[r] for r in recs]
    paths = []
    for g in groups:
        base = re.sub(r"[^\w.\-]+", "_", name) if mode == "single" else shot_id(g[0]["meta"])
        path = _unique(os.path.join(outdir, f"{base}.{EXT[fmt]}"))
        single = mode == "single"
        if fmt == "h5":
            _write_h5(path, g)
        elif fmt == "mat":
            _write_mat(path, g, single)
        elif fmt == "npz":
            _write_npz(path, g, single)
        else:
            _write_pt(path, g, single)
        paths.append(path)
    return paths
