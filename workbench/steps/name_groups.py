"""Optional: names of the groups proposed by the local VLM (e.g. Qwen3.5-9B).

The VLM names every group by its own decision, from a panel of representative, well-recovered
reconstructions; no names or labels are shown to it. The GUI's assistant runs it; it needs the VLM
(``CDI_VLM_PATH``, `workbench.lib.vlm`) and is skipped with a message without it.

Per group of a grouping (step 7): the representatives are the half of the group nearest its mean
in the grouping's own feature space, of these the 16 with the lowest fitted <RF>q (step 6); a
4 x 4 panel of their reconstructions (min-cut placement, each scaled to its maximum, grey; no
text). The prompt holds only general CDI facts (no assumption about the sample) and asks for a
short name, a one-sentence description and one of four categories (single object, multiple
objects, non-physical, unclear) as JSON. Greedy decoding, thinking off; ``--dtype auto``: BF16 on
GPUs with native BF16, else FP32 over the visible GPUs if their memory allows, else FP16
(`workbench.lib.gpu.vlm_plan`).

-> ``<processing>/grouping/<grouping>/names.json``, ``panels/panel_<group>.png``

``--reps-to`` only writes the representatives (no VLM needed).

Usage::

    python -B -m workbench.steps.name_groups --name main --grouping realspace
"""

import argparse
import csv
import json
import os
import re
import time

import numpy as np

from workbench.lib import paths as P
from workbench.lib import vlm as V

CATEGORIES = ["single object", "multiple objects", "non-physical", "unclear"]
PROMPT = (
    "The image shows up to 16 tiles (a small group has fewer: the missing tiles are plain dark grey) from one group of images. Each tile is a real-space image of "
    "an object, reconstructed from a single X-ray diffraction pattern (coherent diffractive imaging, one X-ray pulse "
    "per pattern; a 2D projection); bright = high projected electron density, black = empty space. Each tile is "
    "placed so that the window edge runs through empty space and is scaled to its own maximum; a tile and its "
    "180-degree-rotated copy are equivalent (twin image). An unsupervised method grouped many such images by "
    "similarity; these are typical, well-fitted members of one group.\n"
    "1. Give the group a short name (at most 4 words) for what its tiles have in common.\n"
    "2. Describe their common appearance in one sentence.\n"
    "3. Choose the category that fits the group best: 'single object' (each tile shows one isolated object), "
    "'multiple objects' (each tile shows two or more separate or touching objects), 'non-physical' (features "
    "that are not plausible as a real object, e.g. reconstruction artefacts), or 'unclear'.\n"
    'Answer only with JSON: {"name": "...", "description": "...", "category": "..."}'
)
INFO = (
    "\n\nInformation from the experimenters about the experiment and the sample, in their own words. It describes the whole sample, "
    "not this group: the other groups come from the same sample, so the name must say what sets this group's tiles apart "
    "(their shape, number of objects, size, orientation, artefacts), not the sample's name; use the sample's terms only "
    "where they fit what the tiles show (e.g. 'rods' only for elongated objects). Each tile shows the 64 x 64 pixel "
    "reconstruction window: for sizes in nm use the scale the program computed, if given below, and never compute it "
    "yourself; assume nothing it does not state:\n%s"
)


def prompt(info: str | None = None) -> str:
    """The naming prompt, with the experimenters' information (given to the assistant) appended."""
    return PROMPT + (INFO % info.strip() if info and info.strip() else "")


def panel(rec, idx, tile=128, gap=4):
    from PIL import Image

    from workbench.steps.grouping import prepare

    x = prepare(rec[idx])
    n = 4
    im = np.full((n * tile + (n + 1) * gap, n * tile + (n + 1) * gap), 40, np.uint8)
    for j in range(min(len(x), n * n)):
        t = Image.fromarray((x[j] * 255).astype(np.uint8)).resize((tile, tile), Image.BILINEAR)
        r, c = divmod(j, n)
        im[
            gap + r * (tile + gap) : gap + r * (tile + gap) + tile,
            gap + c * (tile + gap) : gap + c * (tile + gap) + tile,
        ] = np.asarray(t)
    return Image.fromarray(im).convert("RGB")


def _pick(X, rq, idx):
    """A group's representatives: the half of its rows nearest its mean in X, of these the 16 lowest fitted <RF>q."""
    d = np.linalg.norm(X[idx] - X[idx].mean(0), axis=1)
    near = idx[np.argsort(d)[: max(16, len(idx) // 2)]]
    return np.sort(near[np.argsort(np.where(np.isfinite(rq[near]), rq[near], np.inf))[:16]])


def representatives(out: str, gd: str, cases: bool = False):
    """(group per quality.csv row, rq_fit, the min-cut views, {group: the representatives' rows}): per group the half
    nearest its mean in the grouping's own feature space, of these the 16 with the lowest fitted <RF>q. ``cases``: the
    per-case groups of step 7b instead (cases_groups.csv), keyed "fluence,delay,group" (named in the assistant;
    the grouping's feature space, restricted to the case's hits)."""
    from workbench.steps.grouping import embedded

    q = list(csv.DictReader(open(f"{out}/quality.csv")))
    pos = {(r["series"], r["run"], r["shot"]): i for i, r in enumerate(q)}
    lab = np.full(len(q), -1)
    for r in csv.DictReader(open(f"{gd}/groups.csv")):
        lab[pos[(r["series"], r["run"], r["shot"])]] = int(r["group"])
    gs = json.load(open(f"{gd}/summary.json"))
    use = np.where(lab >= 0)[
        0
    ]  # the grouping's own feature space (groups -1 and -2 were not grouped)
    g_args = argparse.Namespace(
        pattern_weight=gs.get("pattern_weight"),
        pattern_prep=gs.get("pattern_prep", "z"),
        Xr=np.load(f"{out}/emb_realspace.npy"),
        Xp=np.load(f"{out}/emb_pattern.npy") if gs.get("pattern_weight") else None,
    )
    Xu, _ = embedded(g_args, use)
    X = np.zeros((len(q), Xu.shape[1]), np.float32)
    X[use] = Xu
    rq = np.array([float(r["rq_fit"]) for r in q])
    rec = np.load(f"{out}/view.npy", mmap_mode="r")
    reps = {}
    if cases:  # every row of cases_groups.csv: its case's group (the main grouping's -1 / -2 rows stay out)
        clab = np.array([""] * len(q), dtype=object)
        for r in csv.DictReader(open(f"{gd}/cases_groups.csv")):
            if int(r["group"]) >= 0:
                clab[pos[(r["series"], r["run"], r["shot"])]] = (
                    f"{float(r['fluence']):g},{float(r['delay']):g},{int(r['group'])}"
                )
        for c in sorted({c for c in clab if c}):
            idx = np.where((clab == c) & (lab >= 0))[0]
            if len(idx):
                reps[c] = _pick(X, rq, idx)
        return clab, rq, rec, reps
    for g in sorted(set(lab[lab >= 0].tolist())):
        reps[g] = _pick(X, rq, np.where(lab == g)[0])
    return lab, rq, rec, reps


def answer_row(g, lab, rq, idx, txt, sec) -> dict:
    """One group's entry of names.json from the VLM's answer."""
    return {
        "group": int(g),
        "n": int((lab == g).sum()),
        "rq_rep_median": float(np.median(rq[idx])),
        "rq_group_median": float(np.nanmedian(rq[lab == g])),
        "raw": txt,
        **parse(txt),
        "sec": sec,
    }


def parse(s):
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {
            k: v
            for k, v in re.findall(r'"(name|description|category)"\s*:\s*"([^"]*)"', m.group(0))
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main", help="the processing name: <data>/processing/<name>")
    ap.add_argument("--grouping", default="realspace", help="the grouping of step 7")
    ap.add_argument(
        "--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"], help="VLM precision"
    )
    ap.add_argument(
        "--reps-to",
        default="",
        help="only the representatives, to this .npz (the GUI's assistant: computed in "
        "a process of their own, as sklearn's PCA and torch's threads do not mix in the GUI's process)",
    )
    ap.add_argument(
        "--cases", action="store_true", help="with --reps-to: the per-case groups of step 7b"
    )
    a = ap.parse_args()
    out = P.processing_dir(a.name)
    gd = P.grouping_dir(a.name, a.grouping)
    if a.reps_to:
        lab, rq, _, reps = representatives(out, gd, cases=a.cases)
        g = np.array(list(reps), dtype=str if a.cases else int)
        np.savez(
            a.reps_to + ".tmp.npz",
            lab=np.asarray(lab, dtype=str if a.cases else int),
            rq=rq,
            groups=g,
            idx=np.array(
                [np.pad(reps[k], (0, 16 - len(reps[k])), constant_values=-1) for k in reps]
            ).reshape(len(g), 16),
        )
        os.replace(a.reps_to + ".tmp.npz", a.reps_to)
        return
    ok, why = V.VLMStatus()
    if not ok:
        print(
            f"group naming skipped: no VLM ({why}); set CDI_VLM_PATH to a local Qwen3.5-9B",
            flush=True,
        )
        return
    rd = f"{gd}/panels"
    os.makedirs(rd, exist_ok=True)
    lab, rq, rec, reps = representatives(out, gd)
    for g, idx in reps.items():
        panel(rec, idx).save(f"{rd}/panel_{g}.png")
    repo = V.PATH
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(repo)
    n = torch.cuda.device_count()
    from workbench.lib.gpu import (
        vlm_plan,
    )  # auto = BF16 on native-BF16 GPUs, else FP32 (over the GPUs), else FP16

    for i in range(n):
        torch.zeros(1, device=f"cuda:{i}")
    plan = vlm_plan(a.dtype, list(range(n)))
    a.dtype = plan["prec"]
    print(f"VLM precision: {plan['note']} ({torch.cuda.get_device_name(0)})", flush=True)
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype]
    model = AutoModelForImageTextToText.from_pretrained(
        repo, dtype=dt, device_map=plan["device_map"], max_memory=plan["max_memory"]
    ).eval()
    dev = next(model.parameters()).device
    load = time.time() - t0
    ask = prompt()
    res = {
        "model": V.VLMName(),
        "dtype": a.dtype,
        "grouping": a.grouping,
        "prompt": ask,
        "load_sec": load,
        "answers": [],
    }
    from PIL import Image

    for g, idx in reps.items():
        im = Image.open(f"{rd}/panel_{g}.png").convert("RGB")
        msgs = [
            {
                "role": "user",
                "content": [{"type": "image", "image": im}, {"type": "text", "text": ask}],
            }
        ]
        kw = dict(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        try:
            inp = proc.apply_chat_template(msgs, enable_thinking=False, **kw)
        except TypeError:
            inp = proc.apply_chat_template(msgs, **kw)
        inp = inp.to(dev)
        t1 = time.time()
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=512, do_sample=False)  # was 200 (a cap only)
        txt = proc.tokenizer.decode(o[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        res["answers"].append(answer_row(g, lab, rq, idx, txt, time.time() - t1))
        p = res["answers"][-1]
        print(f"[progress] {len(res['answers'])}/{len(reps)}", flush=True)
        print(
            f"group {g:2d} (n {int((lab == g).sum()):5d}, <RF>q {np.nanmedian(rq[lab == g]):.2f}): "
            f"{p.get('category', '?'):17s} | {p.get('name', '?')} | {p.get('description', txt[:120])}",
            flush=True,
        )
    with P.atomic_open(f"{gd}/names.json") as fh:
        json.dump(res, fh, indent=1)
    print(f"-> {gd}/names.json (load {load:.0f} s, total {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
