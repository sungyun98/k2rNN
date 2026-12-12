"""CDI Workbench: a local web application for single-shot coherent diffraction imaging data. It runs the processing
steps (1-7 and the + steps), shows the hits and their k2rNN reconstructions, refines selected hits iteratively, views
runs as they are measured and offers an optional assistant (a local vision-language model). Local only: bind it to
127.0.0.1 and open it through an SSH tunnel; it has no authentication and contacts no external service (except Google
Sheets when you use the run-log import).

Tabs (static/index.html, app.js, imgview.js):
- Pipeline: the configuration (data locations, run logs and their columns, detector code, the steps' settings, GPUs),
  the numbered steps (subprocesses ``python -m workbench.steps.<step>``, logs in the log directory) with progress, ETA
  and stop, a resource monitor and the assistant (it answers and proposes actions from a fixed list; an action runs
  only after you press Apply);
- Groups: the groups of step 7 (representatives, names proposed by the assistant, default exclusion; keep / exclude),
  per case (fluence + delay) with the full-data groups or, optionally, the per-case grouping;
- Hits: one hit at a time (reconstruction and pattern in interactive viewers), a strip of the hits of a group or a
  selection in a chosen order (e.g. the recommendation's priority); Single / Multiple / Non-hit labels (keys S / M / H /
  C, arrows);
  the recommendations (+ step) from the labels;
- Refine: iterative refinement of queued hits (``phaseretrieval``: GPS-R / GPS-F / HIO / RAAR) from k2rNN's output with
  an editable support and pattern mask; every trial is kept with its fitted <D>q / <RF>q until removed; a trial can be
  the hit's final image; export of the ticked hits (HDF5, MATLAB, NumPy, PyTorch);
- Delay tree: the + step on the labelled singles, with the assistant's comments;
- Run viewer: one or several runs (the photon cache, the run viewer's own cache or the raw files): photons, manual or
  automatic centre, binning, one-click reconstruction, labels (labels_viewer.csv, usable as a reference label file).

State (``--state``): project.json (configuration; the selection: kept / excluded groups, hits queued for refinement),
refine/<processing>/<hit>/ (refinement trials), assistant.json (the assistant's conversation; .bak: the last one
cleared), tree_reps.json (the delay tree's chosen node images), exports/. Your hit labels: <cache directory>/
labels_user.csv; the delay tree's comments: <processing>/delay_tree/comments.json; the group names:
<processing>/grouping/<grouping>/names.json.

Usage (on the GPU server):  python -m workbench.app --state DIR --logs DIR --port 8765 --host 127.0.0.1
then on your computer:     ssh -L 8765:localhost:8765 <server>   and open http://localhost:8765
"""

import argparse
import base64
import collections
import csv
import glob
import io
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from workbench import Versions
from workbench import compute as CM
from workbench import workflow as W

REPO = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)  # the repository root (the steps run from here)
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
DETECTORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "detectors")
# files in workbench/detectors that are not detector codes: the checker and the template to copy
NOT_DETECTOR_CODES = ("check.py", "template.py", "__init__.py")
os.environ.setdefault(
    "CUDA_DEVICE_ORDER", "PCI_BUS_ID"
)  # in-process cuda indices = nvidia-smi's (as the jobs)
APP_NAME = "CDI Workbench"
MODEL_NAME = CM.MODEL_NAME


def _smi_gpus() -> list[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=10).stdout  # fmt: skip
        return [int(x) for x in out.split()]
    except Exception:  # noqa: BLE001
        return []


# every GPU of the host is offered; a configured GPU the host lacks (a configuration from another computer) is dropped
GPUS = _smi_gpus()
if GPUS and os.environ.get("CUDA_VISIBLE_DEVICES") is None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, GPUS))
# the state and log directories (``--state`` / ``--logs``; ``set_dirs``)
STATE = os.path.abspath(os.environ.get("CDI_WORKBENCH_STATE") or "workbench_state")
LOGS = os.path.abspath(os.environ.get("CDI_WORKBENCH_LOGS") or "workbench_logs")
PROJECT = os.path.join(STATE, "project.json")
PY = os.environ.get("CDI_WORKBENCH_PYTHON") or sys.executable  # the Python of the steps

# ---------- configuration ------------------------------------------------------------------------------------------
# (key, label, default, kind, options, section, help); kind: text / int / float / select / combo (free text with
# suggestions) / dir / file (with a server-side browser) / texts, dirs, files (lists with + and x) / gpus;
# options: a list, or "@name" (a list of /api/options: plain values or {value, text}).
# The sections are named by the steps that use their settings.
SEC3 = "Steps 3a / 3b: photon cache"
SEC5 = "Steps 5–7: hits, reconstruction, grouping"
SECA = "Advanced (the grouping is set by step 7a)"
SECP = "Recommendations and delay tree (+ steps)"
SECG = "Run log from Google Sheets"
SECM = "Models"
SCHEMA = [
    ("data_dir", "Data directory", "~/cdi_workbench", "dir", None, "Data",
     "where the steps write their outputs: the index (step 1), the calibration (2a), the beam centre (2b), the photon "
     "statistics (4) and the processings of steps 5–7 and + (processing/<name>); default ~/cdi_workbench (made when "
     "the first step runs); required before any step runs"),
    ("cache_dir", "Cache directory", "", "dir", None, "Data",
     "the photon cache of steps 3a / 3b (one HDF5 file per run); your hit labels are kept here too (labels_user.csv); "
     "empty: <data directory>/cache"),
    ("viewer_cache_dir", "Run viewer cache directory", "", "dir", None, "Data",
     "the run viewer's own caches (its own calibration) and its labels (labels_viewer.csv); the steps never read its "
     "caches; step 5 uses its labels at once (Single / Multiple always hits, Non-hit always background), the "
     "recommendations and the delay tree once labels_viewer.csv is a reference label file; empty: <data "
     "directory>/viewer_cache"),
    ("raw_dir", "Raw data directories", [], "dirs", None, "Data",
     "directories that contain the run directories (read only); a run is taken from the first that has it"),
    ("run_log", "Run logs (CSV)", [], "files", None, "Data",
     "one row per run (e.g. a Google Sheets log: File > Download > Comma-separated values, or the Google Sheet tab of "
     "Browse… here); several are read in turn"),
    ("gs_key", "Service-account key (JSON)", "", "file", None, SECG,
     "your Google service account's key file (see the README); share the spreadsheet with the account's e-mail "
     "(client_email in the key file); read only. Keep the key file outside the repository"),
    ("gs_document", "Spreadsheet (document)", "", "text", None, SECG, "the name of the Google spreadsheet"),
    ("gs_sheets", "Sheets", [], "texts", None, SECG,
     "the sheets (tabs) of the document kept as run logs, e.g. one per day: each has its own CSV"),
    ("gs_csv_dir", "CSV directory", "", "dir", None, SECG,
     "where the sheets' CSVs are written, <directory>/<sheet>.csv (empty: <data directory>/run_logs): "
     "the four run-log columns (named as below), Cached, Log; each is added to the run logs"),
    ("log_col_series", "Log column: prefix (series)", "Prefix", "select", "@log_columns", "Data",
     "the column of the run log with the prefix of the run's raw file names (the series of the label and export files)"),
    ("log_col_run", "Log column: run number", "Run #", "select", "@log_columns", "Data", "the column with the run number"),
    ("log_col_fluence", "Log column: pump fluence", "Fluence", "select", "@log_columns", "Data",
     "the column with the pump fluence (any unit, e.g. 'Fluence (mJ/cm2)'; 0 = no pump)"),
    ("log_col_delay", "Log column: delay", "Delay", "select", "@log_columns", "Data",
     "the column with the pump-probe delay (any unit: a unit in parentheses in the column name is shown, e.g. 'Delay (fs)'; without one, ps)"),
    ("sample_filter", "Prefixes to include", [], "texts", None, "Data",
     "only the runs whose prefix contains one of these texts (no entry: all runs)"),
    ("detector_code", "Detector code", "jf4m_palxfel_v3", "file", "@detectors", "Data",
     "a Python file with the detector geometry and the raw-file layout (see the README to add one); bundled for the "
     "PAL-XFEL JUNGFRAU 4M: workbench/detectors/jf4m_palxfel_v1.py (2020A-2023B), v2 (2024A-2024B), v3 (2025A-2026B)"),
    ("reference_labels", "Reference label files (CSV)", [], "files", None, "Data",
     "earlier labels, one file per source (columns series, run, shot, label = Single / Multiple / Non-hit; the source "
     "is the file name without labels_, e.g. labels_viewer.csv); used like your labels by step 5, the recommendations, "
     "the delay tree and the label selections of Hits / Refine; yours take precedence, and between files the first "
     "listed wins"),
    ("model_path", "k2rNN checkpoint", "", "file", None, SECM,
     "the k2rNN weights used by step 6 and inside the GUI; empty: $CDI_WORKBENCH_MODEL, else pretrained/k2rnn.pt in "
     "the repository (a relative path is taken relative to the repository root)"),
    ("encoder_path", "Vision encoder directory", "", "dir", None, SECM,
     "the vision encoder of Qwen3.5-9B alone (0.85 GiB; python -m workbench.lib.vlm get-encoder --out DIR): it makes the "
     "real-space embedding of step 6 used by the grouping, the recommendations and the delay tree, as in the paper. "
     "Empty: $CDI_WORKBENCH_ENCODER, else the VLM weights directory; none: k2rNN's pattern features instead"),
    ("vlm_path", "VLM weights directory", "", "dir", None, SECM,
     "a local Qwen3.5-9B checkpoint (Hugging Face format, 18 GiB): the assistant (group names, comments, questions); "
     "also the vision encoder when no vision encoder directory is set. Empty: $CDI_WORKBENCH_VLM; none: the assistant "
     "is off"),
    ("vllm_python", "vLLM Python (optional)", "", "file", None, SECM,
     "the Python executable of a separate environment with vLLM installed, for the faster vLLM engine of the "
     "assistant; empty: $CDI_WORKBENCH_VLLM_PYTHON; none: the transformers engine in the GUI's process"),
    ("binning", "Binning", 2, "select", [{"value": b, "text": f"{b} × {b}"} for b in (1, 2, 3, 4)], SEC3,
     "detector pixels per bin side for the 512 × 512-bin model input (2 × 2: 4 pixels per bin). Steps 3a / 3b cache "
     "this binning (and always 2 × 2); steps 5 and 6 and the Hits / Refine tabs use it. A larger binning covers a "
     "larger q range and so a smaller real-space field of view, of which the model's 64 × 64 output window is 1/8: "
     "a smaller binning fits larger objects, a larger one gives small objects more pixels (Refine can try other "
     "binnings per hit)"),
    ("saturation", "Saturation threshold", None, "float", None, SEC3,
     "steps 3a / 3b mask the pixels at or above this value; empty: no saturation mask"),
    ("saturation_unit", "Saturation unit", "raw", "select", [{"value": "raw", "text": "raw (detector units)"},
     {"value": "photon", "text": "photons"}], SEC3, "unit of the saturation threshold"),
    ("cache_workers", "CPU workers: photon cache (3a / 3b)", 8, "int", None, "Resources",
     "worker processes that read the raw frames and write the photon cache (steps 3a / 3b; also Refine's other "
     "binnings): every shot of every run is read from the raw files; on a network file system more than ~8 parallel "
     "readers tend to slow each other down"),
    ("workers", "CPU workers: other steps", min(32, max(2, (os.cpu_count() or 8) // 4)), "int", None, "Resources",
     "worker processes of the other CPU steps (2a, 2b, 4) and of the reading in step 5: they read sampled shots or the "
     "compressed photon cache and do more work per byte, so more workers help"),
    ("processing", "Processing name (steps 5–7, +)", "main", "combo", "@processings", SEC5,
     "the name of one processing of steps 5–7 and +: step 5 writes it (<data directory>/processing/<name>), the later steps add to "
     "it and the tabs show it; pick an earlier one to view it, or type a new name to process again without "
     "overwriting (the photon cache of step 3 is separate: the Cache directory)"),
    ("hit_method", "Step 5 method", "dq_structure", "select", "@hit_methods", SEC5,
     "how step 5 builds each run's background template and calls the hits (each choice has its own tooltip): "
     "every shot outside the background pool is a hit, so a cleaner pool means more hits; changing it marks "
     "step 5 as outdated"),
    ("excess_sigma", "No-excess threshold (sigma)", 0.0, "float", None, SEC5,
     "step 6: a hit whose photons above the run template are ≤ this × √(template photons) goes to group −2 (no excess photons, excluded by default)"),
    ("kmin_share", "Largest group share (k_min)", 0.2, "float", None, SEC5,
     "step 7: the smallest number of groups is the first whose largest group holds at most this share of the hits"),
    ("kmax", "Most groups (k_max)", 32, "int", None, SEC5, "step 7: the largest number of groups tried"),
    ("pattern_weight", "Pattern-embedding weight", None, "float", None, SEC5,
     "step 7 also uses k2rNN's pattern embedding with this weight (0–1, e.g. 0.25); empty: the real-space "
     "embedding only"),
    ("pattern_prep", "Pattern-embedding scaling", "z", "select", [{"value": "z", "text": "z: z-score per feature"},
     {"value": "l2z", "text": "l2z: L2-normalised per hit, then z-score"}], SEC5,
     "how the pattern embedding is scaled before it joins the real-space one, wherever its weight is above 0 (step 7, "
     "the recommendations, the delay tree): z: z-score per feature; l2z: L2-normalised per hit, then z-score"),
    ("centre_file", "Beam centre file (step 2b)", "", "file", "@centre_files", SECA,
     "the beam centre of the cache crops of steps 3a / 3b and of the run viewer's configured centre; empty: step 2b's "
     "result, <data directory>/beam_centre.json (changing the centre makes step 3a rebuild every cached run)"),
    ("grouping", "Grouping (step 7)", "realspace", "combo", "@groupings", SECA,
     "the grouping the Groups / Hits tabs and the + steps use: step 7a sets it to its result when it finishes "
     "(realspace, or realspace+pattern<weight>, with _l2 for the l2z scaling); pick an earlier one to go back"),
    ("recommend_pattern_weight", "Recommendation: pattern-embedding weight", 0.5, "float", None, SECP,
     "step + Update the recommendations: its classifier (learning from your labels and the reference labels, yours "
     "taking precedence on the same hit) also uses k2rNN's pattern embedding with this weight, as step 7's (0–1: "
     "0 = the real-space embedding only, 1 = the pattern embedding only; each embedding at unit total variance)"),
    ("tree_pattern_weight", "Tree: pattern-embedding weight", 0.0, "float", None, SECP,
     "the delay tree's similarity (node medoids, transport cost, delay similarity) also from k2rNN's "
     "pattern embedding with this weight, as step 7's (0–1: 0 = the real-space embedding only, 1 = the pattern "
     "embedding only); its real-space embedding is made again for refined final images"),
    ("tree_round_aspect", "Tree: isotropic below aspect", 1.1, "float", None, SECP,
     "singles with a long / short axis ratio below this form the isotropic class (spheres, regular polygons, rods seen "
     "end-on; 1.1: rods that gradually become isotropic stay elongated until nearly so)"),
    ("tree_polygon", "Tree: polygon order", "auto", "select", [{"value": "auto", "text": "auto (3 and / or 4 from the data)"},
     {"value": "none", "text": "none"}, {"value": "3", "text": "3 (triangles)"}, {"value": "4", "text": "4 (squares)"}], SECP,
     "polygonal particles: with an order found (or given), the singles with that k-fold symmetry (stretch removed) form "
     "their own family: regular ones in sectors of their orientation (◀▶ / ▲▼ for triangles), stretched ones by their "
     "stretch axis; the tiles show the major family"),
    ("tree_sectors", "Tree: orientation sectors", "auto", "select", [{"value": "auto", "text": "auto (at most 3)"}, 1, 2, 3, 4, 5, 6], SECP,
     "the elongated singles by the angle of their real-space long axis (0–90°, ±θ folded), in sectors centred "
     "on equally spaced axis directions, so the two edge sectors (with 0° and 90°) are half as wide as the others: "
     "2 = horizontal (0–45°) / vertical (45–90°), 3 = 0–22.5° / 22.5–67.5° / 67.5–90°, 4 = 0–15° / 15–45° / 45–75° / 75–90°, ...; "
     "auto: the most (at most 3) with at least the minimum below per delay and sector (median over the delays with "
     "elongated singles)"),
    ("tree_baseline", "Tree: population baseline", "intact", "select",
     [{"value": "intact", "text": "intact (no pump)"}, {"value": "le0", "text": "delays ≤ 0"}, {"value": "both", "text": "intact + delays ≤ 0"}], SECP,
     "the singles the shape and size changes are measured against: the intact singles (no pump), the pumped singles "
     "at delays ≤ 0 (before the pump acts), or both pooled; a small or hand-picked baseline biases every comparison"),
    ("tree_aspect_cuts", "Tree: aspect cuts of the nodes", "auto", "text", None, SECP,
     "the aspect ratios that cut the elongated singles into node lanes above the isotropic cut, e.g. 1.6, 2.4; auto: the "
     "valleys of the aspect density that recur in ≥ 80 % of bootstrap resamples (none for one mode)"),
    ("tree_min_cell", "Tree: auto sectors, singles per delay and sector", 3, "int", None, SECP,
     "auto sectors: the median number of singles per delay and sector at least this (long delays have few singles)"),
    ("gpus", "GPUs", ",".join(str(g) for g in GPUS), "gpus", "@gpus", "Resources",
     "the GPUs of every task. The first checked GPU: the work inside the GUI (k2rNN in Hits and Refine, other "
     "binnings, the fitted ⟨D⟩q / ⟨RF⟩q, Refine trials with one seed, the run viewer) and the "
     "VLM. Long one-GPU steps (7a, 7b, recommendations, delay tree): the next checked GPUs, one step each in the order "
     "started (a step waits for a free one; with one GPU checked, they run one at a time on it). Steps 5-6 and Refine "
     "trials with several seeds: every checked GPU that no long one-GPU step holds. The VLM uses more than the first "
     "GPU only when it needs the memory. Default: every GPU of this computer"),
    ("vlm_precision", "VLM precision (assistant)", "auto", "select", ["auto", {"value": "fp32", "text": "FP32"},
     {"value": "bf16", "text": "BF16"}, {"value": "fp16", "text": "FP16 (fallback, less accurate)"}], "Resources",
     "auto: BF16 on GPUs with native BF16; otherwise FP32 (~38 GB, spread over the GPUs when one is too small) if the "
     "free memory allows, else FP16 (a fallback, less accurate)"),
    ("vlm_engine", "VLM engine (assistant)", "auto", "select", ["auto", {"value": "vllm", "text": "vLLM (own process, faster)"},
     {"value": "transformers", "text": "transformers (in the GUI's process)"}], "Resources",
     "vllm: a vLLM server process of its own (the 'vLLM Python' setting under Models; local only, no usage statistics), faster; BF16 on "
     "the first GPU, on the first two when one lacks the memory. transformers: in the GUI's process. auto: vllm when "
     "the vLLM Python is set and the first GPU has native BF16 with BF16 / auto precision, else transformers"),
]  # fmt: skip
DEFAULT = {"config": {k: v for k, _, v, *_ in SCHEMA},
           "selection": {"keep": None, "exclude": None, "refine": []}}  # fmt: skip
LISTS = {k for k, _, _, kd, *_ in SCHEMA if kd in ("texts", "dirs", "files")}


def as_list(v):
    if v in (None, ""):
        return []
    return [x for x in v if x not in (None, "")] if isinstance(v, list) else [v]


def load_project():
    p = json.load(open(PROJECT)) if os.path.exists(PROJECT) else json.loads(json.dumps(DEFAULT))
    p["config"] = {
        k: p["config"].get(k, v) for k, v in DEFAULT["config"].items()
    }  # unknown keys dropped
    for k in LISTS:
        if not isinstance(p["config"][k], list):
            p["config"][k] = as_list(p["config"][k])
    p.setdefault("selection", {})
    for k, v in DEFAULT["selection"].items():
        p["selection"].setdefault(k, json.loads(json.dumps(v)))
    return p


PLOCK = threading.RLock()  # project.json: every change is a read-modify-write under this lock


def save_project(p):
    with PLOCK:
        os.makedirs(os.path.dirname(PROJECT), exist_ok=True)
        tmp = PROJECT + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(p, fh, indent=1)
        os.replace(tmp, PROJECT)


def tail_text(f, n: int) -> str:
    """The last ``n`` bytes of a text file (a job log can be long)."""
    with open(f, "rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - n))
        return fh.read().decode(errors="replace")


def update_project(fn):
    """Apply ``fn(project)`` to the project as it is on disk now and save it (no change of another thread is lost)."""
    with PLOCK:
        p = load_project()
        fn(p)
        save_project(p)
        return p


def set_dirs(state: str, logs: str) -> None:
    """The state and log directories (``--state`` / ``--logs``)."""
    global STATE, LOGS, PROJECT, ASSIST_FILE
    STATE, LOGS = (
        os.path.abspath(os.path.expanduser(state)),
        os.path.abspath(os.path.expanduser(logs)),
    )
    PROJECT, ASSIST_FILE = (
        os.path.join(STATE, "project.json"),
        os.path.join(STATE, "assistant.json"),
    )
    H.STATE, H.LOGS, H.PROJECT = STATE, LOGS, PROJECT


def D(cfg) -> str:
    """The data directory (empty in the configuration: <state>/data, shown until one is set; no step runs then)."""
    return os.path.expanduser(cfg.get("data_dir") or os.path.join(STATE, "data"))


def C(cfg) -> str:
    return os.path.expanduser(cfg.get("cache_dir") or os.path.join(D(cfg), "cache"))


def centre_path(cfg) -> str:
    """The beam centre file: the configured one, else step 2b's result in the data directory."""
    return cfg.get("centre_file") or os.path.join(D(cfg), "beam_centre.json")


def V(cfg) -> str:
    """The run viewer's own cache directory (never read by the pipeline)."""
    return os.path.expanduser(cfg.get("viewer_cache_dir") or os.path.join(D(cfg), "viewer_cache"))


def PD(cfg) -> str:
    """The configured processing's directory (steps 5-7, +)."""
    return os.path.join(D(cfg), "processing", cfg.get("processing") or "main")


def groupings(cfg) -> list[str]:
    """The groupings of step 7 in the configured processing, newest first."""
    gd = os.path.join(PD(cfg), "grouping")
    if not os.path.isdir(gd):
        return []
    have = [g for g in os.listdir(gd) if os.path.exists(os.path.join(gd, g, "summary.json"))]
    return sorted(have, key=lambda g: -os.path.getmtime(os.path.join(gd, g, "summary.json")))


def GD(cfg) -> str:
    """The configured grouping's directory; if it does not exist in this processing (e.g. a new processing name or a
    failed step 7), the newest grouping there."""
    gd = os.path.join(PD(cfg), "grouping", cfg.get("grouping") or "realspace")
    if not os.path.exists(os.path.join(gd, "summary.json")):
        have = groupings(cfg)
        if have:
            gd = os.path.join(PD(cfg), "grouping", have[0])
    return gd


# ---------- your shot labels: <cache>/labels_user.csv (series, run, shot, label Single / Multiple / Non-hit, time,
# source) ------------------------------------------------------------------------------------------------------------
LAB_LOCK = threading.Lock()
LAB_UPDATE = threading.Lock()  # read-modify-write of the labels (requests run in threads)
REPS_LOCK = threading.Lock()  # the node images and the tree comments
PLOT_LOCK = (
    threading.Lock()
)  # pyplot's global state is not thread-safe (comment tasks run in parallel threads)


def plotting(fn):
    """One figure at a time (``PLOT_LOCK``)."""

    def wrapped(*a, **k):
        with PLOT_LOCK:
            return fn(*a, **k)

    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


VLM_LOCK = (
    threading.RLock()
)  # one load of the VLM at a time (re-entrant: a reload unloads the old model under it)


LABEL_TEXT = {1: "Single", 0: "Multiple", -1: "Non-hit"}


def label_value(x) -> int:
    """1 single / 0 multiple / -1 non-hit from "Single" / "Multiple" / "Non-hit" (also "Non-single" of older files as
    multiple, "Background" as non-hit; or 1 / 0 / -1)."""
    t = str(x).strip().lower()
    if t in ("1", "single"):
        return 1
    if t == "-1" or t.startswith(("non-hit", "nonhit", "background")):
        return -1
    return 0


def label_text(x) -> str:
    """A reference label as shown: "Non-single" (older files) and 0 read as "Multiple", 1 as "Single", -1 and
    "Background" as "Non-hit"; other texts unchanged."""
    t = str(x).strip()
    if t == "-1" or t.lower().startswith(("background", "nonhit", "non-hit")):
        return "Non-hit"
    if t == "0" or t.lower().startswith("non-single"):
        return (
            "Multiple" + t[len("non-single") :]
            if t.lower().startswith("non-single")
            else "Multiple"
        )
    return "Single" if t == "1" else t


def labels_file(cfg):
    return os.environ.get("CDI_WORKBENCH_LABELS") or os.path.join(C(cfg), "labels_user.csv")


def vlabels_file(cfg):
    """The run viewer's labels (a reference label file once listed in the configuration)."""
    return os.environ.get("CDI_WORKBENCH_VIEWER_LABELS") or os.path.join(
        V(cfg), "labels_viewer.csv"
    )


_CSV: dict = {}  # path -> ((mtime_ns, size), parsed): label files parsed once until they change


def _stamp(f):
    st = os.stat(f)
    return st.st_mtime_ns, st.st_size


def _label_rows(cfg, f=None) -> dict:
    f = f or labels_file(cfg)
    if not os.path.exists(f):
        return {}
    with LAB_LOCK:
        st = _stamp(f)
        if f not in _CSV or _CSV[f][0] != st:
            _CSV[f] = (st, {"|".join((r["series"], r["run"], r["shot"])): (label_value(r["label"]), r.get("time", ""),
                                                                           r.get("source") or "hits")
                            for r in csv.DictReader(open(f))})  # fmt: skip
        return dict(_CSV[f][1])


RUN_LABELS = (
    "White",
    "Dark",
)  # White: X-rays without sample (never a hit, no template); Dark: no X-rays (left out)


def run_labels_file(cfg):
    """The run labels (Run viewer's run table): next to your shot labels."""
    return os.environ.get("CDI_WORKBENCH_RUN_LABELS") or os.path.join(C(cfg), "run_labels.csv")


def read_run_labels(cfg) -> dict:
    """``{(series, run): "White" | "Dark"}``."""
    f, out = run_labels_file(cfg), {}
    if os.path.exists(f):
        with open(f, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                t = str(r.get("label", "")).strip().capitalize()
                if t in RUN_LABELS:
                    try:
                        out[(r["series"].strip(), int(float(r["run"])))] = t
                    except (KeyError, ValueError):
                        continue
    return out


def write_run_labels(cfg, lab: dict):
    """Writes the run labels (series, run, label, time); a label keeps its time unless it changed."""
    f = inside_root(run_labels_file(cfg), cfg)
    old = {}
    if os.path.exists(f):
        with open(f, encoding="utf-8-sig", newline="") as fh:
            old = {
                (r["series"], int(float(r["run"]))): (r["label"], r.get("time", ""))
                for r in csv.DictReader(fh)
            }
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f + ".tmp", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "run", "label", "time"])
        for k, v in sorted(lab.items()):
            w.writerow([k[0], k[1], v, old[k][1] if k in old and old[k][0] == v else now])
    os.replace(f + ".tmp", f)


_RUNPH: dict = {}


def run_photons(cfg) -> tuple[dict, float | None]:
    """The median photons per shot of every run (step 4) and the dark level of step 5 (1 % of the 90th percentile
    over the unlabelled runs); ({}, None) before step 4."""
    f = os.path.join(D(cfg), "photon_stats", "shots.csv")
    if not os.path.exists(f):
        return {}, None
    rl = read_run_labels(cfg)
    k = (W.stamp(f), tuple(sorted(rl.items())))
    if _RUNPH.get("k") != k:
        by = collections.defaultdict(list)
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    by[(r["series"], int(r["run"]))].append(float(r["total_intensity_ph_thr0p5"]))
                except (KeyError, ValueError):
                    continue
        free = [v for rk, vs in by.items() if rk not in rl for v in vs] or [
            v for vs in by.values() for v in vs
        ]
        _RUNPH.update(k=k, med={rk: float(np.median(v)) for rk, v in by.items()},
                      dark=0.01 * float(np.percentile(free, 90)) if free else None)  # fmt: skip
    return _RUNPH["med"], _RUNPH["dark"]


def read_labels(cfg, f=None) -> dict:
    return {k: v[0] for k, v in _label_rows(cfg, f).items()}


def check_key(k) -> str:
    """A hit key "series|run|shot"."""
    parts = str(k).split("|") if k else []
    if len(parts) != 3 or not all(parts) or any(c in str(k) for c in ',\n\r"'):
        raise ValueError(f"not a hit key (series|run|shot): {k!r}")
    return str(k)


def write_labels(cfg, lab: dict, source: str | None = None, f=None):
    """Writes the labels; a label keeps its time (and source) unless it changed; ``source``: where new or changed
    labels come from (hits / viewer)."""
    f = inside_root(
        f or labels_file(cfg), cfg
    )  # the GUI writes only inside its configured directories
    old = _label_rows(cfg, f)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with LAB_LOCK:
        tmp = f + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["series", "run", "shot", "label", "time", "source"])
            for k, v in lab.items():
                same = k in old and old[k][0] == int(v)
                t = old[k][1] if same and old[k][1] else now
                src = old[k][2] if same else (source or (old[k][2] if k in old else "hits"))
                w.writerow([*k.split("|"), LABEL_TEXT[int(v)], t, src])
        os.replace(tmp, f)


def reference_labels(cfg) -> dict:
    """{key: "<source>: Single / Multiple"} of the reference label files (the first file wins; "Non-single" of older
    files reads as "Multiple")."""
    out = {}
    for f in as_list(cfg.get("reference_labels")):
        if not os.path.exists(f):
            continue
        st, key = _stamp(f), ("ref", f)
        if key not in _CSV or _CSV[key][0] != st:
            src = os.path.splitext(os.path.basename(f))[0]
            src = src[len("labels_") :] if src.startswith("labels_") else src
            rows = {}
            for r in csv.DictReader(open(f, encoding="utf-8-sig", newline="")):
                rows.setdefault(
                    "|".join((r["series"], r["run"], r["shot"])), f"{src}: {label_text(r['label'])}"
                )
            _CSV[key] = (st, rows)
        for k, v in _CSV[key][1].items():
            out.setdefault(k, v)
    return out


def case_counts(cfg) -> list:
    """The processing's hits per (fluence, delay) with their labelled singles and multiples, as the delay tree counts
    them (``singles``: your labels first, then the reference labels); [] before steps 5-6."""
    d = run_data(cfg)
    if d is None:
        return []
    user, ref = read_labels(cfg), reference_labels(cfg)
    one = set(singles(cfg))
    out = {}
    for k, (a, b) in zip(d["keys"], d["case"].tolist()):
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        key = "|".join(k)
        c = out.setdefault((a, b), [0, 0, 0])
        c[2] += 1
        if key in one:
            c[0] += 1
        # a multiple (yours, else the reference's)
        elif user.get(key) == 0 or (
            key not in user
            and label_text(str(ref.get(key, "")).split(": ")[-1]).startswith("Multiple")
        ):
            c[1] += 1
    return [
        {"fluence": a, "delay": b, "singles": s_, "nonsingles": n, "hits": h}
        for (a, b), (s_, n, h) in sorted(out.items())
    ]


def singles(cfg) -> list:
    """The labelled singles: the reference singles (labels starting with "Single") and yours; your multiple labels
    take precedence."""
    user = read_labels(cfg)
    ref = [
        k for k, v in reference_labels(cfg).items() if str(v).split(": ")[-1].startswith("Single")
    ]
    return sorted({k for k in ref if user.get(k, 1) == 1} | {k for k, v in user.items() if v == 1})


def multiples(cfg) -> list:
    """The labelled multiples: the reference multiples (labels starting with "Multiple"; "Non-single" of older files
    reads so) and yours; your other labels take precedence (as the hit counts per case count them)."""
    user = read_labels(cfg)
    ref = [
        k for k, v in reference_labels(cfg).items() if str(v).split(": ")[-1].startswith("Multiple")
    ]
    return sorted({k for k in ref if user.get(k, 0) == 0} | {k for k, v in user.items() if v == 0})


def natural_key(s) -> list:
    """Sort key comparing the numbers in a text as numbers ("Au_2" before "Au_10"); the text between them in lower
    case by code point, a name before its longer versions ("Au" < "Au1" < "Au2" < "Au10" < "Au_1"). The GUI's
    lists sort with the same rule (static/app.js NAT)."""
    return [int(t) if i % 2 else t.lower() for i, t in enumerate(re.split(r"([0-9]+)", str(s)))]


def hit_key_order(keys) -> list:
    """Hit keys ("series|run|shot") in ascending natural order: by series, then run, then shot."""
    return sorted(keys, key=lambda k: [natural_key(x) for x in k.split("|")])


HIT_SETS = ("kept", "all", "labelled", "labelled_user", "singles", "multiples")


def hit_selection(cfg, p, d, group, case=None, mode="full") -> np.ndarray:
    """The hits (indices into the processing's table) of a selection as Hits lists them: ``group`` kept (all kept
    groups), all, labelled (yours + reference), labelled_user (yours only), singles / multiples (labelled, yours +
    reference) or a group number (``mode`` "cases": a per-case group of step 7b); ``case`` "fluence,delay" (empty:
    all cases)."""
    cm = case_mask(d, case)
    g = str(group or "kept")
    if g == "kept":
        keep, _ = selection_sets(p, d)
        sel = cm & np.isin(d["group"], keep)
    elif g == "all":
        sel = cm
    elif g in HIT_SETS:
        ks = (set(read_labels(cfg)) | set(reference_labels(cfg)) if g == "labelled"
              else set(read_labels(cfg)) if g == "labelled_user"
              else set(singles(cfg)) if g == "singles" else set(multiples(cfg)))  # fmt: skip
        sel = cm & np.array(["|".join(k) in ks for k in d["keys"]], bool)
    else:
        grp = d["cgroup"] if mode == "cases" else d["group"]
        sel = cm & (grp == int(g))
    return np.where(sel)[0]


def job_env(cfg) -> dict:
    """The environment of the steps (``workbench.lib.paths``): data locations, detector code and model weights."""
    cols = {"series": cfg["log_col_series"], "run": cfg["log_col_run"], "fluence": cfg["log_col_fluence"],
            "delay": cfg["log_col_delay"]}  # fmt: skip
    return {"CDI_DATA": D(cfg), "CDI_CACHE": C(cfg), "CDI_RAW": os.pathsep.join(as_list(cfg["raw_dir"])),
            "CDI_LOG": os.pathsep.join(as_list(cfg["run_log"])), "CDI_LOG_COLS": json.dumps(cols),
            "CDI_FILTER": json.dumps(as_list(cfg["sample_filter"])),
            "CDI_REFLABELS": os.pathsep.join(as_list(cfg.get("reference_labels"))), "CDI_DETECTOR": cfg["detector_code"] or "",
            "CDI_MODEL": CM.model_path(cfg), "CDI_VLM_PATH": vlm_path(cfg) or "",
            "CDI_ENCODER_PATH": encoder_path(cfg) or ""}  # fmt: skip


# ---------- steps and jobs -----------------------------------------------------------------------------------------
PIPE = (
    "{py} -m workbench.steps"  # the steps of this repository (run with the repository root as cwd)
)
STEPS = {  # id: (command, description); {placeholders} from the configuration
    "s1_index": (f"{PIPE}.index_cache index", "the shots of every run of the run logs (<data directory>/index.csv)"),
    "s2a_calibrate": (f"{PIPE}.index_cache config --workers {{workers}}",
                      "detector histogram calibration from sampled shots: module offsets, provisional gain, bad-value cut"),
    "s2b_centre": (f"{PIPE}.beam_centre --workers {{workers}}",
                   "the beam centre from the brightest shots of sampled runs (Friedel symmetry; ~2 min)"),
    "s3a_cache": (f"{PIPE}.index_cache cache --centre {{centre_file}} --cache-dir {{cache_dir}} --workers {{cache_workers}} "
                  "--binnings {binnings}{sat}", "the photon cache of all runs: crops around the beam centre, binned "
                  "(2 × 2 and the configured binning; one compressed HDF5 file per run); runs cached with the same settings are kept"),
    "s3b_cache_runs": (f"{PIPE}.index_cache cache --centre {{centre_file}} --cache-dir {{cache_dir}} --workers {{cache_workers}} "
                       "--binnings {binnings}{sat} --runs {runs}",
                       "the photon cache of chosen runs (the same files as 3a, which keeps them; the run viewer reads "
                       "them first)"),
    "s4_photons": (f"{PIPE}.photon_stats --cache {{cache_dir}} --workers {{workers}}",
                   "the global gain and the photons of every shot"),
    "s5_hits": (f"{PIPE}.hits --name {{processing}} --method {{method5}} --binning {{binning}} --workers {{workers}} "
                "--labels {labels5} --run-labels {run_labels5}",
                "per-run background templates (Step 5 method); hits = every shot outside its run's background pool"),
    "s6_reconstruct": (f"{PIPE}.reconstruct --name {{processing}} --cache {{cache_dir}} --excess-sigma {{excess_sigma}}",
                       "k2rNN's reconstruction of every hit, its data consistency (⟨D⟩q, ⟨RF⟩q), the real-space and "
                       "pattern embeddings"),
    "s7a_group": (f"{PIPE}.grouping group --name {{processing}} --kmin-share {{kmin_share}} --kmax {{kmax}}"
                  "{pattern}", "k-means groups of the reconstructions (all hits) and the default exclusion"),
    "s7b_group_cases": (f"{PIPE}.grouping condition --name {{processing}} --kmin-share {{kmin_share}} --kmax {{kmax}}"
                        "{pattern}{case}", "optional: the same per case (fluence + delay)"),
    "recommend": (f"{PIPE}.recommend --name {{processing}} --grouping {{grouping_now}} --labels {{labels}} "
                  "--keep {gui}/keep.json --features {rec_features} --w2 {rec_w2} --pattern-prep {pattern_prep}",
                  "the recommendations (p(single) of every hit) from the labels"),
    "delay_tree": (f"{PIPE}.delay_tree --name {{processing}} --labels {{gui}}/singles.csv --finals {{gui}}/finals.npz "
                   "--features {tree_feat} --w2 {tree_w2} --pattern-prep {pattern_prep} --round-aspect {tree_round_aspect} --sectors {tree_sectors} --polygon {tree_polygon} --min-cell {tree_min_cell} "
                   "--baseline {tree_baseline} --aspect-cuts {tree_aspect_cuts}",
                   "the delay tree of the labelled singles (yours and the reference ones)"),
}  # fmt: skip
STEP_NUMBERS = {"s1_index": "1", "s2a_calibrate": "2a", "s2b_centre": "2b", "s3a_cache": "3a", "s3b_cache_runs": "3b",
                "s4_photons": "4", "s5_hits": "5", "s6_reconstruct": "6", "s7a_group": "7a", "s7b_group_cases": "7b",
                "recommend": "+", "delay_tree": "+"}  # fmt: skip
STEP_TITLES = {
    "s1_index": "Index the runs (run log + raw files)", "s2a_calibrate": "Calibrate the detector (offsets, gain, cut)",
    "s2b_centre": "Find the beam centre (raw data)", "s3a_cache": "Build the photon cache",
    "s3b_cache_runs": "Cache chosen runs", "s4_photons": "Photon statistics (gain, photons per shot)",
    "s5_hits": "Background templates and hits", "s6_reconstruct": "Reconstruct the hits (model, quality, embeddings)",
    "s7a_group": "Group the reconstructions", "s7b_group_cases": "Group per case (optional)",
    "recommend": "Update the recommendations", "delay_tree": "Build the delay tree",
}  # fmt: skip
CPU_STEPS = {"s1_index", "s2a_calibrate", "s2b_centre", "s3a_cache", "s3b_cache_runs", "s4_photons"}
ONE_GPU = {
    "s7a_group",
    "s7b_group_cases",
    "recommend",
    "delay_tree",
}  # the others spread over the GPUs
LOCK = threading.Lock()
JOBS: dict = {}
PROGRESS = re.compile(r"\[progress\]\s*(\d+)\s*/\s*(\d+)")
GENERIC = re.compile(r"(?<![\d.:/])(\d+)\s*/\s*(\d+)(?![\d.:/])")


class StepBlocked(ValueError):
    """A step that cannot start now: kind "missing" (an upstream output is missing), "outdated" (an upstream step must
    run first; ``force`` starts it anyway), "conflict" (a running job uses its files), "blocked" (e.g. no labels),
    "vlm"."""

    def __init__(self, msg, kind, steps=(), info=None):
        super().__init__(msg)
        self.kind, self.steps, self.info = kind, list(steps), info or {}


class WaitingProc:
    """A long one-GPU step waiting for a free GPU: counts as running (its files are in use, the chain
    waits for it); started by dispatch_waiting in the order started; Stop cancels it."""

    pid = None

    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode


def gpu_list(cfg) -> list[int]:
    """The checked GPUs (Resources: "GPUs") this computer has, in index order: the first for the work
    inside the GUI and the VLM, the next ones for the long one-GPU steps."""
    out = sorted({int(g) for g in str(cfg.get("gpus") or "").split(",") if g.strip().isdigit()})
    return [g for g in out if not GPUS or g in GPUS]


def held_gpus() -> set:
    """The GPUs that running long one-GPU steps hold (one each)."""
    return {
        j["gpu"]
        for j in list(JOBS.values())
        if j.get("gpu") is not None and j["proc"].poll() is None
    }


def free_one_gpu(cfg):
    """The GPU of a long one-GPU step: the first checked GPU after the first that no such step holds (one checked:
    that one, one step at a time); None: none free now (the step waits)."""
    sel = gpu_list(cfg)
    held = held_gpus()
    return next((g for g in (sel[1:] or sel) if g not in held), None)


def step_gpus(step, cfg) -> list[int]:
    """The GPUs a step may use: none (CPU steps); a long one-GPU step one of the checked GPUs after the first (the
    first when it is the only one); steps 5-6 every checked GPU no long one-GPU step holds (all of them if every one is
    held)."""
    if step in CPU_STEPS:
        return []
    sel = gpu_list(cfg)
    if step in ONE_GPU:
        return sel[1:] or sel
    return [g for g in sel if g not in held_gpus()] or sel


def vlm_shared(step, cfg) -> dict | None:
    """The question (the VLM is never unloaded without asking) when the loaded (or loading) VLM is on a GPU the step
    may use; None: no question (no VLM, or other GPUs)."""
    if step not in STEPS or not (VLM or VLM_STATE["loading"] or VLM_USERS["n"]):
        return None
    shared = sorted(set(step_gpus(step, cfg)) & set(VLM.get("gpus") or gpu_list(cfg)[:1]))
    if not shared:
        return None
    gs = {g["index"]: g for g in gpu_status()}
    return {"step": step, "title": STEP_TITLES.get(step, step), "shared": shared, "vlm_gpus": list(VLM.get("gpus") or []),
            "busy": vlm_status()["busy"], "engine": VLM.get("engine"),
            "free_gb": {g: round((gs[g]["mem_total"] - gs[g]["mem_used"]) / 1024, 1) for g in shared if g in gs and gs[g].get("mem_total")}}  # fmt: skip


def running_jobs():
    """The running jobs as the workflow needs them: step, record key, IO tags, title."""
    with LOCK:
        return [{"step": j["step"], "key": j["key"], "tags": j["tags"], "title": j["title"], "id": j["id"]}
                for j in JOBS.values() if j["proc"].poll() is None]  # fmt: skip


def check_start(step, cfg, force=False):
    """Raises StepBlocked if the step should not start now (see StepBlocked)."""
    running = running_jobs()
    c = W.conflict(step, cfg, H, running)
    if c:
        raise StepBlocked(
            f"wait for the running job '{c}': it uses the files of this step", "conflict"
        )
    st = {x["step"]: x for x in W.status(cfg, H, running)["steps"]}
    me = st.get(step, {})
    if me.get("blocked_by"):
        raise StepBlocked(me["blocked_by"], "blocked")
    deps = [d for d in W.DEPS[step] if st[d]["state"] != "skip"]
    miss = [
        d
        for d in deps
        if st[d]["state"] in ("run", "blocked")
        or (d == "s3a_cache" and not st[d].get("counts", {}).get("cached"))
    ]
    # step 3b needs no index (e.g. during the measurement): the calibration and the centre suffice
    if step == "s3b_cache_runs":
        miss = [d for d in miss if d != "s1_index"]
    if miss:
        raise StepBlocked("run first: " + "; ".join(f"step {STEP_NUMBERS[d]} {STEP_TITLES[d]}: {', '.join(st[d]['reasons']) or st[d]['state']}"
                                                for d in miss), "missing", miss)  # fmt: skip
    old = [d for d in deps if st[d]["state"] in ("outdated", "update") or st[d].get("after")]
    if old and not force and step != "s3b_cache_runs":
        raise StepBlocked("not up to date before this step: " + "; ".join(
            f"step {STEP_NUMBERS[d]} ({', '.join(st[d]['reasons']) or 'after step ' + ', '.join(st[d].get('after', []))})" for d in old),
            "outdated", old)  # fmt: skip


START_LOCK = (
    threading.Lock()
)  # the check before a step and its start are one (no two conflicting jobs at once)
_JOBN = [0]


def start_job(step, p, extra=None):
    """Start a step: if the VLM is on a GPU the step may
    use, ``extra["vlm"]`` says what to do: "alongside" (the step runs beside it) or "unload" (unloaded first; before
    the start lock: waiting under it blocked every other start and the chain); none: StepBlocked "vlm" (the question)."""
    extra = extra or {}
    q = vlm_shared(step, p["config"])
    if q and extra.get("vlm") == "unload":
        release_vlm(wait=True)
    elif q and extra.get("vlm") != "alongside":
        raise StepBlocked(f"the assistant (VLM) is loaded on GPU {', '.join(map(str, q['shared']))}, which this step may use",
                          "vlm", info=q)  # fmt: skip
    with START_LOCK:
        return _start_job(step, p, extra)


def _start_job(step, p, extra=None):
    from workbench.steps import grouping as G

    cfg = p["config"]
    extra = extra or {}
    if step not in STEPS:
        raise ValueError(f"unknown step {step}")
    if not cfg.get("data_dir"):
        raise ValueError("set the Data directory first (Configuration: Data)")
    os.makedirs(D(cfg), exist_ok=True)
    if not cfg.get("detector_code") and step in CPU_STEPS:
        raise ValueError("choose the Detector code first (Configuration: Data)")
    check_start(step, cfg, bool(extra.get("force")))
    gpus = [str(g) for g in step_gpus(step, cfg)]  # a GPU this computer lacks is dropped (gpu_list)
    if not gpus and step not in CPU_STEPS:
        raise ValueError(
            f"no usable GPU selected (Resources){f'; this computer has GPUs {GPUS}' if GPUS else ''}"
        )
    qt = lambda v: shlex.quote(str(v))  # noqa: E731
    sat = (
        ""
        if cfg.get("saturation") in (None, "")
        else f" --saturation {qt(float(cfg['saturation']))} --saturation-unit {qt(cfg['saturation_unit'])}"
    )
    w2 = cfg.get("pattern_weight")
    w2 = (
        None if w2 in (None, "") else min(max(float(w2), 0.0), 1.0)
    )  # within 0-1 (as the + steps' weights)
    pattern = f" --pattern-weight {w2:g} --pattern-prep {qt(cfg['pattern_prep'])}" if w2 else ""
    case = f" --case {shlex.quote(extra['case'])}" if extra.get("case") else ""
    runs = extra.get("runs", "")
    if step == "s3b_cache_runs" and not runs:
        raise ValueError("no run given")
    if step in ("s3a_cache", "s3b_cache_runs") and not os.path.exists(centre_path(cfg)):
        raise ValueError(
            f"no beam centre file ({centre_path(cfg)}): run step 2b first, or choose a file under Advanced"
        )
    if str(cfg["binning"]) not in ("1", "2", "3", "4"):
        raise ValueError(f"Binning: 1-4, not {cfg['binning']!r}")
    binnings = "2" if str(cfg["binning"]) == "2" else f"2,{int(cfg['binning'])}"
    cmd = STEPS[step][0].format(**{**{k: qt(v) for k, v in cfg.items() if isinstance(v, (str, int, float))},
                                   "centre_file": shlex.quote(centre_path(cfg)), "py": qt(PY), "sat": sat,
                                   "pattern": pattern, "case": case, "binnings": binnings, "gui": qt(STATE),
                                   "cache_dir": shlex.quote(C(cfg)), "runs": shlex.quote(runs),
                                   "processing": shlex.quote(cfg.get("processing") or "main"),
                                   "tree_aspect_cuts": shlex.quote(str(cfg.get("tree_aspect_cuts") or "auto")),
                                   "grouping_now": shlex.quote(os.path.basename(GD(cfg))),
                                   "labels": shlex.quote(recommend_labels(cfg) if step == "recommend" else labels_file(cfg)),
                                   "labels5": shlex.quote(step5_labels(cfg) if step == "s5_hits" else ""),
                                   "method5": qt(hit_method(cfg)),
                                   "run_labels5": shlex.quote(run_labels_file(cfg) if step == "s5_hits" and os.path.exists(run_labels_file(cfg)) else ""),
                                   "excess_sigma": qt(float(cfg.get("excess_sigma") or 0.0)),
                                   **{f"{n}_{x}": qt(v) for n, w in (("rec", cfg.get("recommend_pattern_weight")), ("tree", cfg.get("tree_pattern_weight")))
                                      for x, v in zip(("features" if n == "rec" else "feat", "w2"), W.pattern_features(w))}})  # fmt: skip
    if step in ("recommend", "delay_tree"):
        export_selection(p, step)
    os.makedirs(LOGS, exist_ok=True)
    _JOBN[0] += 1
    jid = f"{step}_{time.strftime('%Y%m%d_%H%M%S')}_{_JOBN[0]}"
    log = f"{LOGS}/{jid}.log"
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(gpus), HF_HUB_OFFLINE="1",
               OMP_NUM_THREADS="1" if step in CPU_STEPS else "8", **job_env(cfg))  # fmt: skip
    # the assistant was loaded again since start_job released it
    if extra.get("vlm") == "unload" and vlm_shared(step, cfg):
        raise StepBlocked(
            "the assistant was loaded again: Unload it (or run the step alongside it)", "conflict"
        )
    mode = extra.get("mode") or "full"
    if step in W.ADD_STEPS and mode == "add":
        cmd += " --add"
    key, sig, tg = (
        W.step_key(step, cfg, H),
        W.signature(step, cfg, H),
        W.tags(step, cfg, H),
    )  # the inputs at the start
    on_done = (
        {"grouping": G.grouping_name(w2, cfg["pattern_prep"])} if step == "s7a_group" else None
    )
    title = (STEP_NUMBERS.get(step, "") + " " + STEP_TITLES.get(step, step)).strip() + (
        " (new data only)" if mode == "add" and step in W.ADD_STEPS else ""
    )
    rec = {"id": jid, "step": step, "cmd": cmd, "log": log, "start": time.time(), "created": time.time(), "on_done": on_done,
           "key": key, "sig": sig, "tags": tg, "title": title, "mode": mode, "cfg": dict(cfg), "env": env,
           "record": step != "s3b_cache_runs"}  # fmt: skip
    if step in ONE_GPU:  # its own GPU, in the order started; none free: it waits (dispatch_waiting)
        waiting = any(
            isinstance(j["proc"], WaitingProc) and j["proc"].poll() is None
            for j in list(JOBS.values())
        )
        g = None if waiting else free_one_gpu(cfg)
        if g is None:
            with open(log, "w") as fh:
                fh.write(
                    "[gui] waiting for a free GPU (the long one-GPU steps run one per GPU, in the order started)\n"
                )
            with LOCK:
                JOBS[jid] = {**rec, "proc": WaitingProc()}
            return jid
        rec["gpu"] = g
        env["CUDA_VISIBLE_DEVICES"] = str(g)
    proc = subprocess.Popen(cmd, shell=True, cwd=REPO, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                            start_new_session=True)  # fmt: skip
    with LOCK:
        JOBS[jid] = {**rec, "proc": proc}
    return jid


def dispatch_waiting():
    """Start the waiting long one-GPU steps, in the order started, as GPUs become free (every 2 s)."""
    while True:
        time.sleep(2)
        try:
            with START_LOCK:
                for j in sorted(list(JOBS.values()), key=lambda x: x.get("created", 0)):
                    if not isinstance(j["proc"], WaitingProc) or j["proc"].poll() is not None:
                        continue
                    g = free_one_gpu(j["cfg"])
                    if g is None:
                        break  # the first waiting step first
                    env = {**j["env"], "CUDA_VISIBLE_DEVICES": str(g)}
                    waited = time.time() - j["created"]
                    with open(j["log"], "a") as fh:
                        fh.write(f"[gui] started on GPU {g} after waiting {waited:.0f} s\n")
                    proc = subprocess.Popen(j["cmd"], shell=True, cwd=REPO, env=env, stdout=open(j["log"], "a"),
                                            stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
                    with LOCK:
                        j.update(proc=proc, gpu=g, start=time.time(), waited=waited)
        except Exception:  # noqa: BLE001
            traceback.print_exc()


def stop_job(jid):
    """Stop a job started here: SIGTERM to its own process group (its PID is the group id: start_new_session)."""
    j = JOBS.get(jid)
    if j is None or j["proc"].poll() is not None:
        return False
    # a step waiting for a GPU is cancelled (not started by dispatch_waiting meanwhile)
    with START_LOCK:
        if isinstance(j["proc"], WaitingProc):
            j["proc"].returncode = -signal.SIGTERM
            j["stopped"] = True
            return True
    os.killpg(j["proc"].pid, signal.SIGTERM)
    j["stopped"] = True
    return True


def progress_of(log):
    """Progress 0..1 from a log: '[progress] i/n' lines (summed over their prefixes, e.g. one per GPU), else the
    last 'i/n' of the log."""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 20000))
            txt = f.read().decode("utf-8", "replace")
    except OSError:
        return None, ""
    lines = [x for x in re.split(r"[\r\n]", txt) if x.strip()]
    last = lines[-1][-160:] if lines else ""
    tagged = {}
    for x in lines:
        m = PROGRESS.search(x)
        if m:
            tagged[x[: m.start()].strip() or "all"] = (int(m.group(1)), int(m.group(2)))
    if tagged:
        i, n = sum(v[0] for v in tagged.values()), sum(v[1] for v in tagged.values())
        return (i / n if n else None), last
    for x in reversed(lines):
        if "Loading weights" in x or "it/s" in x:
            continue
        m = list(GENERIC.finditer(x))
        if m:
            i, n = int(m[-1].group(1)), int(m[-1].group(2))
            if 0 < n and i <= n:
                return i / n, last
    return None, last


def finalize(j):
    """Once per finished job (under LOCK): the inputs it ran with recorded (the steps' state) and, for step 7a, the
    grouping it made set in the configuration. Called by the job list, the chain and before clearing."""
    if j["proc"].poll() != 0 or j.get("final"):
        return
    j["final"] = True
    if j.get("record"):
        try:
            W.record(j["cfg"], H, j["key"], j["sig"], j.get("mode"))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    if j.get("on_done"):  # step 7a done: the later steps and the tabs use its grouping
        od = j.pop("on_done")
        update_project(lambda q: q["config"].update(od))


def job_list():
    out = []
    with LOCK:
        for j in JOBS.values():
            rc = j["proc"].poll()
            finalize(j)
            if rc is not None and "final_progress" in j:  # ended: its log no longer changes
                prog, last = j["final_progress"]
            else:
                prog, last = progress_of(j["log"])
                if rc is not None:
                    j["final_progress"] = (prog, last)
            el = time.time() - j["start"]
            # ETA from the progress so far (the rate since the first report)
            if prog and rc is None and prog > 0.01:
                t0, p0 = j.setdefault("p0", (time.time(), prog))
                rate = (
                    (prog - p0) / max(time.time() - t0, 1e-9) if prog > p0 else prog / max(el, 1e-9)
                )
                j["eta"] = (1 - prog) / rate if rate > 0 else None
            out.append({"id": j["id"], "step": j["step"], "cmd": j["cmd"], "start": j["start"],
                        "title": j["title"], "chain": j.get("chain", False),
                        "running": rc is None, "returncode": rc,
                        "eta": j.get("eta") if rc is None else None,
                        "stopped": j.get("stopped", False), "progress": 1.0 if rc == 0 else prog, "last": last,
                        "waiting": isinstance(j["proc"], WaitingProc) and rc is None, "gpu": j.get("gpu"),
                        "seconds": round(time.time() - j["start"]) if rc is None else j.setdefault("dur", round(time.time() - j["start"]))})  # fmt: skip
    return sorted(out, key=lambda x: x["start"], reverse=True)  # newest first


# ---------- in-process tasks (refinement, run viewer reconstructions) ----------------------------------------------
TASKS: dict = {}


def start_task(kind, fn, *args, progress=False, vlm=False):
    """``fn(*args)`` in a thread; ``progress``: it gets ``progress=callback(message)`` (shown while it runs); ``vlm``: a
    user of the VLM (counted: Unload frees the GPU memory once the last one has ended)."""
    tid = f"{kind}_{time.time():.3f}"
    for k_ in [
        k
        for k, t_ in list(TASKS.items())
        if t_["status"] != "running" and time.time() - t_["start"] - t_.get("seconds", 0) > 900
    ]:
        TASKS.pop(
            k_, None
        )  # a finished task's result (e.g. images) is not kept for the server's lifetime
    TASKS[tid] = {"id": tid, "kind": kind, "status": "running", "start": time.time(), "msg": ""}
    if vlm:
        with VLM_COND:
            VLM_USERS["n"] += 1

    def run():
        t = TASKS[tid]  # this task's record
        try:
            kw = {"progress": lambda m: t.update(msg=str(m))} if progress else {}
            res = fn(*args, **kw)
            t.update(result=res, seconds=time.time() - t["start"], status="done")
        except Exception as e:  # noqa: BLE001
            t.update(
                status="error",
                error=f"{type(e).__name__}: {e}",
                trace=traceback.format_exc()[-1500:],
                seconds=time.time() - t["start"],
            )
        if vlm:  # here the task's frames (and its references to the model) are gone
            with VLM_COND:
                VLM_USERS["n"] -= 1
                VLM_COND.notify_all()

    threading.Thread(target=run, daemon=True).start()
    return tid


# ---------- resources and options ----------------------------------------------------------------------------------
_GPU_SEEN = {"t": 0.0, "rows": []}  # the last nvidia-smi reading (`gpu_status` with max_age)


def gpu_status(max_age: float = 0.0):
    """Every GPU of the host from nvidia-smi; ``max_age`` > 0: a reading at most that many seconds old may be
    reused (the polled displays; the GPU placements always read afresh)."""
    if max_age > 0 and time.time() - _GPU_SEEN["t"] <= max_age:
        return [dict(g) for g in _GPU_SEEN["rows"]]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout  # fmt: skip
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for line in out.strip().splitlines():
        i, name, u, mu, mt, t, cc = [x.strip() for x in line.split(",")]
        bf = float(cc) >= 8.0
        rows.append({"index": int(i), "name": name, "util": float(u), "mem_used": float(mu), "mem_total": float(mt),
                     "temp": float(t), "compute_cap": cc, "bf16": bf,
                     "precision": "native BF16: the models' BF16 parts in BF16" if bf
                     else "no native BF16: the models' BF16 parts cast up to FP32"})  # fmt: skip
    _GPU_SEEN.update(t=time.time(), rows=rows)
    return rows


def resources(cfg):
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        mem[k] = float(v.split()[0]) / 1024**2  # GiB
    du = shutil.disk_usage(D(cfg)) if os.path.isdir(D(cfg)) else None
    return {"gpus": gpu_status(max_age=3.0), "load": os.getloadavg(), "cpus": os.cpu_count(),
            "ram_used": mem["MemTotal"] - mem["MemAvailable"], "ram_total": mem["MemTotal"],
            "disk_free": du.free / 1024**4 if du else None, "disk_total": du.total / 1024**4 if du else None}  # fmt: skip


def log_columns(cfg):
    cols = []
    for p in as_list(cfg["run_log"]):
        try:
            with open(p, encoding="utf-8-sig", newline="") as f:
                cols += [c for c in next(csv.reader(f)) if c not in cols]
        except Exception:  # noqa: BLE001
            pass
    return cols


# fmt: off
HIT_METHODS = [  # step 5 --method: (value, drop-down text, tooltip)
    ("dq_structure", "⟨D⟩q + structure tests",
     "Keeps the background template strictly clean at any hit rate: a shot joins the background pool only if it "
     "passes four tests against the template: ⟨D⟩q (shell-averaged Poisson deviance), the speckle correlation (fine "
     "fringes and speckles), the radial-profile bump (rings and fringes, also of the first or higher order when the "
     "zeroth is behind the beamstop) and the angular streak (streaks, narrow lobes). Every other shot is a hit. "
     "The slowest; more shots are called hits than with ⟨D⟩q alone (later steps sort them)."),
    ("dq_pool", "⟨D⟩q — pool threshold",
     "⟨D⟩q alone, with a threshold estimated from the cleanest shots of every window (never looser than the "
     "all-shot threshold). About as fast as CDI Workbench 1.0. Suited to data where most shots are backgrounds; "
     "where most shots are weak hits, some can enter the background template and be subtracted from every shot "
     "of their run."),
    ("dq_all", "⟨D⟩q — all-shot threshold",
     "⟨D⟩q alone, with one threshold from all shots: the method of CDI Workbench 1.0 (use it to reproduce earlier "
     "results; without labels the same result as version 1.0). Where most shots are hits, the threshold fails and weak hits are taken for backgrounds."),
]
# fmt: on


def options(cfg):
    """Choices of the configuration; the results with a short description ({value, text})."""
    pr = []
    base = os.path.join(D(cfg), "processing")
    for x in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        f = os.path.join(base, x, "hits_summary.json")
        if os.path.isfile(f):
            try:
                sm = json.load(open(f))["summary"]
                done = [
                    n
                    for n, ff in (("6", "recon_summary.json"), ("7", "grouping"))
                    if os.path.exists(os.path.join(base, x, ff))
                ]
                pr.append(
                    {
                        "value": x,
                        "text": f"{x}  ({sm['shots']} shots, {round(sm['hit_share'] * sm['shots'])} hits, "
                        f"binning {sm.get('binning', 2)} × {sm.get('binning', 2)}; steps 5{', ' + ', '.join(done) if done else ''})",
                    }
                )
            except Exception:  # noqa: BLE001
                pr.append({"value": x, "text": x})
    grp = []
    for g in groupings(cfg):
        try:
            sm = json.load(open(os.path.join(PD(cfg), "grouping", g, "summary.json")))
            nm = (
                ", named"
                if os.path.exists(os.path.join(PD(cfg), "grouping", g, "names.json"))
                else ""
            )
            grp.append({"value": g, "text": f"{g}  (k = {sm.get('k')}, {sm.get('hits')} hits{nm})"})
        except Exception:  # noqa: BLE001
            grp.append({"value": g, "text": g})
    pd = DETECTORS  # the bundled detector codes (any other file can be chosen with the browser)
    det = sorted(os.path.join(pd, f) for f in (os.listdir(pd) if os.path.isdir(pd) else [])
                 if f.endswith(".py") and f not in NOT_DETECTOR_CODES
                 and "def assemble" in open(os.path.join(pd, f)).read())  # fmt: skip
    cen = [f for f in (os.path.join(D(cfg), "beam_centre.json"),) if os.path.exists(f)]
    gl = gpu_status(max_age=3.0)  # every GPU of the host

    return {"processings": pr, "groupings": grp, "detectors": det, "centre_files": cen, "log_columns": log_columns(cfg),
            "gpus": gl, "hit_methods": [{"value": v, "text": t, "title": h} for v, t, h in HIT_METHODS]}  # fmt: skip


NAME_RE = re.compile(
    r"^[A-Za-z0-9_+-][A-Za-z0-9_.+-]*$"
)  # a processing / grouping name (a folder name)
WRITE_DIRS = (
    "data_dir",
    "cache_dir",
    "viewer_cache_dir",
    "gs_csv_dir",
)  # folders the GUI and the steps write into
WEIGHTS = ("pattern_weight", "recommend_pattern_weight", "tree_pattern_weight", "kmin_share")


def check_config(upd: dict) -> dict:
    """The configuration values sent (the page, the assistant's set_config) checked and coerced by their SCHEMA kind:
    numbers as numbers (empty: the default or none), a select's value one of its options, the processing and grouping
    names folder names, the folders written into outside the raw data directories, the weights within 0-1."""
    sch = {k: (d, kd, opts) for k, _, d, kd, opts, *_ in SCHEMA}
    lab = {k: lb for k, lb, *_ in SCHEMA}  # the messages name a setting as the page does
    out = {}
    for k, v in upd.items():
        if k not in sch:
            continue
        d, kd, opts = sch[k]
        if kd in ("float", "int"):
            if v in (None, ""):
                v = d
            else:
                try:
                    v = float(v) if kd == "float" else int(float(v))
                except (TypeError, ValueError):
                    raise ValueError(f"{lab[k]}: a number, not {v!r}") from None
                if k in WEIGHTS and not 0 <= v <= 1:
                    raise ValueError(f"{lab[k]}: between 0 and 1")
                if kd == "int" and v < 1:
                    raise ValueError(f"{lab[k]}: at least 1")
        elif kd == "select" and isinstance(opts, list):
            vals = [str(o["value"] if isinstance(o, dict) else o) for o in opts]
            if str(v) not in vals:
                raise ValueError(f"{lab[k]}: one of {', '.join(vals)}")
            v = type(d)(v) if isinstance(d, int) and not isinstance(d, bool) else v
        elif kd == "combo" and v not in (None, ""):
            if not NAME_RE.match(str(v)):
                raise ValueError(f"{lab[k]}: letters, digits and _ . + - only (a folder name)")
        elif kd == "dir" and k in WRITE_DIRS and v not in (None, ""):
            raw = (
                as_list(upd.get("raw_dir"))
                if "raw_dir" in upd
                else as_list(load_project()["config"].get("raw_dir"))
            )
            if any(_within(v, r) for r in raw):
                raise ValueError(
                    f"{lab[k]}: not inside a raw data directory (they are read only): {v}"
                )
        out[k] = v
    return out


def _within(path, root) -> bool:
    real, r = (
        os.path.realpath(os.path.expanduser(str(path))),
        os.path.realpath(os.path.expanduser(str(root))),
    )
    return real == r or real.startswith(r.rstrip(os.sep) + os.sep)


def write_roots(cfg) -> list[str]:
    """The directories the GUI may write into: the data, cache, run viewer cache and CSV directories of the
    configuration, the state and the log directory."""
    out = [STATE, LOGS] + ([D(cfg), C(cfg), V(cfg)] if cfg.get("data_dir") else [])
    out += [C(cfg)] if cfg.get("cache_dir") else []
    out += [V(cfg)] if cfg.get("viewer_cache_dir") else []
    out += [cfg["gs_csv_dir"]] if cfg.get("gs_csv_dir") else []
    return list(dict.fromkeys(os.path.realpath(os.path.expanduser(x)) for x in out))


def inside_root(path, cfg=None) -> str:
    """The real path of ``path`` if it lies inside one of ``write_roots``, else ValueError (every folder or file the GUI
    writes: labels, new folders, exports, run-log CSVs, names; the raw data stay read only)."""
    cfg = cfg if cfg is not None else load_project()["config"]
    real = os.path.realpath(os.path.expanduser(str(path)))
    roots = write_roots(cfg)
    if not any(_within(real, r) for r in roots):
        raise ValueError(
            f"the GUI writes only inside its configured directories ({', '.join(roots)}): {path}"
        )
    return real


def make_dir(parent, name, cfg=None) -> dict:
    """A new folder from the browser dialog: inside the configured directories (``write_roots``) or, to make the
    data directory itself, inside the home directory or the directory the server was started from."""
    cfg = cfg if cfg is not None else load_project()["config"]
    name = str(name or "").strip()
    if not name or "/" in name or name.startswith(".") or name in (".", ".."):
        raise ValueError("a folder name without '/' that does not start with '.'")
    home = os.path.expanduser("~")
    p = os.path.join(os.path.abspath(os.path.expanduser(parent or home)), name)
    if not any(_within(p, r) for r in [*write_roots(cfg), os.getcwd(), home]):
        raise ValueError(
            f"new folders only inside the configured directories, {home} or {os.getcwd()}: {p}"
        )
    if os.path.exists(p):
        raise ValueError(f"{p} exists already")
    os.makedirs(p)
    return {"path": p}


def browse(path, want_files=False, ext=""):
    """A directory listing for the browser dialog (server side: the GUI runs on the server; it can list every
    directory the server's account can read)."""
    path = os.path.abspath(os.path.expanduser(path or "~"))  # empty: the home directory
    while not os.path.isdir(path):
        path = os.path.dirname(path)
    dirs, fl = [], []
    try:
        for e in sorted(os.scandir(path), key=lambda e: e.name.lower()):
            if e.name.startswith("."):
                continue
            try:
                if e.is_dir():
                    dirs.append(e.name)
                elif want_files and (not ext or e.name.lower().endswith(tuple(ext.split(",")))):
                    fl.append(e.name)
            except OSError:
                pass
    except PermissionError:
        pass
    return {
        "path": path,
        "parent": os.path.dirname(path) if path != "/" else None,
        "dirs": dirs[:2000],
        "files": fl[:2000],
    }


# ---------- the data of a processing (steps 5-7, +) ------------------------------------------------------------------
_CACHE: dict = {}


def run_data(cfg):
    """Quality table, groups, summary, names, views, recommendation scores and per-case groups of the configured
    processing and grouping (kept until a file changes); None before steps 6 and 7."""
    out, gd = PD(cfg), GD(cfg)
    sc = os.path.join(out, "recommend", "scores.csv")
    files = [f"{out}/quality.csv", f"{gd}/groups.csv", f"{gd}/summary.json"]
    nf, cf = f"{gd}/names.json", f"{gd}/cases_groups.csv"
    ix = f"{D(cfg)}/index.csv"  # its conditions (fluence, delay) are read below: a corrected run log updates them
    mt = tuple(os.path.getmtime(f) if os.path.exists(f) else 0 for f in [*files, nf, sc, cf, ix])
    key = (out, gd)
    if key in _CACHE and _CACHE[key]["mt"] == mt:
        return _CACHE[key]
    if not all(mt[:3]) or not os.path.exists(ix):
        return None
    q = list(csv.DictReader(open(files[0])))
    keys = [(r["series"], r["run"], r["shot"]) for r in q]
    grp = {
        (r["series"], r["run"], r["shot"]): int(r["group"]) for r in csv.DictReader(open(files[1]))
    }
    names = {x["group"]: x for x in json.load(open(nf))["answers"]} if os.path.exists(nf) else {}
    cond = {(r["series"], r["run"], r["shot"]): (float(r["fluence"]), float(r["delay"]))
            for r in csv.DictReader(open(f"{D(cfg)}/index.csv"))}  # fmt: skip
    ps = {}
    if os.path.exists(sc):
        ps = {
            (r["series"], r["run"], r["shot"]): float(r["p_single"])
            for r in csv.DictReader(open(sc))
        }
    cg, cs = {}, []
    if os.path.exists(cf):
        cg = {(r["series"], r["run"], r["shot"]): int(r["group"]) for r in csv.DictReader(open(cf))}
        cs = json.load(open(f"{gd}/cases_summary.json"))
    hs = json.load(open(f"{out}/hits_summary.json"))["summary"]
    d = {"mt": mt, "q": q, "keys": keys, "pos": {k: i for i, k in enumerate(keys)}, "grouping": os.path.basename(gd),
         "group": np.array([grp.get(k, -1) for k in keys]), "summary": json.load(open(files[2])), "names": names,
         "cond": cond, "case": np.array([cond.get(k, (np.nan, np.nan)) for k in keys]), "p": np.array([ps.get(k, np.nan) for k in keys]),
         "cgroup": np.array([cg.get(k, -9) for k in keys]), "csummary": cs, "binning": int(hs.get("binning", 2)),
         "view": np.load(f"{out}/view.npy", mmap_mode="r"), "recon": np.load(f"{out}/recon.npy", mmap_mode="r")}  # fmt: skip
    _CACHE.clear()
    _CACHE[key] = d
    return d


def need_data(cfg):
    d = run_data(cfg)
    if d is None:
        raise ValueError(
            f"no reconstructions and grouping yet in processing '{cfg.get('processing')}' (steps 5–7)"
        )
    return d


def grouping_id(cfg):
    """The grouping a keep / exclude selection belongs to (a new grouping invalidates the selection)."""
    f = os.path.join(GD(cfg), "groups.csv")
    return f"{cfg.get('processing')}/{os.path.basename(GD(cfg))}@{os.path.getmtime(f) if os.path.exists(f) else 0:.0f}"


def selection_sets(p, d):
    """Kept / excluded groups: your selection (if made for this grouping), else the default exclusion."""
    allg = [g["group"] for g in d["summary"]["groups"]]
    if p["selection"].get("for") != grouping_id(p["config"]):
        p["selection"]["keep"] = p["selection"]["exclude"] = None
    excl = p["selection"].get("exclude")
    if excl is None:
        excl = [g["group"] for g in d["summary"]["groups"] if g.get("default_exclude")]
    keep = p["selection"].get("keep")
    if keep is None:
        keep = [g for g in allg if g not in excl]
    return keep, excl


def export_selection(p, step="recommend"):
    """For the + steps: keep.json (the kept groups; the recommendations only: it needs step 7's grouping), the labelled
    singles (singles.csv) and the chosen final images (finals.npz) at the processing's binning."""
    os.makedirs(STATE, exist_ok=True)
    if step == "recommend":
        keep, _ = selection_sets(p, need_data(p["config"]))
        with open(f"{STATE}/keep.json", "w") as fh:
            json.dump({"keep": keep}, fh)
    with open(f"{STATE}/singles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "run", "shot", "label"])
        w.writerows([*k.split("|"), "Single"] for k in singles(p["config"]))
    st = refine_store(p["config"])
    fin = st.finals()
    b0 = int(json.load(open(f"{PD(p['config'])}/hits_summary.json"))["summary"].get("binning", 2))
    bins = [trial_binning(p["config"], k, n) for k, n in fin.items()]
    imgs = [to_binning(st.object(k, n), bb, b0) for (k, n), bb in zip(fin.items(), bins)]
    np.savez(
        f"{STATE}/finals.npz",
        keys=np.array(list(fin), dtype=str),
        images=np.stack(imgs).astype(np.float32) if imgs else np.zeros((0, 64, 64), np.float32),
        binning=np.array(bins, int),
        b0=np.array(b0),
    )  # each final's own binning, the processing's


def to_binning(img, b, b0):
    """A 64 x 64 image at binning b on the pixel grid of binning b0, the processing's: the
    real-space pixel shrinks as the binning grows (pixel ~ 1 / b). Band-limited Fourier resampling: exact for the frequencies both binnings hold (a smaller binning, a smaller q range, keeps its lower
    real-space resolution), the 64 x
    64 window around the centre of mass (workbench.lib.realspace.resample_binning); then the min-cut placement
    of k2rNN's outputs (realspace.mincut_roll), also at b0."""
    from workbench.lib.realspace import mincut_roll, resample_binning

    return mincut_roll(
        np.asarray(resample_binning(img, int(b), int(b0)), np.float32)[None], clamp=True
    )[0][0]


def tree_shown_image(cfg, d, key):
    """A hit's real-space image as the delay tree uses it: its chosen final at the processing's binning
    (``to_binning``: Fourier-resampled, min-cut placed), else the min-cut k2rNN output."""
    k = "|".join(key) if isinstance(key, tuple) else key
    st = refine_store(cfg)
    n = st.finals().get(k)
    if n is None:
        return shown_image(cfg, d, k)
    return np.asarray(
        to_binning(st.object(k, n), trial_binning(cfg, k, n), int(d["binning"])), np.float32
    )


def recommend_rows(cfg) -> dict:
    """{key: (Single / Multiple, source)}: the reference labels and yours merged (yours take precedence on the same
    hit; between reference files the first listed wins)."""
    rows = {k: (v.split(": ")[-1], v.split(": ")[0]) for k, v in reference_labels(cfg).items()}
    rows.update({k: (LABEL_TEXT[v], "user") for k, v in read_labels(cfg).items()})
    return {k: v for k, v in rows.items() if label_text(v[0]) != "Non-hit"}  # non-hits are not hits


_LH: dict = {}


def label_state(cfg) -> dict:
    """The labels for the steps' state: their hash, whether both kinds exist, the singles' hash ("" if none); kept
    until a label file changes."""
    files = [labels_file(cfg)] + as_list(cfg.get("reference_labels"))
    k = tuple((f, W.stamp(f)) for f in files)
    if _LH.get("k") != k:
        rows = recommend_rows(cfg)
        sg = singles(cfg)
        _LH.update(k=k, h=W.jhash(sorted(rows.items())), both={"Single", "Multiple"} <= {label_text(v[0]) for v in rows.values()},
                   s=W.jhash(sg) if sg else "")  # fmt: skip
    return _LH


def step5_rows(cfg) -> dict:
    """{key: 1 hit (Single / Multiple) or -1 non-hit} for step 5: the reference labels (the first file wins), the run
    viewer's (labels_viewer.csv, also when it is not a reference file: labels made on site count at once) and yours,
    each later one taking precedence."""
    out = {}
    for k, v in reversed(list(reference_labels(cfg).items())):
        out[k] = -1 if label_text(v.split(": ")[-1]) == "Non-hit" else 1
    for f in (vlabels_file(cfg), None):
        if f is None or os.path.exists(f):
            out.update({k: (-1 if v == -1 else 1) for k, v in read_labels(cfg, f).items()})
    return out


def step5_labels(cfg) -> str:
    """The labels of step 5 (`step5_rows`) as a CSV in the state directory: Single / Multiple shots are always hits,
    Non-hit shots always background."""
    os.makedirs(STATE, exist_ok=True)
    f = f"{STATE}/labels_step5.csv"
    with open(f, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "run", "shot", "label"])
        for k, v in sorted(step5_rows(cfg).items()):
            w.writerow([*k.split("|"), "Non-hit" if v == -1 else "Single"])
    return f


_L5: dict = {}


def hit_method(cfg) -> str:
    """Step 5's --method from the configuration (an unknown value: the default)."""
    m = cfg.get("hit_method") or "dq_structure"
    return m if m in {v for v, *_ in HIT_METHODS} else "dq_structure"


def step5_label_sig(cfg):
    """The labels that change step 5's result, for its state: the Non-hit labels and the hit labels on its current
    non-hits (the background pool and the other non-hits; a hit label on a shot that is already a hit changes
    nothing); None if there are none (as before labels counted)."""
    files = [labels_file(cfg), vlabels_file(cfg), run_labels_file(cfg)] + as_list(
        cfg.get("reference_labels")
    )
    sh = os.path.join(PD(cfg), "shots.csv")
    k = tuple((f, W.stamp(f)) for f in [*files, sh])
    if _L5.get("k") != k:
        rows = step5_rows(cfg)
        nonhit = set()
        if os.path.exists(sh):
            nonhit = {
                "|".join((r["series"], r["run"], r["shot"]))
                for r in csv.DictReader(open(sh))
                # a label applied in the last run counts too (a labelled hit is a hit then, so it would drop out)
                if r.get("dark") == "0"
                and (r.get("pool") == "1" or r.get("hit") == "0" or r.get("label") in ("1", "-1"))
            }
        rel = sorted((kk, v) for kk, v in rows.items() if v == -1 or kk in nonhit)
        rel += [
            (f"{rk[0]}|{rk[1]}", v) for rk, v in sorted(read_run_labels(cfg).items())
        ]  # White / Dark runs
        _L5.update(k=k, sig=W.jhash(rel) if rel else None)
    return _L5["sig"]


def recommend_labels(cfg) -> str:
    """The training labels of step +: ``recommend_rows`` with a source column."""
    rows = recommend_rows(cfg)
    os.makedirs(STATE, exist_ok=True)
    f = f"{STATE}/labels_recommend.csv"
    with open(f, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "run", "shot", "label", "source"])
        for k, (lab, src) in rows.items():
            w.writerow([*k.split("|"), lab, src])
    return f


def case_mask(d, case):
    if not case:
        return np.ones(len(d["keys"]), bool)
    fl, dl = (float(x) for x in case.split(","))
    return np.isclose(d["case"][:, 0], fl, rtol=1e-5) & np.isclose(
        d["case"][:, 1], dl, rtol=1e-5
    )  # "%g" texts


def gain_of(cfg) -> float:
    return float(json.load(open(f"{D(cfg)}/photon_stats/photon.json"))["gain_raw_per_ph"])


def hit_arrays(cfg, key):
    """Raw counts (photons per bin, the processing's binning), the run's template, the valid bins and the
    background-subtracted pattern."""
    import h5py

    from workbench.steps.cache_io import read_shots

    s, r, shot = key
    img, mask, _ = read_shots(
        os.path.join(C(cfg), f"{s}_{int(r):05d}.h5"),
        gain_of(cfg),
        need_data(cfg)["binning"],
        {shot},
    )
    if not len(img):
        raise ValueError(f"shot {key} is not in the cache")
    with h5py.File(f"{PD(cfg)}/templates.h5", "r") as tf:
        t = tf[f"{s}_{int(r):05d}"][()]
    ok = mask[0] & np.isfinite(t)
    return img[0], t, ok, np.where(ok, img[0] - np.nan_to_num(t), 0.0).astype(np.float32)


# ---------- encoding -------------------------------------------------------------------------------------------------
def downsample(a, ds):
    """Block mean (NaN-aware) by ``ds`` for the quick previews of the viewers (display only)."""
    a = np.asarray(a, np.float32)
    if ds <= 1:
        return a
    h, w = a.shape[0] // ds * ds, a.shape[1] // ds * ds
    x = a[:h, :w].reshape(h // ds, ds, w // ds, ds)
    n = np.isfinite(x).sum((1, 3))  # no nanmean (its warning filter is not thread-safe)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.nansum(x, (1, 3)) / n, np.nan).astype(np.float32)


_HITCACHE: dict = {}


def hit_arrays_cached(cfg, key):
    s_, r_, _ = key  # kept until step 5's templates or the run's cache file change
    k = (
        PD(cfg),
        C(cfg),
        key,
        tuple(W.stamp(f"{PD(cfg)}/templates.h5") or ()),
        tuple(W.stamp(os.path.join(C(cfg), f"{s_}_{int(r_):05d}.h5")) or ()),
    )
    arrs = _HITCACHE.get(k)
    if arrs is None:
        arrs = hit_arrays(cfg, key)
        with _HITLOCK:  # Refine reads ahead in a thread (warm_hits)
            while len(_HITCACHE) > 48:
                _HITCACHE.pop(next(iter(_HITCACHE)))
            _HITCACHE[k] = arrs
    return arrs  # the value itself (a read-ahead may evict the entry meanwhile)


_HITLOCK, _WARMLOCK = threading.Lock(), threading.Lock()


def warm_hits(cfg, keys):
    """Refine: the next hits of the queue read ahead in a thread, so that a
    switch finds their arrays in memory (one read-ahead at a time; a failure is left to the switch itself)."""

    def run():
        if not _WARMLOCK.acquire(blocking=False):
            return
        try:
            for k in keys:
                try:
                    hit_at(cfg, k, b0_of(cfg))
                except Exception:  # noqa: BLE001
                    pass
        finally:
            _WARMLOCK.release()

    threading.Thread(target=run, daemon=True).start()


def clean(o):
    """JSON-safe: NaN / inf -> None, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def encode16(a) -> tuple[np.ndarray, dict]:
    """Display arrays as int16 fixed point on an asinh scale: y = asinh(x / s), s = 1e-5 x the
    largest |x|, q = round(32766 y / y_max); -32768 = NaN (masked). Any sign and dynamic range; relative precision ~4e-4
    (FP16: 1e-3 and an overflow above 65504). Decoded by the page: x = s sinh(q y_max / 32766)."""
    x = np.asarray(a, np.float32)
    fin = np.isfinite(x)
    m = float(np.abs(x[fin]).max()) if fin.any() else 0.0
    sc = m * 1e-5 if m > 0 else 1.0
    ymax = float(np.arcsinh(m / sc)) if m > 0 else 1.0
    q = np.full(x.shape, -32768, np.int16)
    q[fin] = np.round(np.arcsinh(x[fin].astype(np.float64) / sc) / ymax * 32766).astype(np.int16)
    return np.ascontiguousarray(q), {"enc": "asinh16", "s": sc, "ymax": ymax}


def b64f(a) -> dict:
    a = np.ascontiguousarray(np.asarray(a, np.float32))
    return {"shape": list(a.shape), "f32": base64.b64encode(a.tobytes()).decode()}


def b64q(a) -> dict:
    """A display array as ``encode16`` (int16 asinh fixed point, half of FP32), base64 in JSON (b64ToF32 decodes it)."""
    q, enc = encode16(a)
    return {"shape": list(q.shape), "q16": base64.b64encode(q.tobytes()).decode(), **enc}


def b64u(m) -> dict:
    m = np.ascontiguousarray(np.asarray(m, np.uint8))
    return {"shape": list(m.shape), "u8": base64.b64encode(m.tobytes()).decode()}


def unb64u(x) -> np.ndarray:
    return np.frombuffer(base64.b64decode(x["u8"]), np.uint8).reshape(x["shape"]).astype(bool)


def png(arrs, ncol=8, size=96, log=False, gap=4, marks=None):
    """A grid of grey images (nearest-neighbour scaling) -> PNG bytes (``gap`` 0, ``ncol`` 1: a sprite of tiles);
    ``marks``: tiles with a red triangle in the top-right corner."""
    from PIL import Image, ImageDraw

    mode = "RGB" if marks and any(marks) else "L"
    tiles = []
    for j, a in enumerate(arrs):
        a = np.nan_to_num(np.asarray(a, np.float32))
        a = np.log1p(np.clip(a, 0, None)) if log else np.clip(a, 0, None)
        a = a / max(float(a.max()), 1e-12)
        t = (
            Image.fromarray((a * 255).astype(np.uint8))
            .resize((size, size), Image.NEAREST)
            .convert(mode)
        )
        if marks and marks[j]:
            c = max(6, size // 4)
            ImageDraw.Draw(t).polygon(
                [(size - c, 0), (size - 1, 0), (size - 1, c - 1)], fill=(220, 38, 38)
            )
        tiles.append(t)
    n = max(len(tiles), 1)
    ncol = min(ncol, n)
    nrow = (n + ncol - 1) // ncol
    img = Image.new(
        mode,
        (ncol * (size + gap) + gap, nrow * (size + gap) + gap),
        40 if mode == "L" else (40, 40, 40),
    )
    for i, t in enumerate(tiles):
        img.paste(t, (gap + (i % ncol) * (size + gap), gap + (i // ncol) * (size + gap)))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def colormaps():
    import matplotlib

    names = [
        "gray",
        "bone",
        "pink",
        "hot",
        "viridis",
        "plasma",
        "inferno",
        "magma",
        "cividis",
        "jet",
        "turbo",
        "nipy_spectral",
        "RdBu_r",
        "bwr",
        "seismic",
        "twilight_shifted",
    ]  # patterns / objects first, then residuals
    return {n: (np.array([matplotlib.colormaps[n](i / 255)[:3] for i in range(256)]) * 255).round().astype(int).ravel().tolist()
            for n in names}  # fmt: skip


# ---------- refinement -----------------------------------------------------------------------------------------------
def refine_store(cfg):
    return CM.RefineStore(f"{STATE}/refine/{cfg.get('processing') or 'main'}")


def shown_image(cfg, d, key):
    """The hit's real-space image as shown: the refinement trial chosen as final, else the min-cut output."""
    k = "|".join(key) if isinstance(key, tuple) else key
    img = refine_store(cfg).final_image(k)
    return np.asarray(
        img if img is not None else d["view"][d["pos"][tuple(k.split("|"))]], np.float32
    )


# ---- other binnings of a hit: the pattern, template and k2rNN output at binning b (rebin.py), cached in the
# hit's refine directory; the processing's binning b0 uses the processing's own arrays
_ROWCACHE: dict = {}


def _cached_rows(tag, f, fn):
    s_ = W.stamp(f)
    if _ROWCACHE.get(tag, (None,))[0] != s_:
        _ROWCACHE[tag] = (s_, fn(f))
    return _ROWCACHE[tag][1]


def rebin_ctx(cfg) -> dict:
    """What rebin.py needs from the configuration and the processing."""
    import h5py

    pd = PD(cfg)
    hs = json.load(open(f"{pd}/hits_summary.json"))
    with h5py.File(f"{pd}/templates.h5", "r") as tf:
        c0 = tf.attrs["c0"]
    ph = lambda: _cached_rows(
        "ph",
        f"{D(cfg)}/photon_stats/shots.csv",
        lambda f: {  # noqa: E731
            (r["series"], r["run"], r["shot"]): float(r["total_intensity_ph_thr0p5"])
            for r in csv.DictReader(open(f))
        },
    )

    def tfirst():
        def rd(f):
            out = {}
            for r in csv.DictReader(open(f)):
                k, v = (r["series"], r["run"]), float(r["key"].split("_")[0])
                out[k] = min(out.get(k, np.inf), v)
            return out

        return _cached_rows("tf", f"{D(cfg)}/index.csv", rd)

    return {"cache_file": lambda s_, r_: os.path.join(C(cfg), f"{s_}_{int(r_):05d}.h5"), "gain": gain_of(cfg),
            "detector": detector_file(cfg), "raw": os.pathsep.join(as_list(cfg["raw_dir"])), "pd": pd,
            "refine_dir": f"{STATE}/refine/{cfg.get('processing') or 'main'}", "workers": int(cfg.get("cache_workers") or 8),  # raw reads as step 3a
            "photon_shots": ph, "t_first": tfirst, "run_stamp": lambda s_, r_: run_stamp(cfg, s_, r_, hs),
            "c0mode": "data" if str(c0) == "data" else float(c0)}  # fmt: skip


def b0_of(cfg) -> int:
    return int(need_data(cfg)["binning"])


def arr_name(name, b):
    """The working arrays per binning: <name>_b<b>."""
    return f"{name}_b{int(b)}"


def refine_array(st, key, name, b, b0, default=None):
    a = st.array(key, arr_name(name, b))
    if a is None and int(b) == int(b0):
        a = st.array(key, name)  # an array stored without the binning suffix
    return default if a is None else a


def bin_file(cfg, key, b):
    return os.path.join(refine_store(cfg).dir(key), f"bin{int(b)}.npz")


def hit_at(cfg, key, b) -> dict:
    """{raw, t, ok, sub, view, q} of a hit at binning b (raw counts, template, valid bins, subtracted pattern, the model's
    output in its frame, its fitted quality); b0: the processing's; another b: made by derive_binning."""
    b, kt = int(b), tuple(key.split("|"))
    d = need_data(cfg)
    if b == int(d["binning"]):
        raw, t, ok, sub = hit_arrays_cached(cfg, kt)
        i = d["pos"][kt]
        return {"raw": raw, "t": t, "ok": ok, "sub": sub, "view": np.asarray(d["view"][i], np.float32),
                "q": {"dq": float(d["q"][i]["dq_fit"]), "rq": float(d["q"][i]["rq_fit"]), "placement": d["q"][i].get("placement")}}  # fmt: skip
    f = bin_file(cfg, key, b)
    if not bin_current(cfg, key, b):
        raise ValueError(f"binning {b} of this hit is not made yet, or was made from an earlier step 5 or photon cache: "
                         f"choose binning {b} in Refine to make it (again)")  # fmt: skip
    z = np.load(f)
    raw, t, ok = z["raw"], z["template"], z["ok"]
    return {
        "raw": raw,
        "t": t,
        "ok": ok,
        "sub": np.where(ok, raw - np.nan_to_num(t), 0.0).astype(np.float32),
        "view": z["view"],
        "q": json.loads(str(z["q"])),
        "info": json.loads(str(z["info"])),
    }


def run_stamp(cfg, s_, r_, hs=None) -> str:
    """What a run's other binnings (its template, its hits) are made from: its cache file, its step-5 result and the
    global threshold. A re-cached run of its window renews its step-5 result too (step 4 sees the new cache stamp, step 5
    --add recomputes every run whose window holds it), so the pool's other runs need no stamp here."""
    hs = hs or json.load(open(f"{PD(cfg)}/hits_summary.json"))
    return f"{W.stamp(os.path.join(C(cfg), f'{s_}_{int(r_):05d}.h5'))}|{hs['runs'].get(f'{s_}:{r_}', {}).get('updated', '')}|{hs['summary']['theta']}"


def bin_stamp(cfg, key) -> str:
    """The stamp of a hit's other binnings: its run's (run_stamp)."""
    s_, r_, _ = key.split("|")
    return run_stamp(cfg, s_, r_)


def bin_current(cfg, key, b) -> bool:
    f = bin_file(cfg, key, b)
    if not os.path.exists(f):
        return False
    z = np.load(f)
    return "stamp" in z and str(z["stamp"]) == bin_stamp(cfg, key)


def binnings_of(cfg, key) -> list:
    """The binnings of a hit that are made and current (made from the present step 5 and photon cache)."""
    d = refine_store(cfg).dir(key, create=False)
    have = {
        int(m.group(1))
        for f in (os.listdir(d) if os.path.isdir(d) else [])
        if (m := re.fullmatch(r"bin(\d)\.npz", f))
    }
    return sorted({b for b in have if bin_current(cfg, key, b)} | {b0_of(cfg)})


def derive_binning(cfg, key, b, progress=None):
    """A hit at another binning: its run's template at b from the step-5 pool, the hit's counts at b, the model's
    reconstruction at b (in its min-cut placement: the frame of this binning) with the fitted quality; stored in
    <hit>/bin<b>.npz and added as a trial ("k2rNN", binning b)."""
    from workbench import rebin as RB

    b, kt = int(b), tuple(key.split("|"))
    if b == b0_of(cfg) or b not in (1, 2, 3, 4):
        raise ValueError(f"binning {b}: choose 1–4, not the processing's own")
    set_detector(cfg)
    ctx = rebin_ctx(cfg)
    dev = CM.device(cfg)
    s_, r_, shot = kt
    with CM.GPU_LOCK:
        t, info = RB.template_at(ctx, s_, r_, b, dev, progress)
    progress and progress("the hit at the new binning")
    sh, how = RB.shots_at(ctx, s_, r_, [int(shot)], b, 1)
    raw, mask = sh[int(shot)]
    ok = mask & np.isfinite(t)
    sub = np.where(ok, raw - np.nan_to_num(t), 0.0).astype(np.float32)
    progress and progress("k2rNN")
    r = CM.reconstruct(sub[None], ok[None], dev, cfg)
    view = r["view"][0].astype(np.float32)
    q = CM.quality(view[None], raw, ok, t, dev)[0]
    q = {"dq": q["dq"], "rq": q["rq"], "sigma": q.get("sigma"), "placement": "mincut"}
    info = {**info, "hit_from": how, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    f = bin_file(cfg, key, b)
    np.savez(
        f + ".tmp.npz",
        raw=raw,
        template=t,
        ok=ok,
        view=view,
        q=json.dumps(q),
        info=json.dumps(clean(info)),
        stamp=bin_stamp(cfg, key),
    )
    os.replace(f + ".tmp.npz", f)
    st = refine_store(cfg)
    sup = CM.li_support(view)
    tr = st.add(key, {"object": view, "support": sup, "error": None, "seconds": 0.0, "path": []},
                {"algorithm": "model", "binning": b, "n_iter": 0, "init": "-", "n_seed": 1, "params": {},
                 "support_px": int(sup.sum()), "support_initial_px": int(sup.sum()), "support_outside_px": 0,
                 "shift": [0, 0], "masked_px": 0, "twin": False, "dq": q["dq"], "rq": q["rq"],
                 "note": f"k2rNN at binning {b} (template from the step-5 pool of {info['pool']} shots, read from the "
                         f"{'cache' if info['shots_from'] == ['cache'] else 'raw files'})"})  # fmt: skip
    return {"trial": tr, "info": info, "binnings": binnings_of(cfg, key)}


def shown_binning(cfg, key) -> int:
    """The binning of a hit's shown image: its final trial's, else the processing's."""
    k = "|".join(key) if isinstance(key, tuple) else key
    n = refine_store(cfg).final(k)
    return b0_of(cfg) if n is None else trial_binning(cfg, k, n)


def refine_shot(cfg, key, b=None):
    """Everything the Refine tab needs for one hit at binning b (default the processing's): the pattern, the model's
    output and quality, the working support (default Li of the k2rNN output) and pattern mask of that binning, all
    trials, the binnings made."""

    b0 = b0_of(cfg)
    b = int(b or b0)
    h = hit_at(cfg, key, b)
    st = refine_store(cfg)
    sup = refine_array(st, key, "support", b, b0)
    um = refine_array(st, key, "mask", b, b0)
    trs = st.trials(key)
    for tr in trs:
        tr.setdefault("binning", b0)
    hp = h if b == b0 else hit_at(cfg, key, b0)  # the processing's k2rNN output, always shown first
    return {"key": key, "binning": b, "binning_processing": b0, "binnings": binnings_of(cfg, key),
            "view_processing": b64f(hp["view"]), "quality_processing": hp["q"],
            "pattern": b64q(np.where(h["ok"], h["sub"], np.nan)), "valid": b64u(h["ok"]), "view": b64f(h["view"]),
            "support": b64u(sup if sup is not None else CM.li_support(h["view"])),
            "user_mask": b64u(um if um is not None else np.zeros_like(h["ok"])), "trials": trs, "final": st.final(key),
            "quality_model": h["q"], "info": h.get("info")}  # fmt: skip


def refine_trials(cfg, key):
    """The hit's trials and final only."""
    b0 = b0_of(cfg)
    st = refine_store(cfg)
    trs = st.trials(key)
    for tr in trs:
        tr.setdefault("binning", b0)
    return {"key": key, "trials": trs, "final": st.final(key)}


def trial_binning(cfg, key, n) -> int:
    t = next((x for x in refine_store(cfg).trials(key) if x["n"] == int(n)), {})
    return int(t.get("binning", b0_of(cfg)))


def refine_source(cfg, key, src, b=None):
    """The k2rNN output at binning b (its frame) or a trial's object."""
    if str(src).startswith("trial:"):
        return refine_store(cfg).object(key, int(str(src).split(":")[1]))
    return hit_at(cfg, key, b or b0_of(cfg))["view"]


def refine_fft(cfg, key, src, kind, um=None, b=None):
    """The shown result's |F x|^2 scaled to the input (at the result's binning), or the residual with the masked /
    unmeasured bins as 0."""

    b0 = b0_of(cfg)
    if str(src).startswith("trial:"):
        b = trial_binning(cfg, key, int(str(src).split(":")[1]))
    b = int(b or b0)
    h = hit_at(cfg, key, b)
    ok, sub = h["ok"], h["sub"]
    if um is None or um.shape != ok.shape:
        um = refine_array(refine_store(cfg), key, "mask", b, b0, np.zeros_like(ok))
    meas = ok & ~um
    op = CM.object_pattern(refine_source(cfg, key, src, b), sub, meas)
    a = (
        op["model"]
        if kind == "fft"
        else np.where(meas, np.nan_to_num(op["z"]), 0.0).astype(np.float32)
    )
    return a, {"scale": op["scale"], "masked": int(um.sum()), "binning": b}


def trial_shift(st, key, n) -> tuple:
    """(dy, dx) of a trial's window from the model's frame."""
    t = next((x for x in st.trials(key) if x["n"] == int(n)), {})
    return tuple(int(v) for v in t.get("shift", (0, 0)))


def to_model_frame(m, shift):
    """A 64 x 64 mask of a window shifted by (dy, dx) in the model's frame (the parts outside it dropped)."""
    dy, dx = shift
    out = np.zeros_like(m)
    ys, xs = np.nonzero(m)
    y, x = ys + dy, xs + dx
    k = (y >= 0) & (y < m.shape[0]) & (x >= 0) & (x < m.shape[1])
    out[y[k], x[k]] = m[ys[k], xs[k]]
    return out


def refine_gpus(cfg) -> list[str]:
    """The GPUs a Refine trial with several starts spreads them over: every checked GPU this computer has that
    no long one-GPU step holds; none: the first GPU the server sees."""

    sel = gpu_list(cfg)
    devs = []
    for g in [g for g in sel if g not in held_gpus()] or sel:
        try:
            d = f"cuda:{CM.visible_index(g)}"
        except ValueError:
            continue
        if d not in devs:
            devs.append(d)
    return devs or [CM.device(cfg)]


def physical_gpu(d: str):
    """The nvidia-smi index of a cuda device of this process (``compute.physical_index``)."""

    return CM.physical_index(d)


def refine_gpu_info(cfg) -> dict:
    """The page's note on a multi-seed trial: its GPUs, the auto batch and what fits now in their free memory
    (nvidia-smi: no CUDA context is made for a page visit; the trial measures again when it starts), plain and with a
    fitted internal error; a GPU without room for one start is left out by the trial."""

    gd = refine_gpus(cfg)
    ids = [physical_gpu(d) for d in gd]
    free = {
        g["index"]: (g["mem_total"] - g["mem_used"]) * 2**20
        for g in gpu_status()
        if "mem_total" in g
    }
    caps = {f: {i: CM.vram_cap(free[i], fitted=f) for i in ids if i in free} for f in (False, True)}

    def low(c):  # as the trial: the smallest cap of the GPUs with room for one start (0: none has)
        ok = [x for x in c.values() if x >= 1]
        return (min(ok) if ok else 0) if c else None

    try:
        ab = CM.auto_batch(gd, free={d: free[i] for d, i in zip(gd, ids) if i in free})
    except Exception:  # noqa: BLE001  (no usable CUDA: the trial reports it)
        ab = None
    return {
        "gpus": ids,
        "auto_batch": ab,
        "vram_cap": low(caps[False]),
        "vram_cap_fitted": low(caps[True]),
        "gpus_full": [i for i, x in caps[False].items() if x < 1],
        "vram_free_gib": {i: round(free[i] / 2**30, 1) for i in ids if i in free},
    }


def refine_run(cfg, body, progress=None):
    """A new trial at the chosen binning: an iterative algorithm, or k2rNN on the pattern with the pattern mask
    (the masked bins treated as unmeasured), its output placed in the frame of this binning's k2rNN output.
    several starts are spread over ``refine_gpus`` (one start: the interactive GPU) in batches of
    ``compute.auto_batch``, at most what fits in each GPU's free memory."""
    from workbench import rebin as RB

    key = body["key"]
    b0 = b0_of(cfg)
    b = int(body.get("binning") or b0)
    h = hit_at(cfg, key, b)
    raw, t, ok, sub, view = h["raw"], h["t"], h["ok"], h["sub"], h["view"]
    st = refine_store(cfg)
    sup = (
        unb64u(body["support"])
        if body.get("support")
        else refine_array(st, key, "support", b, b0, CM.li_support(view))
    )
    um = (
        unb64u(body["user_mask"])
        if body.get("user_mask")
        else refine_array(st, key, "mask", b, b0, np.zeros_like(ok))
    )
    st.save_array(key, arr_name("support", b), sup)
    st.save_array(key, arr_name("mask", b), um)
    dev = CM.device(cfg)
    if body["algorithm"] == "model":
        t0 = time.time()
        r = CM.reconstruct(sub[None], (ok & ~um)[None], dev, cfg)
        obj, twin = RB.place_like(r["out"][0], view)
        qa = CM.quality(obj[None], raw, ok & ~um, t, dev)[0]
        osup = CM.li_support(obj)
        meta = {"algorithm": "model", "binning": b, "n_iter": 0, "init": "-", "n_seed": 1, "params": {},
                "support_px": int(osup.sum()), "support_initial_px": int(sup.sum()), "support_outside_px": 0, "shift": [0, 0],
                "masked_px": int(um.sum()), "twin": bool(twin), "dq": qa["dq"], "rq": qa["rq"], "sigma": qa.get("sigma"),
                "note": "k2rNN on the pattern with your mask (masked bins unmeasured); min-cut placement as step 6"
                        + (", as its twin (closer to this binning's k2rNN output)" if twin else "") + "; support: Li threshold of the result"}  # fmt: skip
        return st.add(
            key,
            {
                "object": obj,
                "support": osup,
                "error": None,
                "seconds": time.time() - t0,
                "path": [],
                "mask": um,
            },
            meta,
        )
    if body["algorithm"] == "cut":  # the shown output with every pixel outside the support set to 0
        t0, shown = time.time(), body.get("init", "model")
        x0, sh, parent = view, (0, 0), None
        if shown.startswith("trial:"):
            n0 = int(shown.split(":")[1])
            if trial_binning(cfg, key, n0) != b:
                raise ValueError(f"trial #{n0} has another binning than {b}")
            x0, sh, parent = st.object(key, n0), trial_shift(st, key, n0), n0
        osup = np.zeros_like(
            sup
        )  # the support (model's frame) in the shown window: osup[y, x] = sup[y + dy, x + dx]
        dy, dx = sh
        osup[max(0, -dy) : 64 - max(0, dy), max(0, -dx) : 64 - max(0, dx)] = sup[
            max(0, dy) : 64 + min(0, dy), max(0, dx) : 64 + min(0, dx)
        ]
        obj = np.where(osup, x0, 0).astype(np.float32)
        qa = CM.quality(obj[None], raw, ok & ~um, t, dev)[0]
        meta = {"algorithm": "cut", "binning": b, "n_iter": 0, "init": shown, "parent": parent, "n_seed": 1, "params": {},
                "support_px": int(osup.sum()), "support_initial_px": int(sup.sum()), "support_outside_px": int(sup.sum() - osup.sum()),
                "shift": [int(dy), int(dx)], "masked_px": int(um.sum()), "dq": qa["dq"], "rq": qa["rq"], "sigma": qa.get("sigma"),
                "note": "the shown output with every pixel outside your support set to 0 (no iterations)"}  # fmt: skip
        return st.add(key, {"object": obj, "support": osup, "error": None, "seconds": time.time() - t0, "path": [],
                            "init_support": sup, "mask": um}, meta)  # fmt: skip
    # init = the shown output ("model" or "trial:<n>"); random: n_seed seeds whose phases are the shown output's
    # plus uniform random phases in +- phase_ratio pi (1: fully random, the shown output not used)
    shown = body.get("init", "model")
    rnd = bool(body.get("random"))
    ratio = (
        min(
            1.0,
            max(
                0.0, float(body.get("phase_ratio", 1) if body.get("phase_ratio") is not None else 1)
            ),
        )
        if rnd
        else 0.0
    )
    rnd = rnd and ratio > 0  # range 0: the shown output's phases, one start
    x0, x0_shift, parent = view, (0, 0), None
    # a trial in its window (shifted from the model's frame if ShrinkWrap needed it)
    if shown.startswith("trial:") and not (rnd and ratio >= 1):
        n0 = int(shown.split(":")[1])
        if trial_binning(cfg, key, n0) != b:
            raise ValueError(f"trial #{n0} has another binning than {b}")
        x0, x0_shift, parent = st.object(key, n0), trial_shift(st, key, n0), n0
    init = "random" if rnd and ratio >= 1 else "model"
    n_seed = max(1, int(body.get("n_seed") or 1)) if rnd else 1
    n_iter = int(body.get("n_iter", 300))
    seed = (
        int(body["seed"])
        if body.get("seed") is not None
        else int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
    )  # per trial
    meas = ok & ~um
    devs = refine_gpus(cfg) if n_seed > 1 else [dev]
    res = CM.refine(sub, ok, um, sup, x0, body["algorithm"], body.get("params", {}), n_iter, dev, init=init, n_seed=n_seed,
                    seed=seed, init_shift=x0_shift, phase_ratio=ratio, devices=devs, fit_data=(raw, meas, t),
                    progress=progress)  # fmt: skip
    # a fitted internal error is scored in compute.refine, per batch (each start: its sampled iterate of the
    # lowest fitted metric, its path the sampled values)
    objs, sups, shifts = (
        list(res["objects"]),
        list(res["supports"]),
        [list(x) for x in res["shifts"]],
    )
    outs, errs, paths = list(res["support_outside"]), list(res["errors"]), res["paths"]
    score = errs  # every seed keeps its best iterate by the internal error; the seeds are ranked by it too
    order = [
        int(i)
        for i in np.argsort(
            np.where(np.isfinite(np.asarray(score, float)), score, np.inf), kind="stable"
        )
    ]
    k0, combine = order[0], body.get("combine", "best") if len(objs) > 1 else "best"
    best_n = max(2, min(int(body.get("best_n") or 5), len(objs))) if combine != "best" else 1
    members = order[:best_n]
    best_imgs, align = (
        CM.align_stack(np.stack([objs[i] for i in members])) if best_n > 1 else (None, None)
    )
    save_best = best_n > 1 and bool(body.get("save_best", True))
    # the final object from the aligned best N; its support by the Li threshold
    if combine != "best":
        obj = CM.combine_images(best_imgs, combine)
        osup = CM.li_support(obj)
    else:
        obj, osup = objs[k0], sups[k0]
    qa = CM.quality(np.asarray(obj)[None], raw, meas, t, dev)[0]
    out = {"object": np.asarray(obj, np.float32), "support": np.asarray(osup, bool), "path": paths[k0],
           "error": float(errs[k0]) if np.isfinite(errs[k0]) else None, "seconds": res["seconds"],
           "best_images": best_imgs if save_best else None, "init_support": sup, "mask": um}  # fmt: skip
    meta = {"algorithm": body["algorithm"], "binning": b, "n_iter": n_iter, "init": "random" if rnd else shown, "parent": parent,
            "from": shown if parent is not None or (rnd and ratio < 1) else None, "n_seed": n_seed,
            "phase_ratio": ratio if rnd else None, "seed": seed if n_seed > 1 or init == "random" or ratio > 0 else None,
            "params": res["params"], "best_n": best_n, "combine": combine,
            "best_saved": save_best,
            "best_members": members, "best_scores": [None if not np.isfinite(score[i]) else float(score[i]) for i in members],
            # a combined image has no history of its own: the combined seeds' histories (the best first), thinned
            "best_paths": [CM._thin(paths[i]) for i in members] if combine != "best" else None,
            "best_align": align, "support_px": int(np.asarray(osup).sum()), "support_initial_px": int(sup.sum()),
            "support_outside_px": int(outs[k0]) if combine == "best" else 0, "shift": [int(v) for v in shifts[k0]],
            "masked_px": int(um.sum()), "dq": qa["dq"], "rq": qa["rq"], "sigma": qa["sigma"],
            "gpus": [physical_gpu(d) for d in res["devices"]], "gpus_left_out": [physical_gpu(d) for d in res.get("devices_dropped", [])],
            "batch_size": res["batch_size"], "batch_asked": res["batch_asked"],
            "batch_vram_cap": res["batch_vram_cap"], "batch_limited": res["batch_limited"]}  # fmt: skip
    return st.add(key, out, meta)


# ---------- the Refine job queue: trials run one at a time, first in, first out ----------------------
REFQ: list = []  # jobs: waiting, the running one, and the last finished (newest last)
REFQ_CV = threading.Condition()
REFQ_KEEP = 30  # finished jobs kept for the table


def refine_submit(cfg, body) -> str:
    """A trial into the queue -> its task id (``/api/task``: "waiting (n ahead)" until it runs, then its progress)."""
    tid = f"refine_{time.time():.6f}"
    many = bool(body.get("random")) and body.get("algorithm") not in ("model", "cut")
    job = {"task": tid, "key": body["key"], "binning": body.get("binning"), "algorithm": body.get("algorithm"),
           "n_seed": int(body.get("n_seed") or 1) if many else 1, "n_iter": int(body.get("n_iter") or 0),
           "init": body.get("init"), "state": "waiting", "submitted": time.time()}  # fmt: skip
    with REFQ_CV:
        TASKS[tid] = {
            "id": tid,
            "kind": "refine",
            "status": "running",
            "start": time.time(),
            "msg": "waiting",
        }
        REFQ.append({**job, "_cfg": cfg, "_body": body})
        _refq_notes()
        if not any(t.name == "refine-queue" and t.is_alive() for t in threading.enumerate()):
            threading.Thread(target=_refq_worker, name="refine-queue", daemon=True).start()
        REFQ_CV.notify_all()
    return tid


def _refq_notes():  # (under REFQ_CV) each waiting job's place in its task's message
    for i, j in enumerate([j for j in REFQ if j["state"] == "waiting"]):
        TASKS[j["task"]]["msg"] = f"waiting ({i} ahead)" if i else "waiting (next)"


def _refq_worker():
    while True:
        with REFQ_CV:
            while not any(j["state"] == "waiting" for j in REFQ):
                REFQ_CV.wait()
            job = next(j for j in REFQ if j["state"] == "waiting")
            job.update(state="running", started=time.time())
            t = TASKS[job["task"]]  # the trial's task record
            t.update(start=job["started"], msg="")  # the task's clock: its own run
            _refq_notes()
        try:
            res = refine_run(job["_cfg"], job["_body"], progress=lambda m: t.update(msg=str(m)))
            t.update(result=res, seconds=time.time() - job["started"], status="done")
            job.update(state="done", n=res.get("n"))
        except Exception as e:  # noqa: BLE001
            t.update(
                status="error",
                error=f"{type(e).__name__}: {e}",
                trace=traceback.format_exc()[-1500:],
                seconds=time.time() - job["started"],
            )
            job.update(state="error", error=f"{type(e).__name__}: {e}")
        with REFQ_CV:
            job["ended"] = time.time()
            job.pop("_cfg", None), job.pop("_body", None)
            old = [j for j in REFQ if j["state"] not in ("waiting", "running")]
            for j in old[: max(0, len(old) - REFQ_KEEP)]:
                REFQ.remove(j)


def refine_cancel(tid) -> dict:
    """A waiting trial leaves the queue (a running one cannot be stopped)."""
    with REFQ_CV:
        job = next((j for j in REFQ if j["task"] == tid), None)
        if job is None:
            raise ValueError("no such trial in the queue")
        if job["state"] != "waiting":
            raise ValueError(
                "only a waiting trial can be cancelled"
                + (" (this one is running)" if job["state"] == "running" else "")
            )
        job.update(state="cancelled", ended=time.time())
        job.pop("_cfg", None), job.pop("_body", None)
        TASKS[tid].update(status="error", error="cancelled", cancelled=True, seconds=0.0)
        _refq_notes()
    return {"ok": True}


def refine_jobs() -> list:
    """The queue for the page's table: every job (oldest first) without its inputs; waiting ones with their place."""
    with REFQ_CV:
        w = [j["task"] for j in REFQ if j["state"] == "waiting"]
        now = time.time()
        return [{**{k: v for k, v in j.items() if not k.startswith("_")}, "ahead": w.index(j["task"]) if j["task"] in w else None,
                 "msg": TASKS.get(j["task"], {}).get("msg", ""),
                 "seconds": (j.get("ended") or now) - j["started"] if j.get("started") else None} for j in REFQ]  # fmt: skip


# ---------- export of selected hits ----------------------------------------------------------------------------------
METRIC_NOTES = {
    "units": "patterns in photons per bin (the processing's binning, meta.binning; FP32); images in the 64 x 64 window of "
    "the k2rNN output",
    "pattern_raw": "photon counts of the hit (invalid bins 0; valid_mask)",
    "template": "the run's background template (photons)",
    "pattern_subtracted": "pattern_raw - template on the valid bins (the refinement input)",
    "model_image": "k2rNN's output in the min-cut placement (the refinement window and init)",
    "final_image": "the hit's final image as shown in Hits and Refine: the chosen trial's object at its own binning and "
    "window (meta.final_image_binning), else the k2rNN output; the delay tree uses it resampled to the "
    "processing's binning and min-cut placed",
    "model_image_kept": "k2rNN's output in the placement kept by step 6 (lower fitted <D>q)",
    "fitted": "<D>q (mean over |q| shells of the shell-averaged Poisson deviance), <RF>q (mean over |q| shells of the "
    "Fourier R-factor on the bins with an expected count of at least 3 photons): lambda = c K_sigma(|F x|^2) + "
    "template fitted to the raw counts with the partial coherence fitted inside (as in step 6); lower is better; "
    "K_sigma: the Gaussian Schell model, the object's autocorrelation times exp(-r^2 / 4 sigma^2) with the "
    "coherence length sigma in pixels of the real-space grid (larger = more coherent; a blur of |F x|^2 of "
    "~58 / sigma bins; sigma inf = fully coherent)",
    "unfitted": "rf = sum|s|F x| - sqrt(I)| / sum sqrt(I), nll = mean(lam - I log lam + log I!) over I > 1, lam = (s|F x|)^2, "
    "one least-squares scale s, I = pattern_subtracted ≥ 0 on the valid bins not in user_mask (the current "
    "mask); rf agrees closely with PhaseRetrieval's R, nll is NOT PhaseRetrieval's NLL (no scale fit there)",
    "binnings": "trials.binning: the binning of each trial (meta.binning: the processing's); a trial at another binning "
    "was made from the hit at that binning (arrays pattern_raw_b<b>, template_b<b> (the run's template at b "
    "from step 5's background pool), pattern_subtracted_b<b>, valid_mask_b<b>, user_mask_b<b>, "
    "model_image_b<b>; meta.model_b<b>: the model's fitted quality there) and its metrics are against that "
    "pattern; algorithm 'model': k2rNN on the pattern with the hand-drawn pattern mask (trials.twin 1: placed as its "
    "twin)",
    "trial_support": "trials.support: each trial's own support (with ShrinkWrap: the support in force at its kept "
    "iterate, on which its object is projected), zeros where unknown (trials before "
    "trials.support_known 0); support_px its size, support_initial_px the support it started from; "
    "trials.shift (dy, dx): the trial's 64 x 64 window (image and support alike) relative to the model's "
    "frame, nonzero only when its support left that frame (the window with the most of the object)",
    "internal_error": "the internal error of the kept iterate: PhaseRetrieval's R or NLL, or the fitted <RF>q / <D>q of the "
    "iterate sampled every params.fit_every iterations (params.error); error_path: per iteration "
    "(thinned to the lowest value per bin, NaN where not computed)",
    "trial_lineage": "trials.parent: the trial a trial started from (-1: from the k2rNN output or fully random phases); "
    "trials.from: its starting output when random phases were added to it; a trial with descendants "
    "cannot be removed in the GUI",
    "trial_seeds": "init 'random': n_seed random seeds whose Fourier phases are the starting output's plus uniform random "
    "phases in ± phase_ratio π (1: fully random); seed: the random seed of the trial (−1: none); gpus, batch_size: the "
    "GPUs (nvidia-smi indices) and the starts per batch it ran with (−1: before the starts and results do "
    "not depend on them); each seed "
    "keeps its best iterate by the internal error and the seeds are ranked by it",
    "trial_final": "combine: the trial's image is the best seed's object ('best') or the arithmetic mean ('mean'), geometric "
    "mean ('geo') or rank-1 approximation ('lowrank') of the best_n seeds aligned to the best (best_align: "
    "shift and twin per seed; best_members, best_scores: the seeds and their internal errors; support: the Li "
    "threshold of the combined image); best_images: the aligned best_n objects if kept (best_images_n of "
    "them, zero padded); best_paths: a combined image's best_n seeds' internal-error paths (JSON, the best first, "
    "thinned as error_path; error_path and internal_error are the best seed's: the combined image has no "
    "history of its own); sigma_fit: the fitted coherence length sigma (pixels of the real-space grid; inf = "
    "fully coherent) with dq_fit / rq_fit",
    "trial_inputs": "init_support (64 x 64) and mask_used (pattern bins treated as unknown) the trial started from "
    "(inputs_known 0: trials before whose inputs were not stored; algorithm 'model' and the trials of "
    "another binning made by 'derive' use no support: init_support zero)",
}


def export_record(cfg, key):
    d = need_data(cfg)
    kt = tuple(key.split("|"))
    i = d["pos"][kt]
    q = d["q"][i]
    raw, t, ok, sub = hit_arrays(cfg, kt)
    st = refine_store(cfg)
    view = np.asarray(d["view"][i], np.float32)
    kept = np.asarray(d["recon"][i], np.float32)
    sup = refine_array(st, key, "support", d["binning"], d["binning"], CM.li_support(view))
    um = refine_array(st, key, "mask", d["binning"], d["binning"], np.zeros_like(ok))
    meas = ok & ~um
    dev = CM.device(cfg)
    g = int(d["group"][i])
    nm = d["names"].get(g, {})
    gain = gain_of(cfg)
    meta = {"series": kt[0], "run": int(kt[1]), "shot": int(kt[2]), "fluence": float(d["case"][i][0]),
            "delay": float(d["case"][i][1]), "group": g, "group_name": nm.get("name"), "group_category": nm.get("category"),
            "label": read_labels(cfg).get(key), "p_single": None if not np.isfinite(d["p"][i]) else float(d["p"][i]),
            "photons_thr0p5": float(q["photons_thr0p5"]), "excess_photons": float(q.get("excess_photons") or "nan"),
            "processing": cfg.get("processing"), "grouping": d["grouping"],
            "model": MODEL_NAME, "model_file": os.path.basename(CM.model_path(cfg)), "versions": Versions(),
            "binning": d["binning"], "gain_raw_per_photon": gain,
            "cache_file": os.path.join(C(cfg), f"{kt[0]}_{int(kt[1]):05d}.h5"), "exported": time.strftime("%Y-%m-%d %H:%M:%S"),
            "notes": METRIC_NOTES}  # fmt: skip
    fin = st.final(key)
    meta["final_image_source"] = (
        "k2rNN output (min-cut placement)" if fin is None else f"refinement trial {fin}"
    )
    meta["final_image_binning"] = int(d["binning"]) if fin is None else trial_binning(cfg, key, fin)
    arrays = {"final_image": shown_image(cfg, d, kt),
              "pattern_raw": raw, "template": np.nan_to_num(t), "pattern_subtracted": sub, "valid_mask": ok.astype(np.uint8),
              "user_mask": um.astype(np.uint8), "support": sup.astype(np.uint8), "model_image": view, "model_image_kept": kept}  # fmt: skip
    fv = CM.quality(view[None], raw, ok, t, dev)[0]
    uv, uk = CM.unfitted(np.stack([view, kept]), sub, meas)
    model = {"placement_kept": q.get("placement"), "dq_fit_kept": float(q["dq_fit"]), "rq_fit_kept": float(q["rq_fit"]),
             "dq_fit": fv["dq"], "rq_fit": fv["rq"],
             "rf": uv["rf"], "nll": uv["nll"], "rf_kept": uk["rf"], "nll_kept": uk["nll"]}  # fmt: skip
    trs = st.trials(key)
    b0 = int(d["binning"])
    for tr in trs:
        tr.setdefault("binning", b0)
    imgs = (
        np.stack([st.object(key, tr["n"]) for tr in trs]).astype(np.float32)
        if trs
        else np.zeros((0, 64, 64), np.float32)
    )
    un = [None] * len(
        trs
    )  # the unfitted metrics against the pattern (and mask) of each trial's binning
    for b in sorted({tr["binning"] for tr in trs}):
        j = [i for i, tr in enumerate(trs) if tr["binning"] == b]
        if b == b0:
            ub = CM.unfitted(imgs[j], sub, meas)
        else:
            try:
                hb = hit_at(cfg, key, b)
            except ValueError as e:  # the binning is stale (step 5 or the cache changed): its trials without rf / nll
                meta.setdefault("stale_binnings", {})[str(b)] = str(e)
                for i in j:
                    un[i] = {"rf": np.nan, "nll": np.nan}
                continue
            umb = refine_array(st, key, "mask", b, b0, np.zeros_like(hb["ok"]))
            ub = CM.unfitted(imgs[j], hb["sub"], hb["ok"] & ~umb)
            for nm, v in (("pattern_raw", hb["raw"]), ("template", np.nan_to_num(hb["t"])), ("pattern_subtracted", hb["sub"]),
                          ("valid_mask", hb["ok"].astype(np.uint8)), ("user_mask", umb.astype(np.uint8)), ("model_image", hb["view"])):  # fmt: skip
                arrays[f"{nm}_b{b}"] = v
            meta[f"model_b{b}"] = hb["q"]
        for i, u in zip(j, ub):
            un[i] = u
    L = max([len(tr.get("path") or []) for tr in trs], default=0)
    paths = np.full((len(trs), L), np.nan, np.float32)
    for j, tr in enumerate(trs):
        pth = [np.nan if v is None else v for v in (tr.get("path") or [])]
        paths[j, : len(pth)] = pth
    trials = {"images": imgs, "n": np.array([tr["n"] for tr in trs], np.int32),
              "algorithm": [tr["algorithm"] for tr in trs], "n_iter": np.array([tr["n_iter"] for tr in trs], np.int32),
              "init": [tr["init"] for tr in trs], "n_seed": np.array([tr.get("n_seed", 1) for tr in trs], np.int32),
              "select": [tr.get("select", "error") for tr in trs], "params": [json.dumps(tr.get("params", {})) for tr in trs],
              "internal_error": np.array([np.nan if tr["error"] is None else tr["error"] for tr in trs], np.float32),
              "error_path": paths, "binning": np.array([tr["binning"] for tr in trs], np.int32),
              "twin": np.array([int(bool(tr.get("twin"))) for tr in trs], np.uint8),
              "dq_fit": np.array([tr["dq"] for tr in trs], np.float32), "rq_fit": np.array([tr["rq"] for tr in trs], np.float32),
              "rf": np.array([u["rf"] for u in un], np.float32), "nll": np.array([u["nll"] for u in un], np.float32),
              "support_px": np.array([tr.get("support_px", 0) for tr in trs], np.int32),
              "support": np.stack([(lambda x: np.zeros((64, 64), np.uint8) if x is None else x.astype(np.uint8))(st.support(key, tr["n"]))
                                   for tr in trs]) if trs else np.zeros((0, 64, 64), np.uint8),
              "support_known": np.array([st.support(key, tr["n"]) is not None for tr in trs], np.uint8),
              "shift": np.array([tr.get("shift", [0, 0]) for tr in trs], np.int32).reshape(-1, 2),
              "masked_px": np.array([tr.get("masked_px", 0) for tr in trs], np.int32), "time": [tr.get("time", "") for tr in trs],
              # the lineage, the random seeds and the final object of every trial
              "parent": np.array([-1 if CM.trial_parent(tr) is None else CM.trial_parent(tr) for tr in trs], np.int32),
              "from": [tr.get("from") or "" for tr in trs],
              "phase_ratio": np.array([np.nan if tr.get("phase_ratio") is None else tr["phase_ratio"] for tr in trs], np.float32),
              "seed": np.array([-1 if tr.get("seed") is None else tr["seed"] for tr in trs], np.int64),
              "combine": [tr.get("combine") or "best" for tr in trs], "best_n": np.array([tr.get("best_n", 1) for tr in trs], np.int32),
              "best_members": [json.dumps(tr.get("best_members") or []) for tr in trs],
              "best_scores": [json.dumps(tr.get("best_scores") or []) for tr in trs],
              "best_align": [json.dumps(tr.get("best_align") or []) for tr in trs],
              "best_paths": [json.dumps(tr.get("best_paths") or []) for tr in trs],  # the combined seeds' error paths
              "sigma_fit": np.array([np.nan if tr.get("sigma") is None else np.inf if tr["sigma"] <= 0 else tr["sigma"] for tr in trs],
                                    np.float32),  # the fully coherent fit (stored 0) as inf
              "support_initial_px": np.array([tr.get("support_initial_px", -1) for tr in trs], np.int32),
              "support_outside_px": np.array([tr.get("support_outside_px", 0) for tr in trs], np.int32),
              "gpus": [json.dumps(tr.get("gpus") or []) for tr in trs],  # where it ran (the result does not depend on it)
              "batch_size": np.array([tr.get("batch_size") or -1 for tr in trs], np.int32),
              "seconds": np.array([np.nan if tr.get("seconds") is None else tr["seconds"] for tr in trs], np.float32), "note": [tr.get("note", "") for tr in trs],
              "final": np.array([int(tr["n"] == fin) for tr in trs], np.uint8)}  # fmt: skip
    nb = max(
        [len(x) for x in (st.best_images(key, tr["n"]) for tr in trs) if x is not None], default=0
    )
    trials["best_images"] = np.zeros(
        (len(trs), nb, 64, 64), np.float32
    )  # padded; trials.best_images_n the count kept
    trials["best_images_n"] = np.zeros(len(trs), np.int32)
    trials["init_support"] = np.zeros((len(trs), 64, 64), np.uint8)
    trials["mask_used"] = np.zeros((len(trs), *ok.shape), np.uint8)
    trials["inputs_known"] = np.zeros(len(trs), np.uint8)  # 1: init_support and mask_used stored
    for j, tr in enumerate(trs):
        bi = st.best_images(key, tr["n"])
        if bi is not None:
            trials["best_images"][j, : len(bi)], trials["best_images_n"][j] = bi, len(bi)
        isup, mk = (
            st.trial_array(key, tr["n"], "init_support"),
            st.trial_array(key, tr["n"], "mask"),
        )
        if mk is not None and mk.shape == ok.shape:
            trials["mask_used"][j] = mk
            trials["inputs_known"][j] = 1
        if isup is not None:
            trials["init_support"][j] = isup
    return {"meta": meta, "arrays": arrays, "model": model, "trials": trials}


def export_shots(cfg, body):
    from workbench import export as E

    outdir = inside_root(
        body.get("outdir") or f"{STATE}/exports", cfg
    )  # exports only inside the configured directories
    recs = [export_record(cfg, k) for k in body["keys"]]
    paths = E.write(
        recs,
        body.get("fmt", "h5"),
        body.get("mode", "per_shot"),
        outdir,
        body.get("name") or "refine_export",
    )
    return {"paths": paths, "shots": len(recs)}


# ---------- run viewer -----------------------------------------------------------------------------------------------
VIEW = None


def viewer():
    global VIEW
    if VIEW is None:
        VIEW = CM.RunView()
    return VIEW


def detector_file(cfg) -> str:
    """The configured detector code as a file (a path, or the name of a bundled one in workbench/detectors)."""
    v = str(cfg.get("detector_code") or "").strip()
    if not v:
        raise ValueError("choose the Detector code first (Configuration: Data)")
    v = os.path.expanduser(v)
    return v if os.path.sep in v or v.endswith(".py") else os.path.join(DETECTORS, v + ".py")


def set_detector(cfg):
    """The in-process detector code and data locations (``workbench.lib.paths``) of the run viewer and Refine."""
    from workbench.lib import paths as P

    det = detector_file(cfg)
    if os.path.abspath(P.DETECTOR) != os.path.abspath(det):
        P.DETECTOR, P._DET = det, None
    P.RAW = os.pathsep.join(as_list(cfg["raw_dir"]))
    P.DATA = D(cfg)


def detector_check(cfg, body, progress=None):
    """Check a detector code (``workbench.detectors.check``) in a subprocess on the CPU: the code in ``body["code"]``
    (else the configured one); the real-run layer on ``body["series"]`` / ``body["run"]`` (else the run log's first
    run) under the configured raw-data directories, read only. The report with the URLs of layout.png and
    mean_frame.png (in <state>/detector_check/<id>/; the last few checks are kept)."""
    code = detector_file({"detector_code": body.get("code") or cfg.get("detector_code")})
    raw = os.pathsep.join(as_list(cfg["raw_dir"]))
    series, run = str(body.get("series") or "").strip(), body.get("run")
    if raw and not series and run in (None, ""):
        first = viewer_runs(cfg)["runs"][:1]
        if first:
            series, run = first[0]["series"], first[0]["run"]
    base = os.path.join(STATE, "detector_check")
    os.makedirs(base, exist_ok=True)
    for old in sorted(glob.glob(os.path.join(base, "*")))[:-4]:  # keep the last few checks
        shutil.rmtree(old, ignore_errors=True)
    cid = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    out = os.path.join(base, cid)
    cmd = [PY, "-B", "-m", "workbench.detectors.check", code, "--out", out, "--json", os.path.join(out, "report.json"),
           "--shots", str(int(body.get("shots") or 8))]  # fmt: skip
    if raw and series and run not in (None, ""):
        cmd += ["--raw-dir", raw, "--series", series, "--run", str(int(run))]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.Popen(
        cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    lines, t0 = [], time.time()
    for line in proc.stdout:
        lines.append(line.rstrip())
        if progress and line.strip():
            progress(line.strip()[:160])
        if time.time() - t0 > 1800:
            proc.kill()
            raise RuntimeError("the check took more than 30 min and was stopped")
    proc.wait()
    rf = os.path.join(out, "report.json")
    if not os.path.exists(rf):  # e.g. the checker itself failed: its output
        raise RuntimeError("the checker wrote no report:\n" + "\n".join(lines[-30:]))
    rep = json.load(open(rf))
    rep["images"] = {k: f"/api/detector/check_image?id={cid}&name={os.path.basename(v)}"
                     for k, v in rep.get("images", {}).items()}  # fmt: skip
    rep.update(
        series=series or None, run=None if run in (None, "") else int(run), raw=bool(raw), id=cid
    )
    return rep


def viewer_runs(cfg):
    rows, seen, err = [], set(), []
    filt = as_list(cfg["sample_filter"])
    lines = []
    for path in as_list(cfg["run_log"]):
        try:
            lines += list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
        except OSError as e:
            err.append(str(e))
    rl = read_run_labels(cfg)
    med, dark = run_photons(cfg)
    for r in lines:
        try:
            k = (r[cfg["log_col_series"]].strip(), int(float(r[cfg["log_col_run"]])))
        except (KeyError, TypeError, ValueError):
            continue
        if (filt and not any(f in k[0] for f in filt)) or k in seen:
            continue
        seen.add(k)
        rows.append({"series": k[0], "run": k[1], "fluence": r.get(cfg["log_col_fluence"]), "run_label": rl.get(k),
                     "photons": med.get(k),
                     "delay": r.get(cfg["log_col_delay"]),
                     "cached": os.path.exists(os.path.join(C(cfg), f"{k[0]}_{int(k[1]):05d}.h5")),
                     "vcached": os.path.exists(os.path.join(V(cfg), f"{k[0]}_{int(k[1]):05d}.h5"))})  # fmt: skip
    return {"runs": rows, "error": "; ".join(err) or None, "dark_level": dark}


_LOGCOND: dict = {}


def log_conditions(cfg) -> dict:
    """{(series, run): (fluence, delay)} from the run logs (kept until a log file changes)."""
    sig = tuple(
        (f, os.path.getmtime(f) if os.path.exists(f) else 0) for f in as_list(cfg["run_log"])
    ) + (cfg["log_col_series"], cfg["log_col_run"], cfg["log_col_fluence"], cfg["log_col_delay"])
    if sig not in _LOGCOND:
        _LOGCOND.clear()
        _LOGCOND[sig] = {
            (r["series"], int(r["run"])): (r["fluence"], r["delay"])
            for r in viewer_runs(cfg)["runs"]
        }
    return _LOGCOND[sig]


def viewer_centre(cfg, body, i=None, run_cache=True):
    """The centre: manual (row, col), else the cache's centre of shot i's run (its cached model input), else the
    configured centre file's global centre, else the detector's crop centre."""
    if body.get("row") not in (None, "") and body.get("col") not in (None, ""):
        return float(body["row"]), float(body["col"])
    i = body.get("i") if i is None else i
    if run_cache and VIEW and VIEW.items and i not in (None, ""):
        c = VIEW.run_of(int(i))["cached"]
        if c and np.all(np.isfinite(c["centre"])):
            return tuple(c["centre"])
    cf = centre_path(cfg)
    if os.path.exists(cf):
        s = json.load(open(cf))["summary"]
        return s["global_row"], s["global_col"]
    from workbench.lib import paths as P

    r0, c0, w = P.detector().CROP
    return r0 + w / 2, c0 + w / 2


def viewer_recon(cfg, body):
    v = viewer()
    b = int(body.get("binning", cfg["binning"]))
    idx = list(range(len(v.items))) if body.get("all") else [int(body["i"])]
    if not idx:
        raise ValueError("no run loaded")
    c = viewer_centre(cfg, body, idx[0])
    pats, oks = zip(*[v.crop(i, viewer_centre(cfg, body, i), b) for i in idx])
    dev = CM.device(cfg)
    outs, views = [], []
    for j in range(0, len(idx), 16):
        r = CM.reconstruct(np.stack(pats[j : j + 16]), np.stack(oks[j : j + 16]), dev, cfg)
        outs.append(r["out"])
        views.append(r["view"])
    o, vw = np.concatenate(outs), np.concatenate(views)
    qa = [CM.quality(o[j : j + 1], pats[j], oks[j], None, dev)[0] for j in range(len(idx))]
    return {"shots": idx, "view": [b64f(x) for x in vw], "quality": qa, "centre": c, "binning": b}


# ---------- the assistant (Qwen3.5-9B) -----------------------------------------------------------------------------
ACTIONS = {
    "set_config": 'set a configuration value: {"key": ..., "value": ...}; the keys (label; the defaults in the '
    "guide's Settings): " + "; ".join(f"{k} ({lb})" for k, lb, *_ in SCHEMA),
    "run_step": 'start a pipeline step: {"step": one of %s; for s7b_group_cases optionally "case": "<fluence>,<delay>" '
    '(one case; none: all cases); for s3b_cache_runs "runs": "<series>:<run>,..."}'
    % {k: STEP_TITLES.get(k, k) for k in STEPS},
    "run_needed": 'run the steps that need to run, in order (as the Steps button "Run the needed steps"): {} for all, '
    'or {"up_to": step id} for one step and the steps it needs',
    "stop_job": 'stop a running job: {"id": job id}',
    "keep_groups": 'keep these groups of the current grouping (Groups tab): {"groups": [ids]}',
    "exclude_groups": 'exclude these groups of the current grouping (Groups tab): {"groups": [ids]}',
    "reset_selection": "back to the default exclusion: {}",
    "label_hits": 'label hits: {"hits": ["series|run|shot", ...], "label": 1 (single), 0 (multiple) or -1 (non-hit: a background for step 5)} (clearing a label is not an action)',
    "show_group": 'open a group in the Hits tab: {"group": id}',
    "refine_hits": 'queue hits for refinement: {"hits": ["series|run|shot", ...]}',
    "view_run": 'open runs in the run viewer: {"runs": [{"series": "...", "run": number}, ...]}',
}
GUIDE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "assistant_guide.md"
)  # the guidance prompt
SYSTEM = (
    "%s\n\n## Actions you may propose\n%s\n\n"
    'Answer only with JSON: {"reply": "...", "actions": [{"type": "...", ...}]} (the reply formatted for reading, line '
    "breaks as \\n: short paragraphs; '- ' bullets for several points; a compact Markdown table, a header row and a "
    "'|---|' row, when comparing several items; about data, the general trend rather than each noisy point). When the user asks the program to do something that an action does, put that action into "
    '"actions" (several if asked; the user applies each one) and say in the reply what it does; leave "actions" '
    'empty ([]) only for questions. Each action is one object: "type" (an action name above) with its parameters '
    'beside it, e.g. {"type": "set_config", "key": "binning", "value": 3} or {"type": "run_step", "step": '
    '"s5_hits"}.\n\nAbove all: use only the facts given (Current state, this guide, the user, the attached subject) '
    "and never invent any; propose actions, never say that something runs or ran; name settings by their labels and "
    "steps by number and title; answer in the user's language."
)
VLM: dict = {}


def unload_vlm():
    import gc

    import torch

    # not in the middle of a load, nor of a generation (it would keep the model alive)
    with (
        VLM_LOCK,
        CM.GPU_LOCK,
    ):
        srv = VLM.get("server")
        VLM.clear()
        stop_server(srv)  # the vLLM engine's process
        gc.collect()
        torch.cuda.empty_cache()


VLM_STATE = {
    "loading": False,
    "freeing": False,
}  # the assistant tile shows whether the VLM is loaded or loading
VLM_CANCEL = threading.Event()  # Stop (and Unload) end the VLM's generation at its next token
VLM_USERS = {"n": 0}  # the running tasks that use the VLM (start_task(vlm=True))
VLM_COND = threading.Condition()


def release_vlm(wait: bool = False):
    """Unload: the running generation stops at its next token, the
    model is dropped at once (the tile shows "freeing"), and its GPU memory is freed once the tasks that used it have
    ended (a stopped generation still finishes reading its prompt). ``wait``: return only then (the GPU steps)."""
    import gc

    import torch

    VLM_CANCEL.set()
    srv = None
    # a running load is not waited for: it drops its model itself (_vlm)
    if VLM_LOCK.acquire(blocking=False):
        try:
            srv = VLM.get("server")
            VLM.clear()
        finally:
            VLM_LOCK.release()
    VLM_STATE["freeing"] = True

    def free():
        with VLM_COND:
            VLM_COND.wait_for(lambda: VLM_USERS["n"] == 0, timeout=1800)
        stop_server(srv)  # the vLLM engine's process (its requests aborted by Stop)
        if not VLM:  # not loaded again meanwhile
            gc.collect()
            torch.cuda.empty_cache()
        VLM_STATE["freeing"] = False

    if wait:
        free()
    else:
        threading.Thread(target=free, daemon=True).start()


def vlm_stopper():
    """A generate() stopping criterion that ends the generation once Stop (or Unload) was pressed."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            return VLM_CANCEL.is_set()

    return StoppingCriteriaList([_Stop()])


def vlm_check():
    """Raises when Stop was pressed (the task ends; nothing is kept)."""
    if VLM_CANCEL.is_set():
        raise RuntimeError("stopped")


def vlm_status(cfg=None) -> dict:
    """{"available", "reason", "loaded", "loading", "device", ...} of the assistant's VLM (the GPU steps unload it: the
    tile follows); "available" False with the "reason" when no VLM is configured or installed."""
    why = vlm_unavailable(cfg if cfg is not None else load_project()["config"])
    return {"available": why is None, "reason": why, "loaded": bool(VLM.get("model") is not None or VLM.get("server") is not None), "loading": bool(VLM_STATE["loading"]),
            "freeing": bool(VLM_STATE.get("freeing")), "busy": ASSIST.get("task") is not None and (TASKS.get(ASSIST["task"]) or {}).get("status") == "running",
            "device": VLM.get("in_dev"), "precision": (VLM.get("want") or (None, None))[1], "engine": VLM.get("engine")}  # fmt: skip


GREETING = (
    "You are the assistant of CDI Workbench and were just loaded. Write a short welcome in plain text (no JSON, no "
    "headings, at most about 110 words), in this order: one sentence on what you are (a local vision-language model "
    "helping with this program and its single-particle CDI data); one sentence asking the user to tell you the "
    "experiment's parameters, for answers of higher quality (e.g. sizes in nm): the photon energy, the sample-to-detector "
    "distance, the detector pixel size, the binning, the sample and the pump; then three or four example requests, each on "
    "its own line starting with '- ', drawn from: questions on the program, its steps or the physics; 'show it' a group, the "
    "hit shown in Hits or a delay-tree panel and ask about it; 'Write comment' on a delay-tree panel; 'Name groups'. "
    "End with one sentence that proposed actions run only when the user clicks Apply. Put each part on its own line "
    "(a line break after each sentence and before every '- ' example)."
)


def vlm_load(cfg, progress=None) -> dict:
    """Loads the VLM (the tile's Load) and writes its greeting: a short introduction, the experiment's
    parameters it would like, and examples of use."""
    VLM_STATE["loading"] = True
    try:
        progress and progress("loading Qwen3.5-9B")
        vlm(cfg)
    finally:
        VLM_STATE["loading"] = False
    progress and progress("writing its greeting")
    txt = vlm_generate(cfg, GREETING, f"The configured processing: {cfg.get('processing') or 'main'}. Write the welcome now.",
                       max_new_tokens=400)  # fmt: skip
    assist_add("assistant", "greeting", txt)
    return {"text": txt, **vlm_status()}


# ---------- the assistant's conversation, kept on the server: every message and result in STATE/assistant.json; one assistant task at a time
ASSIST_FILE = os.path.join(STATE, "assistant.json")
ASSIST_MAX = 400  # the entries kept
ASSIST: dict = {"task": None}
ASSIST_LOCK = threading.Lock()


def assist_log() -> list:
    try:
        return json.load(open(ASSIST_FILE)).get("log", [])
    except Exception:  # noqa: BLE001  (none yet)
        return []


def _assist_write(log):
    tmp = ASSIST_FILE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"log": log[-ASSIST_MAX:]}, fh, indent=1)
    os.replace(tmp, ASSIST_FILE)


def assist_add(role, kind, text, **data) -> dict:
    """One entry: role user / assistant / system; kind chat / comment / names / greeting / note; data: what the page
    shows with it (actions, the names, the thinking) and what was applied."""
    with ASSIST_LOCK:
        log = assist_log()
        e = {"id": (log[-1]["id"] + 1) if log else 1, "role": role, "kind": kind, "text": str(text),
             "time": time.strftime("%Y-%m-%d %H:%M:%S"), "data": data}  # fmt: skip
        log.append(e)
        _assist_write(log)
    return e


def assist_mark(eid, k, result):
    """An entry's action k (None: its one action) applied."""
    with ASSIST_LOCK:
        log = assist_log()
        for e in log:
            if e["id"] == eid:
                e["data"].setdefault("applied", {})[str(k)] = result
        _assist_write(log)


def assist_history() -> list:
    """The conversation as the VLM sees it (your messages and its answers; its own JSON for the chat)."""
    return [
        {"role": e["role"], "text": e["data"].get("raw") or e["text"]}
        for e in assist_log()
        if e["role"] in ("user", "assistant")
    ]


def assist_busy() -> bool:
    return (
        ASSIST.get("task") is not None
        and (TASKS.get(ASSIST["task"]) or {}).get("status") == "running"
    )


def assist_start(kind, fn, arg, body, user_text) -> str:
    """An assistant task (the chat, a comment, the names): your message logged, the conversation so far given to
    it, the answer (or "stopped" / the error) logged by it; one at a time."""
    if assist_busy():
        raise ValueError("the assistant is busy: wait for it, or press Stop")
    vlm_require(load_project()["config"])
    # or the vLLM engine's server
    if not (VLM.get("model") is not None or VLM.get("server") is not None):
        raise ValueError("load the assistant first (Pipeline tab › Assistant › Load)")
    hist = assist_history()
    assist_add("user", kind, user_text)
    body = {**body, "history": hist}
    VLM_CANCEL.clear()  # a Stop from now on ends this task

    def run(progress=None):
        try:
            return fn(arg, body, progress=progress)
        except Exception as e:  # noqa: BLE001
            assist_add(
                "system",
                "note",
                "stopped" if "stopped" in str(e) else f"failed: {type(e).__name__}: {e}",
            )
            raise

    ASSIST["task"] = start_task(kind, run, progress=True, vlm=True)
    return ASSIST["task"]


def assist_chat(p, body, progress=None) -> dict:
    """A question to the assistant, with its subject (a group, all groups, a hit, a delay-tree panel)."""
    cfg = p["config"]
    subj = body.get("subject")
    progress and progress("looking at the subject" if subj else "reading")
    img, stxt = subject_context(cfg, subj) if subj else (None, "")
    sc = experiment_scale(
        cfg, user_texts(body["history"], body["message"])
    )  # the program's arithmetic
    stxt = (stxt + "\n\n" if stxt else "") + sc if sc else stxt
    progress and progress("thinking" if body.get("thinking") else "writing")
    r = chat(p, body["message"], body["history"], img, thinking=bool(body.get("thinking")), effort=body.get("effort") or "low",
             subject_text=stxt)  # fmt: skip
    assist_add("assistant", "chat", r["reply"], raw=r["raw"], actions=r["actions"], think=r.get("think"), thinking=r.get("thinking"),
               thinking_tokens=r.get("thinking_tokens"), thinking_seconds=r.get("thinking_seconds"), budget_reached=r.get("budget_reached"))  # fmt: skip
    return {k: r.get(k) for k in ("reply", "actions", "seconds")}


def vlm_path(cfg) -> str:
    """The VLM weights directory: the configuration's ``vlm_path``, else $CDI_WORKBENCH_VLM ("" if neither is set)."""
    p = str(cfg.get("vlm_path") or os.environ.get("CDI_WORKBENCH_VLM") or "")
    return os.path.abspath(os.path.expanduser(p)) if p else ""


def encoder_path(cfg) -> str:
    """The vision encoder directory of step 6: ``encoder_path``, else $CDI_WORKBENCH_ENCODER, else the VLM weights
    directory ("" if none is set)."""
    p = str(cfg.get("encoder_path") or os.environ.get("CDI_WORKBENCH_ENCODER") or "")
    return os.path.abspath(os.path.expanduser(p)) if p else vlm_path(cfg)


def vllm_python(cfg) -> str:
    """The Python executable of a vLLM environment: ``vllm_python``, else $CDI_WORKBENCH_VLLM_PYTHON ("": none)."""
    p = str(cfg.get("vllm_python") or os.environ.get("CDI_WORKBENCH_VLLM_PYTHON") or "")
    return os.path.expanduser(p) if p else ""


def _has_transformers() -> bool:
    import importlib.util

    return importlib.util.find_spec("transformers") is not None


def vlm_unavailable(cfg) -> str | None:
    """Why the assistant (the VLM) cannot run here, or None: no weights directory configured, weights missing, or no
    engine (neither transformers in this environment nor a vLLM Python)."""
    p = vlm_path(cfg)
    if not p:
        return ("VLM not configured: set 'VLM weights directory' (Configuration: Models) or CDI_WORKBENCH_VLM to a local "
                "Qwen3.5-9B checkpoint; the rest of the GUI works without it")  # fmt: skip
    if not os.path.isfile(os.path.join(p, "config.json")):
        return f"VLM not configured: no model (config.json) in the VLM weights directory {p}"
    if not _has_transformers():
        return ("VLM not configured: the transformers package is not installed (pip install -e .[vlm]); it is also "
                "needed for the vLLM engine's prompts")  # fmt: skip
    return None


def vlm_require(cfg) -> None:
    """ValueError with the reason when the VLM is not available (the endpoints of the assistant answer 400 with it)."""
    why = vlm_unavailable(cfg)
    if why:
        raise ValueError(why)


def vlm(cfg):
    """The VLM (Qwen3.5-9B), loaded once (one load at a time; loaded again when the device, the precision or the
    steps' GPUs change, these only where it may spread over them: FP32)."""
    with VLM_LOCK:
        return _vlm(cfg)


def _vlm(cfg):
    vlm_require(cfg)
    dev = CM.device(cfg)
    prec = str(cfg.get("vlm_precision") or "auto")
    first = int(dev.split(":")[1])
    eng = vlm_engine_of(cfg, first)
    repo = vlm_path(cfg)
    # the other GPUs matter only where the model may spread over them (FP32)
    spread = eng == "transformers" and (
        prec == "fp32" or (prec == "auto" and not CM.native_bf16(first))
    )
    want = (dev, prec, eng, repo, str(gpu_list(cfg)) if spread else "")
    stale = VLM.get("want") != want or (eng == "vllm" and VLM and (not set(VLM.get("gpus") or []) <= set(gpu_list(cfg))
                                                                    or VLM["server"].poll() is not None))  # fmt: skip
    if stale:
        vlm_check()  # after Stop or Unload, never loaded again by a task still running (Load clears the flag)
        if VLM:
            unload_vlm()  # a model of other settings: its GPU memory freed first
        if eng == "vllm":
            _vlm_vllm(cfg, physical_gpu(dev), prec, want)
            return VLM["proc"], None, VLM["in_dev"]
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # BF16 on native-BF16 GPUs, else FP32 over the selected GPUs (the first one first) if they have the free memory,
        # else FP16 (a test precision); the configured "vlm_precision" may force one. Only the selected GPUs: the
        # others only where it may spread (otherwise not even a CUDA context on them; a GPU this server cannot see is
        # skipped)
        steps = []
        for g in gpu_list(cfg) if spread else []:
            try:
                steps.append(CM.visible_index(g))
            except ValueError:
                pass
        devs = [first] + [i for i in steps if i != first]
        for i in devs:
            torch.zeros(1, device=f"cuda:{i}")
        from workbench.lib.gpu import vlm_plan

        plan = vlm_plan(prec, devs)
        model = AutoModelForImageTextToText.from_pretrained(
            repo, dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[plan["prec"]],
            device_map=plan["device_map"], max_memory=plan["max_memory"]).eval()  # fmt: skip
        # Unload (or Stop) during the load: the model dropped, its memory freed by
        if VLM_CANCEL.is_set():
            del model  # release_vlm once this task has ended
            raise RuntimeError("stopped")
        VLM.update(proc=AutoProcessor.from_pretrained(repo), model=model, engine="transformers",
                   gpus=sorted({physical_gpu(d_) for d_ in {str(p_.device) for p_ in model.parameters() if p_.device.type == "cuda"}}))  # fmt: skip
        dev = str(next(model.parameters()).device)
        VLM["in_dev"], VLM["want"] = dev, want
    return VLM["proc"], VLM.get("model"), VLM.get("in_dev", dev)


# ---------- the VLM on vLLM: a server process of its own (workbench/vlm_server.py in the configured vLLM Python) ------
VLLM_GB = 30.0  # its memory on one GPU: the BF16 weights (~19 GB), the KV cache and the CUDA graphs
VLLM_MAX_LEN = 32768  # the context (tokens): the guidance prompt, the state, the conversation window, an image, the answer


def vllm_env() -> dict:
    """The vLLM server's environment: offline, no usage statistics, every cache under <state>/vllm_cache."""
    c = os.path.join(STATE, "vllm_cache")
    return {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "VLLM_DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "XDG_CACHE_HOME": c,
            "XDG_CONFIG_HOME": f"{c}/config", "VLLM_CACHE_ROOT": f"{c}/vllm", "VLLM_CONFIG_ROOT": f"{c}/config/vllm",
            "HF_HOME": f"{c}/hf", "TRITON_CACHE_DIR": f"{c}/triton", "TORCHINDUCTOR_CACHE_DIR": f"{c}/inductor",
            "FLASHINFER_WORKSPACE_BASE": c, "CUDA_CACHE_PATH": f"{c}/nv", "TORCH_EXTENSIONS_DIR": f"{c}/torch_extensions",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "VLLM_USE_FLASHINFER_SAMPLER": "0"}  # fmt: skip
    # the sampler in PyTorch: FlashInfer's is compiled on first use (minutes); greedy answers never sample


def vllm_installed(py: str) -> bool:
    """Whether ``py`` is a Python with vLLM installed (its environment's site-packages)."""
    if not py or not os.path.isfile(py):
        return False
    env = os.path.dirname(os.path.dirname(os.path.abspath(py)))
    return bool(
        glob.glob(os.path.join(env, "lib", "python3*", "site-packages", "vllm", "__init__.py"))
    )


def vlm_engine_of(cfg, first: int) -> str:
    """The VLM engine (Resources): vllm / transformers; auto: vllm when the configured vLLM Python has vLLM and the first
    GPU has native BF16 with the precision auto or BF16, else transformers (FP32 or FP16 on older GPUs)."""
    e = str(cfg.get("vlm_engine") or "auto")
    prec = str(cfg.get("vlm_precision") or "auto")
    has = vllm_installed(vllm_python(cfg))
    if e == "auto":
        return (
            "vllm" if has and prec in ("auto", "bf16") and CM.native_bf16(first) else "transformers"
        )
    if e == "vllm":
        if not has:
            raise RuntimeError("the vLLM engine is not available: set 'vLLM Python' (Configuration: Models) to the Python "
                               "of an environment with vLLM, or choose the transformers engine (Resources)")  # fmt: skip
        if prec not in ("auto", "bf16") or not CM.native_bf16(first):
            raise RuntimeError("the vLLM engine runs the VLM in BF16 on a GPU with native BF16: choose the transformers engine for "
                               f"{'this precision' if prec not in ('auto', 'bf16') else 'this GPU'} (Resources)")  # fmt: skip
    return e


def _vlm_vllm(cfg, g0: int, prec, want):
    """Start the vLLM server: on the first GPU (one GPU unless more memory is needed), on the first two (tensor
    parallel) when the first lacks the free memory; waits for it (Stop / Unload end the start)."""
    import socket
    import urllib.request

    from transformers import AutoProcessor

    repo, py = vlm_path(cfg), vllm_python(cfg)
    sel = gpu_list(cfg)
    gs = {g["index"]: g for g in gpu_status()}
    free = lambda g: (gs[g]["mem_total"] - gs[g]["mem_used"]) / 1024  # noqa: E731  (GB)
    total = lambda g: gs[g]["mem_total"] / 1024  # noqa: E731
    two = [g0] + [g for g in sel if g != g0][:1]
    # force two GPUs (tensor parallel)
    if os.environ.get("CDI_WORKBENCH_VLLM_TP") == "2" and len(two) == 2:
        gpus, tp, mem = two, 2, max((VLLM_GB / 2 + 3) / total(g) for g in two)
    elif g0 in gs and free(g0) >= VLLM_GB + 1:
        gpus, tp, mem = [g0], 1, VLLM_GB / total(g0)
    elif len(two) == 2 and all(g in gs and free(g) >= VLLM_GB / 2 + 4 for g in two):
        gpus, tp, mem = two, 2, max((VLLM_GB / 2 + 3) / total(g) for g in two)
    else:
        raise RuntimeError(f"not enough free GPU memory for the VLM (vLLM): {free(g0) if g0 in gs else 0:.0f} GB free on GPU {g0}, "
                           f"~{VLLM_GB:.0f} GB needed (or ~{VLLM_GB / 2 + 3:.0f} GB on each of the first two selected GPUs)")  # fmt: skip
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    os.makedirs(LOGS, exist_ok=True)
    log = f"{LOGS}/vlm_server_{time.strftime('%Y%m%d_%H%M%S')}.log"
    env = {
        **os.environ,
        **vllm_env(),
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
        "PATH": os.path.dirname(py) + os.pathsep + os.environ.get("PATH", ""),
    }  # its tools (ninja) for any JIT build
    env.pop("PYTHONPATH", None)
    srv = subprocess.Popen([py, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vlm_server.py"),
                            "--model", repo, "--port", str(port), "--tp", str(tp), "--mem", f"{min(mem, 0.95):.3f}",
                            "--max-len", str(VLLM_MAX_LEN), "--dtype", "bfloat16"],
                           cwd=STATE, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
    t0 = time.time()
    while True:
        if VLM_CANCEL.is_set() or srv.poll() is not None or time.time() - t0 > 1200:
            stop_server(srv)
            if VLM_CANCEL.is_set():
                raise RuntimeError("stopped")
            raise RuntimeError(f"the vLLM server {'did not start in 20 min' if srv.returncode is None else 'ended'}: "
                               f"{tail_text(log, 600)} (log: {log})")  # fmt: skip
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)).get(
                "ok"
            ):
                break
        except Exception:  # noqa: BLE001
            time.sleep(1)
    VLM.update(engine="vllm", proc=AutoProcessor.from_pretrained(repo), server=srv, port=port, gpus=gpus, tp=tp,
               log=log, dtype="bf16", want=want, in_dev=f"vLLM on GPU {', '.join(map(str, gpus))}")  # fmt: skip


def stop_server(srv):
    """Ends the vLLM server's process group (its GPU memory is freed with it)."""
    if srv is None or srv.poll() is not None:
        return
    try:
        os.killpg(srv.pid, signal.SIGTERM)
        srv.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(srv.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


_VCALL = [0]


def vllm_generate(reqs: list[dict]) -> list[dict]:
    """Generations on the vLLM server: requests {"prompt" (the chat template's text), "images" (PIL), "max_tokens",
    "temperature" (0: greedy), "top_p", "top_k", "stop"} -> [{"text", "n_tokens", ...}]; Stop / Unload abort them."""
    import urllib.request

    srv, port = VLM.get("server"), VLM.get("port")
    if srv is None or srv.poll() is not None:
        raise RuntimeError("the VLM (vLLM) is not running: Load it again")
    _VCALL[0] += 1
    cid = f"{os.getpid()}-{_VCALL[0]}"

    def png(im):
        b = io.BytesIO()
        im.save(b, format="PNG")
        return base64.b64encode(b.getvalue()).decode()

    body = {"id": cid, "requests": [{**{k: v for k, v in r.items() if k != "images"}, "images": [png(x) for x in r.get("images") or []]}
                                    for r in reqs]}  # fmt: skip
    res: dict = {}

    def call():
        try:
            rq = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(body).encode(),
                                        headers={"Content-Type": "application/json"})  # fmt: skip
            res["r"] = json.load(urllib.request.urlopen(rq, timeout=3600))
        except Exception as e:  # noqa: BLE001
            res["e"] = e

    th = threading.Thread(target=call, daemon=True)
    th.start()
    while th.is_alive():
        th.join(0.2)
        if VLM_CANCEL.is_set():
            try:
                urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/abort", data=json.dumps({"id": cid}).encode(),
                                                              headers={"Content-Type": "application/json"}), timeout=5)  # fmt: skip
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError("stopped")
    if "e" in res:
        raise RuntimeError(f"the VLM (vLLM) did not answer: {res['e']}")
    if res["r"].get("error"):
        raise RuntimeError(
            "stopped" if res["r"]["error"] == "aborted" else f"the VLM (vLLM): {res['r']['error']}"
        )
    return res["r"]["outputs"]


VLM_MAX_TOKENS = 4096  # the cap only; generation ends at the end token, so a high cap costs nothing on a normal answer


def vlm_generate(cfg, system, text, image=None, max_new_tokens=VLM_MAX_TOKENS):
    """One answer of the VLM (greedy, thinking off) to a system text, a user text and an optional PNG image."""
    import torch
    from PIL import Image

    proc, model, dev = vlm(cfg)
    content = [{"type": "text", "text": text}]
    if image is not None:
        content = [
            {"type": "image", "image": Image.open(io.BytesIO(image)).convert("RGB")}
        ] + content
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": content},
    ]
    if VLM.get("engine") == "vllm":  # the same template text and image on the vLLM server
        tx = proc.apply_chat_template(
            msgs, enable_thinking=False, tokenize=False, add_generation_prompt=True
        )
        im = [c["image"] for c in content if c["type"] == "image"]
        txt = vllm_generate([{"prompt": tx, "images": im, "max_tokens": max_new_tokens}])[0]["text"]
        vlm_check()
        return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    with CM.GPU_LOCK:
        inp = proc.apply_chat_template(msgs, enable_thinking=False, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to(dev)  # fmt: skip
        with torch.no_grad():
            o = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                stopping_criteria=vlm_stopper(),
            )
    vlm_check()
    txt = proc.tokenizer.decode(o[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
    return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()


def node_sig(fl: str, cls: str, n: dict) -> str:
    """A delay-tree node's identity: fluence, class, delay and its members (a rebuilt tree keeps a user's choice of
    representative only for a node with the same members)."""
    import hashlib

    mem = ";".join(sorted("|".join(m) for m in n["members"]))
    return hashlib.sha1(f"{fl}/{cls}/{n['delay']}/{mem}".encode()).hexdigest()[:16]


def tree_reps(cfg) -> dict:
    """{node signature: "series|run|shot"} of the representatives chosen in the Delay tree tab for this processing."""
    f = f"{STATE}/tree_reps.json"
    return (json.load(open(f)) if os.path.exists(f) else {}).get(
        cfg.get("processing") or "main", {}
    )


def set_tree_rep(cfg, sig: str, key):
    with REPS_LOCK:
        _set_tree_rep(cfg, sig, key)


def _set_tree_rep(cfg, sig: str, key, moves: dict | None = None):
    """Set (key None: remove) a representative; ``moves`` {old sig: new sig}: choices moved (a node's choice to its
    display sub-group)."""
    f = f"{STATE}/tree_reps.json"
    allr = json.load(open(f)) if os.path.exists(f) else {}
    mine = allr.setdefault(cfg.get("processing") or "main", {})
    for o, n_ in (moves or {}).items():
        if o in mine:
            mine.setdefault(n_, mine[o])
            del mine[o]
    if sig and key:
        mine[sig] = key
    elif sig:
        mine.pop(sig, None)
    os.makedirs(STATE, exist_ok=True)
    with open(f + ".tmp", "w") as fh:
        json.dump(allr, fh, indent=1)
    os.replace(f + ".tmp", f)


def shown_rq(cfg, d, key, finals, st) -> float:
    """The fitted <RF>q of a hit's shown image: its chosen refinement trial's, else step 6's (inf if unknown)."""
    k = "|".join(key)
    if k in finals:
        t = next((x for x in st.trials(k) if x["n"] == finals[k]), None)
        if t is not None and t.get("rq") is not None:
            return float(t["rq"])
    v = float(d["q"][d["pos"][tuple(key)]]["rq_fit"]) if tuple(key) in d["pos"] else float("nan")
    return v if np.isfinite(v) else float("inf")


POLY_TEXT = {3: "triangles", 4: "squares"}


def cname(c: str) -> str:
    """A tree class as shown."""
    return "isotropic" if c == "round" else c


def cshort(c: str) -> str:
    return "isotropic" if c == "round" else c.split(" (")[0]


def cword(w: str, ft: dict | None = None) -> str:
    if ft and w == "to elongated":
        return f"to {ft['rest']}"
    return w or ""


def poly_orders(pg: dict) -> list[dict]:
    """The found polygon orders [{k, cut, how}]."""
    pg = pg or {}
    return pg.get("orders") or (
        [{"k": pg["order"], "cut": pg.get("cut"), "how": pg.get("how")}] if pg.get("order") else []
    )


def poly_text(pg: dict) -> str:
    """The found orders in words, e.g. "triangles (order 3: |s3| >= 0.104, minority) and squares (...)"."""
    return " and ".join(f"{POLY_TEXT.get(o['k'], 'polygons')} (order {o['k']}: |s{o['k']}| >= {o['cut']}"
                        + (f", {o['how']}" if o.get("how") else "") + ")" for o in poly_orders(pg))  # fmt: skip


def family_texts(v: dict) -> dict:
    """Wording by the major family: what the non-isotropic particles are, what isotropic singles of a
    non-parent class can be, what "the rest" is called, the transport rule."""
    ks = [o["k"] for o in poly_orders(v.get("polygon"))]
    if ks and v.get("major_family") == "polygon":
        nm = " and ".join(POLY_TEXT.get(k, "polygons") for k in ks)
        return {"major": nm, "iso_eg": f"failed syntheses or {nm} that rounded off", "rest": "the other classes",
                "iso": (v["classes"].get("round") or {}).get("about") or "isotropic singles",
                "rule": f"no transport between sectors of the same kind (a particle keeps its in-plane angle), only to and from "
                        f"isotropic and between regular and stretched {nm}" + (" of the same order" if len(ks) > 1 else "")}  # fmt: skip
    ra = (v.get("orientation") or {}).get("round_aspect")
    return {
        "major": "elongated particles",
        "iso_eg": "rods seen along their axis, or rods that became isotropic",
        "rest": "elongated",
        "iso": f"isotropic singles (aspect < {ra}: no defined axis; spherical particles, regular polygons, or rods seen along their axis)",
        "rule": "no transport between orientation sectors (a particle keeps its in-plane angle), only to and from isotropic",
    }


def fmt_ci(r: dict) -> str:
    """The 95 % interval of the isotropic share's change (signed, %), or that of |change| (``changed_ci``)."""
    lo, hi = r.get("change_ci") or r.get("changed_ci") or (float("nan"),) * 2
    return f"{100 * lo:+.0f} to {100 * hi:+.0f} %" if np.isfinite(lo) and np.isfinite(hi) else "–"


def tree_tiles(v: dict) -> list:
    """The tiles of a fluence's tree: one per orientation class (with the isotropic lane), else the isotropic class;
    with a polygon order the major family's classes (the step's "tiles")."""
    t = [c for c in v.get("tiles") or [] if c in v["classes"]]
    return t or [c for c in v["classes"] if c != "round"] or ["round"]  # as app.js treeTileClasses


def isotropic_info(v: dict) -> dict:
    """The isotropic share before the pump (the baseline of >= 10 singles, else all singles) and whether the
    isotropic class is the parent class (>= 50 %, or the only class; its colour, its paragraph)."""
    b0 = (v.get("population") or {}).get("baseline") or {}
    if b0.get("n", 0) >= 10:  # also with no isotropic class (share 0)
        sh = float(((b0.get("shares") or {}).get("round") or {}).get("share", 0.0))
        of = f"of the {b0['n']} baseline singles"
    else:
        tot = sum(n["n"] for c in v["classes"].values() for n in c["nodes"])
        sh, of = (
            sum(n["n"] for n in v["classes"].get("round", {}).get("nodes", [])) / max(tot, 1),
            "of all singles",
        )
    return {
        "share": sh,
        "of": of,
        "parent": "round" in v["classes"] and (sh >= 0.5 or len(v["classes"]) == 1),
    }


def tree_with_reps(cfg, tj: dict, d=None) -> dict:
    """Each node gets its signature, its members ordered by the fitted <RF>q of their shown images (members_rq), the
    binning of the refined finals among them, and its representative ("rep": the chosen image if it is still a member,
    else the medoid, a round node also one per orientation tile, "rep_in"); per fluence a signature of the
    representatives (a VLM comment is for the images it saw). One image per node."""
    import hashlib

    reps = tree_reps(cfg)
    moves = {}  # a choice made for a former display sub-group: moved to its node

    def pick(sig_, members, default):
        k = reps.get(sig_)
        return (
            (k.split("|"), k.split("|") != default)
            if k and k.split("|") in members
            else (default, False)
        )

    d = d or need_data(cfg)
    st = refine_store(cfg)
    finals = st.finals()
    # one image per node; a tree built earlier loses its sub-groups
    for v in tj.get("fluences", {}).values():
        for c in v.get("classes", {}).values():
            for n in c.get("nodes", []):
                n.pop("sub", None)
    for fl, v in tj.get("fluences", {}).items():
        per_tile, shown_tiles = collections.defaultdict(list), tree_tiles(v)
        v["isotropic"] = isotropic_info(v)
        for cls, x in v["classes"].items():
            for n in x["nodes"]:
                n["sig"] = node_sig(fl, cls, n)
                rq = [shown_rq(cfg, d, m, finals, st) for m in n["members"]]
                o = np.argsort(
                    rq, kind="stable"
                )  # the members by the fitted <RF>q of their shown image, lowest first
                n["members"], n["members_rq"] = (
                    [n["members"][j] for j in o],
                    [None if not np.isfinite(rq[j]) else rq[j] for j in o],
                )
                n["members_bin"] = [
                    trial_binning(cfg, "|".join(m), finals["|".join(m)])
                    if "|".join(m) in finals
                    else None
                    for m in n["members"]
                ]  # a refined final's own binning
                tiles = [None] + (
                    [oc for oc in v["classes"] if oc != "round"] if cls == "round" else []
                )
                at = lambda sig_, tc: sig_ + (f"@{tc}" if tc else "")  # noqa: E731  (a round node's image per tile)
                for ok_ in [
                    k_ for k_ in reps if k_.startswith(n["sig"] + "#")
                ]:  # a choice made for a former
                    _, _, tc_ = ok_.partition(
                        "@"
                    )  # display sub-group -> the node, if the image is still its member
                    new = at(n["sig"], tc_ or None)
                    if reps[ok_].split("|") in n["members"] and new not in reps:
                        moves[ok_] = new
                        reps[new] = reps[ok_]
                n["rep"], n["rep_chosen"] = pick(
                    n["sig"], n["members"], n["medoid"]
                )  # the medoid by default
                # a round node is shown in every orientation tile, with its own image there
                if cls == "round":
                    n["rep_in"], n["rep_in_chosen"] = {}, {}
                    for oc in tiles[1:]:
                        n["rep_in"][oc], n["rep_in_chosen"][oc] = pick(
                            f"{n['sig']}@{oc}", n["members"], n["medoid"]
                        )
                # what each tile shows
                for tc in shown_tiles if cls == "round" else [cls] if cls in shown_tiles else []:
                    r = n["rep_in"][tc] if cls == "round" and tc != "round" else n["rep"]
                    per_tile[tc].append(f"{n['sig']}={'|'.join(r)}:{finals.get('|'.join(r))}")
        v["reps_sig_tiles"] = {
            tc: hashlib.sha1(";".join(sorted(x)).encode()).hexdigest()[:12]
            for tc, x in per_tile.items()
        }
    if moves:
        with REPS_LOCK:
            _set_tree_rep(cfg, None, None, moves)
    return tj


TREE_IMAGE_MAX_PX = 1.4e6  # the VLM's tree image at most (its vision tokens grow with the pixels)
ISO_RGB = (
    15,
    118,
    110,
)  # the isotropic class when it is the parent class (app.js ISO_COL; else grey, TCOL[0])
TREE_RGB = [
    (148, 163, 184),
    (37, 99, 235),
    (22, 163, 74),
    (217, 119, 6),
    (147, 51, 234),
    (220, 38, 38),
    (8, 145, 178),
    (190, 24, 93),
    (77, 124, 15),
    (161, 98, 7),
]  # app.js TCOL


@plotting
def tree_image(cfg, d, v, tiles=None) -> bytes:
    """The delay tree as the Delay tree tab draws it, a PNG: the given tiles (``tree_tiles``), each with its lanes
    (aspect-ratio bins, most elongated on top; one for a regular polygon class) and the isotropic lane below; per node
    its representative (the chosen image, else the medoid; an isotropic node: the one chosen for that tile), the border in the class's colour (isotropic grey, teal when it is the parent class); lines: the optimal transport between the tile's nodes at consecutive delays (as the tab: >= 20 % of the later
    node or >= 5 % of a delay's singles; width by the share of the singles), coloured by the earlier node's class."""
    from PIL import Image, ImageDraw, ImageFont

    dels, cls = v["delays"], list(v["classes"])
    bins = (v.get("aspect_bins") or {}).get("names") or ["all"]
    try:  # a Unicode font for ≥ and –
        font = ImageFont.truetype(
            "DejaVuSans.ttf", 11
        )  # found by Pillow on the system, else matplotlib's copy
    except OSError:
        try:
            import matplotlib

            font = ImageFont.truetype(
                os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), 11
            )
        except Exception:  # noqa: BLE001
            font = None
    tx = lambda xy, t, **k: dr.text(
        xy, t if font else t.replace("≥", ">=").replace("–", "-"), font=font, **k
    )  # noqa: E731
    tiles = tiles or tree_tiles(v)
    T, G, L, HD, TT, LB = (
        84,
        26,
        150,
        18,
        20,
        14,
    )  # node box, column gap, label column, delay header, tile title, count (px)
    S = T - 6  # an image
    CW = T + G
    iso_parent = (v.get("isotropic") or isotropic_info(v))["parent"]
    allc = (v.get("orientation") or {}).get("classes") or cls  # the full class list (app.js ccol)
    col = lambda c: (
        ISO_RGB if c == "round" and iso_parent else TREE_RGB[allc.index(c) % len(TREE_RGB)]
    )  # noqa: E731
    ra = (v.get("orientation") or {}).get("round_aspect")
    nodes = {(c, n["id"]): n for c in cls for n in v["classes"][c]["nodes"]}

    def lanes(tc):
        lb = v["classes"][tc].get("lanes") or [
            f"aspect {x}" for x in bins
        ]  # a regular polygon class has one lane
        ls = [(tc, b, lb[b]) for b in range(len(lb) - 1, -1, -1)] if tc != "round" else []
        ls += [("round", 0, f"isotropic (aspect < {ra})")] if "round" in cls else []
        return [(c, b, lab, T + LB + 6) for c, b, lab in ls]

    H = HD + sum(TT + sum(x[3] for x in lanes(tc)) + 10 for tc in tiles)
    img = Image.new("RGB", (L + CW * len(dels), H), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    for xi, dl in enumerate(dels):
        tx(
            (L + xi * CW + T // 2, 3),
            dl if isinstance(dl, str) else f"{dl:g}",
            fill=(0, 0, 0),
            anchor="mt" if font else None,
        )

    def paste(k, x, y):
        a = np.clip(
            tree_shown_image(cfg, d, tuple(k)), 0, None
        )  # as the tree uses it (processing's binning, min-cut)
        a = a / max(float(a.max()), 1e-12)
        img.paste(
            Image.fromarray((a * 255).astype(np.uint8))
            .resize((S, S), Image.BILINEAR)
            .convert("RGB"),
            (x, y),
        )

    y = HD
    for tc in tiles:
        dr.line([(0, y), (img.width, y)], fill=(100, 116, 139), width=1)
        tx(
            (4, y + 4),
            (tc.split(" (")[0] + " tile") if tc != "round" else "isotropic",
            fill=col(tc),
        )
        y += TT
        pos, y0 = {}, y
        for li, (c, b, lab, lh) in enumerate(lanes(tc)):
            tx((4, y0 + lh // 2 - 6), lab, fill=(71, 85, 105))
            if li:
                for x in range(0, img.width, 8):
                    dr.line([(x, y0 - 6), (x + 4, y0 - 6)], fill=(203, 213, 225))
            for n in v["classes"][c]["nodes"]:
                if (n.get("bin") or 0) == b and n["delay"] in dels:
                    pos[(c, n["id"])] = (L + dels.index(n["delay"]) * CW, y0 + (lh - T - LB) // 2)
            y0 += lh
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for l_ in sorted(v.get("links") or [], key=lambda l_: -l_["mass"]):
            a, z = tuple(l_["from"]), tuple(l_["to"])
            if a in pos and z in pos and (l_["share_in"] >= 0.2 or l_["mass"] >= 0.05):
                (x0, y0), (x1, y1) = pos[a], pos[z]
                xa, ya, yb = x0 + T, y0 + T / 2, y1 + T / 2
                pts = [((1 - t) ** 3 * xa + 3 * (1 - t) * t * (xa + x1) / 2 + t ** 3 * x1,  # control points (xm, ya), (xm, yb)
                        (1 - t) ** 3 * ya + 3 * (1 - t) ** 2 * t * ya + 3 * (1 - t) * t * t * yb + t ** 3 * yb)
                       for t in np.linspace(0, 1, 24)]  # fmt: skip
                od.line(
                    pts,
                    fill=(*col(a[0]), 120),
                    width=max(1, round(min(40.0, 1.5 + 60 * l_["mass"]))),
                    joint="curve",
                )
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
        dr = ImageDraw.Draw(img)
        inn = lambda o, c: (
            o.get("rep_in", {}).get(tc, o["medoid"]) if c == "round" and tc != "round" else o["rep"]
        )  # noqa: E731
        chs = lambda o, c: (
            o.get("rep_in_chosen", {}).get(tc)
            if c == "round" and tc != "round"
            else o.get("rep_chosen")
        )  # noqa: E731
        for (c, nid), (x0, y0) in pos.items():
            n = nodes[(c, nid)]
            paste(inn(n, c), x0 + 3, y0 + 3)
            dr.rectangle([x0, y0, x0 + T - 1, y0 + T - 1], outline=col(c), width=3)
            tx((x0 + T // 2, y0 + T + 1), f"n {n['n']}" + (" ★" if chs(n, c) else ""), fill=(40, 40, 40),
               anchor="mt" if font else None)  # fmt: skip
        y += sum(x[3] for x in lanes(tc)) + 10
    f = (TREE_IMAGE_MAX_PX / (img.width * img.height)) ** 0.5
    # the vision tokens grow with the pixels: a 3 MP tree ran out of memory on a 24 GB GPU
    if f < 1:
        img = img.resize((round(img.width * f), round(img.height * f)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def tree_guide() -> str:
    """The part of the assistant's guide a tree comment needs: its X-ray background and the Delay tree tab
    (the whole guide carried the assistant's action rules, which each comment prompt then had to override)."""
    g = open(GUIDE).read()
    bg = g[
        g.index("## Background: X-rays") : g.index("\n## ", g.index("## Background: X-rays") + 5)
    ].strip()
    i = g.index("\n- Delay tree:")
    j = g.find("\n- ", i + 3)
    return bg + "\n\n## The Delay tree tab\n" + g[i + 1 : j if j > 0 else None].strip()


def save_tree_comment(rd, fl, tc, txt, reps_sig, tree_time=None) -> dict:
    """One comment into comments.json {fluence (or FLU_KEY, INTACT_KEY): {"tiles": {tile: comment}}}, read-modify-write under the
    lock and written whole (the tab may read it meanwhile)."""
    cf = f"{rd}/comments.json"
    with REPS_LOCK:
        com = json.load(open(cf)) if os.path.exists(cf) else {}
        if "tiles" not in com.get(fl, {}):
            com[fl] = {"tiles": {}}  # a whole-tree comment (no tiles) is replaced
        com[fl]["tiles"][tc] = rec = {"text": txt, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": "Qwen3.5-9B",
                                      "tree_time": tree_time or os.path.getmtime(f"{rd}/tree.json"), "reps_sig": reps_sig}  # fmt: skip
        with open(cf + ".tmp", "w") as fh:
            json.dump(com, fh, indent=1)
        os.replace(cf + ".tmp", cf)
    return rec


FLU_KEY = "_fluences"  # the comment on the fluence dependence, in comments.json beside the fluences
INTACT_KEY = "_intact"  # the comment on the intact singles' shape and orientation (one per tree)


def fluence_rows(v: dict) -> list:
    """Per delay column of a fluence's tree the values compared across fluences: n, median aspect / area /
    |s_k| with their significance, the isotropic share and the minimum changed share with its noise level."""
    p = v.get("population") or {}
    out = []
    for r in p.get("by_delay") or []:
        sig = lambda x: bool(x.get("ks_significant")) and not x.get("few") and not r["in_baseline"]  # noqa: E731
        out.append({"delay": r["delay"], "n": r["n"], "baseline": r["in_baseline"],
                    "aspect": r.get("median_aspect"), "aspect_sig": sig(r), "aspect_ks": r.get("ks"),
                    "area": (r.get("size") or {}).get("median"), "area_sig": sig(r.get("size") or {}),
                    "sym": (r.get("symmetry") or {}).get("median"), "sym_sig": sig(r.get("symmetry") or {}),
                    "iso": (r["shares"].get("round") or {}).get("share"), "changed": r.get("changed"),
                    "changed_sig": bool(r.get("significant")) and not r["in_baseline"]})  # fmt: skip
    return out


@plotting
def fluence_image(tj: dict) -> bytes:
    """The fluence dependence for the VLM: per fluence a line over the delays of the median aspect, the median
    support area, the isotropic share, the aspect shift (KS) and, with a polygon order, the median |s_k| (filled dots
    = differs from the baseline beyond its noise level)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fls = sorted(tj["fluences"], key=float)
    cols = []
    for f in fls:
        for d in tj["fluences"][f]["delays"]:
            if d not in cols:
                cols.append(d)
    cols = [c for c in cols if isinstance(c, str)] + sorted(
        c for c in cols if not isinstance(c, str)
    )
    ko = any(r["sym"] is not None for f in fls for r in fluence_rows(tj["fluences"][f]))
    keys = [
        ("aspect", "aspect_sig", "median aspect"),
        ("area", "area_sig", "median support area (px)"),
        ("iso", "changed_sig", "isotropic share"),
        ("aspect_ks", "aspect_sig", "aspect shift from the baseline (KS)"),
    ]
    if ko:
        keys.append(("sym", "sym_sig", "median |s_k| (polygon symmetry)"))
    fig, ax = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6))
    for a, (k, ks, title) in zip(ax, keys):
        for j, f in enumerate(fls):
            rs = [r for r in fluence_rows(tj["fluences"][f]) if r[k] is not None]
            x = [cols.index(r["delay"]) for r in rs]
            c = f"C{j}"
            a.plot(x, [r[k] for r in rs], "-", color=c, label=f"fluence {f}")
            for xi, r in zip(x, rs):
                a.plot(xi, r[k], "o", color=c, mfc=c if r[ks] else "white", ms=5)
        a.set_xticks(range(len(cols)), [str(c) for c in cols], fontsize=7)
        a.set_title(title, fontsize=9)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    return buf.getvalue()


def fluence_comment(cfg, tj: dict) -> tuple[str, str]:
    """The system text and the request for the comment on the fluence dependence: the same quantities per
    fluence and delay, and per fluence the first delay where each change is significant."""
    fls = sorted(tj["fluences"], key=float)
    num = lambda x, f=".2f": format(x, f) if isinstance(x, (int, float)) and np.isfinite(x) else "–"  # noqa: E731
    v0 = tj["fluences"][fls[0]]
    ft = family_texts(v0)
    lines = [f"Delay trees of {len(fls)} pump fluences ({', '.join(fls)}; the run log's units), processing "
             f"{cfg.get('processing')}. Every fluence's tree has the same intact singles (no pump) as its first column and "
             "the same classes (sectors and aspect cuts chosen over all fluences), so the fluences compare on common ground; "
             "the delays (the run log's units) may differ between fluences: compare at the delays they share. Every shot is "
             f"a different particle. Mostly {('isotropic particles' if v0['isotropic']['parent'] else ft['major'])} before the pump."]  # fmt: skip
    ko = (v0.get("polygon") or {}).get("order")
    # several orders: the numbers are the main order's
    if ko and len(poly_orders(v0.get("polygon"))) > 1:
        lines.append(f"The symmetry numbers below are the {ko}-fold |s{ko}| of the {POLY_TEXT.get(ko, 'polygons')} (the order "
                     "with the most polygons).")  # fmt: skip
    for f in fls:
        rs = fluence_rows(tj["fluences"][f])
        b = next((r for r in rs if r["baseline"]), None)
        lines.append(f"Fluence {f} ({sum(r['n'] for r in rs)} singles; baseline median aspect {num(b and b['aspect'])}, area "
                     f"{num(b and b['area'], '.0f')} px, isotropic {num(100 * b['iso'] if b and b['iso'] is not None else None, '.0f')} %): "
                     + "; ".join(f"{r['delay']}: n {r['n']}, aspect {num(r['aspect'])}{'*' if r['aspect_sig'] else ''}, area "
                                 f"{num(r['area'], '.0f')}{'*' if r['area_sig'] else ''}"
                                 + (f", |s{ko}| {num(r['sym'])}{'*' if r['sym_sig'] else ''}" if ko else "")
                                 + f", isotropic {num(100 * r['iso'] if r['iso'] is not None else None, '.0f')} %{'*' if r['changed_sig'] else ''}"
                                 for r in rs if not r["baseline"]) + " (* = differs from the baseline beyond its noise level).")  # fmt: skip
        first = lambda key: next(
            (str(r["delay"]) for r in rs if r[key] and not isinstance(r["delay"], str)), "none"
        )  # noqa: E731
        lines.append(f"Fluence {f}, the first positive delay where the change is significant: aspect {first('aspect_sig')}, "
                     f"size {first('area_sig')}, isotropic share {first('changed_sig')}"
                     + (f", |s{ko}| {first('sym_sig')}" if ko else "") + ".")  # fmt: skip
        secs = (tj["fluences"][f].get("population") or {}).get("by_sector") or {}
        if secs:
            lines.append(f"Fluence {f}, per sector the first positive delay with a significant aspect change: " + "; ".join(
                f"{cshort(c)} " + next((str(x["delay"]) for x in rs_ if x.get("ks_significant") and not x.get("few")
                                        and not isinstance(x["delay"], str)), "none") for c, rs_ in secs.items()
                if c in tj["fluences"][f]["classes"]) + ".")  # fmt: skip
    system = (tree_guide() + "\n\nNow you comment on how the pump's effect depends on its fluence, from the delay "
              "trees of several fluences. The image shows, per fluence (one colour each) over the delays: the median aspect, "
              "the median support area, the isotropic share, the aspect shift from the baseline (Kolmogorov-Smirnov: the "
              "minimum share of particles that changed)" + (" and the median polygon symmetry |s_k|" if ko else "") + "; "
              "filled dots = differs from the baseline beyond its noise level. Here you propose no actions and write no JSON; "
              "there is no 'Current state': use only this image and the numbers below.")  # fmt: skip
    ask = ("\n".join(lines) + "\n\nDescribe the fluence dependence in exactly this format (these headings only; written as below):\n"
           "Overall: <one or two sentences: how the response changes with the fluence>\n"
           "Onset: <at which delay the changes become significant at each fluence; earlier at a higher fluence?>\n"
           "Magnitude: <how large the changes are at the shared delays (aspect, size, isotropic share"
           + (", symmetry" if ko else "") + ") at each fluence; one to three sentences>\n"
           "Orientation: <whether the orientation dependence (the per-sector onsets) differs between the fluences; 'not "
           "resolved' if the sectors agree within their noise>\n"
           "Data: <one sentence on the fluences or delays with too few singles to conclude>\n"
           "Many delays, sectors and descriptors are tested, each at 95 %, so a few isolated 'significant' marks are expected by "
           "chance: call a change real only when it is significant at consecutive delays (or at most of the late ones). "
           "Be specific about fluences, delays and numbers, cautious about uncertainty, and do not invent anything not "
           "supported by the image or the numbers.")  # fmt: skip
    return system, ask


ANGLE_PANELS = (
    "theta",
    "orientation",
    "axis",
)  # the intact panels of an angle (a fixed range; the others: from a bound)


def lin_density(grid, d, scale):
    """A stored kernel density as a density of the values, for a linear axis: as stored (``scale`` "lin": the
    aspect's, the area's and |s_k|'s estimated on the log values, back-transformed), or (``scale`` "log" or none: the
    density of the log values, per log unit) p(v) = p(log v) / v."""
    d = np.asarray(d, float)
    return d if scale == "lin" else d / np.asarray(grid, float)


@plotting
def intact_image(tj) -> bytes:
    """The intact singles' panels for their VLM comment:
    per class-defining descriptor a histogram stacked by class (the tree's class colours), the kernel density on top
    scaled to the counts, the class boundaries dashed red; a legend with the classes' counts below."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    intact = tj["intact"]
    v0 = tj["fluences"][
        sorted(tj["fluences"], key=float)[0]
    ]  # the classes and colours are common to the fluences
    iso_parent = (v0.get("isotropic") or isotropic_info(v0))["parent"]
    allc = (v0.get("orientation") or {}).get("classes") or list(v0["classes"])
    hexc = lambda c: (
        "#%02x%02x%02x"
        % (
            ISO_RGB
            if c == "round" and iso_parent
            else TREE_RGB[allc.index(c) % len(TREE_RGB)]
            if c in allc
            else (128, 128, 128)
        )
    )  # noqa: E731
    # two rows: the singles of no polygon order and |s3|-|s6|; then the found orders' own panels
    rows = sorted({q.get("row", 0) for q in intact["panels"]})
    by = {r: [q for q in intact["panels"] if q.get("row", 0) == r] for r in rows}
    nc = max(len(x) for x in by.values())
    fig, ax = plt.subplots(len(rows), nc, figsize=(4.4 * nc, 2.9 * len(rows) + 0.5), squeeze=False)
    pairs = []
    for ri, r in enumerate(rows):
        for ci in range(nc):
            q = by[r][ci] if ci < len(by[r]) else None
            if q is None or not q.get("n") or q.get("lo") is None:
                ax[ri, ci].set_axis_off()
                if q is not None:
                    ax[ri, ci].text(0.5, 0.5, f"{q['label'].split(' (')[0]}: no singles", ha="center", va="center", fontsize=8,
                                    transform=ax[ri, ci].transAxes)  # fmt: skip
                continue
            pairs.append((ax[ri, ci], q))
    for a, q in pairs:
        tf = lambda x: np.asarray(x, float)  # noqa: E731  (every axis linear)
        lo, hi = tf(q["lo"]), tf(q["hi"])
        nb = (
            18
            if q["key"] == "theta" or q["key"].startswith("axis")
            else 12
            if q["key"].startswith("orientation")
            else 16
        )
        edges = np.linspace(lo, hi, nb + 1)
        vals, cl = tf(np.asarray(q["values"], float)), np.asarray(q["classes"])
        cs = [c for c in intact["classes"] if c in set(cl)]
        a.hist(
            [vals[cl == c] for c in cs],
            bins=edges,
            stacked=True,
            color=[hexc(c) for c in cs],
            alpha=0.75,
            rwidth=0.92,
        )
        if q["grid"]:
            bw = (hi - lo) / nb
            a.plot(
                tf(q["grid"]),
                lin_density(q["grid"], q["density"], q.get("scale")) * q["n"] * bw,
                color="#0f172a",
                lw=1.4,
            )
        for m in q["marks"]:
            if q["lo"] <= m["x"] <= q["hi"]:
                a.axvline(tf(m["x"]), color="#dc2626", ls="--", lw=1)
        key = q["key"].rstrip("0123456789")
        if key in ANGLE_PANELS:
            tk = (
                [0, 15, 30, 45, 60, 75, 90]
                if key != "orientation"
                else [round(q["hi"] * j / 3, 1) for j in range(4)]
            )
            tk = [t for t in tk if q["lo"] <= t <= q["hi"]]
            a.set_xticks(tk, [f"{t:g}" for t in tk], fontsize=8)
        else:
            a.tick_params(axis="x", labelsize=8)
        a.set_xlim(lo, hi)
        short = {"aspect": "aspect (no polygon order)" if len(rows) > 1 else "aspect (long / short)",
                 "theta": "long-axis angle (deg; elongated)"}.get(q["key"], q["label"].split(" (")[0])  # fmt: skip
        a.set_title(f"intact: {short} (n {q['n']})", fontsize=9)
    from matplotlib.patches import Patch

    fig.legend([Patch(color=hexc(c), alpha=0.75) for c in intact["classes"]],
               [f"{cshort(c)} ({intact['counts'].get(c, 0)})" for c in intact["classes"]], loc="lower center",
               ncol=min(4, len(intact["classes"])), fontsize=8, frameon=False)  # fmt: skip
    fig.tight_layout(
        rect=(0, 0.5 / (2.9 * len(rows) + 0.5) * -(-len(intact["classes"]) // 4), 1, 1)
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    return buf.getvalue()


def intact_comment(cfg, tj) -> tuple[str, str]:
    """The system text and the request for the comment on the intact singles' shape and orientation."""
    it = tj["intact"]
    v0 = tj["fluences"][sorted(tj["fluences"], key=float)[0]]
    about = (v0.get("orientation") or {}).get("about") or {}
    pg = v0.get("polygon") or {}
    bk = {
        "intact": "the intact singles",
        "le0": "the delays <= 0",
        "both": "intact + the delays <= 0",
    }.get(
        (v0.get("population") or {}).get("baseline_kind"), "the intact singles"
    )  # the tree's own baseline
    lines = [f"The intact singles of the delay tree (no pump; processing {cfg.get('processing')}): {it['n']} singles, the same "
             f"in every fluence's tree; they show the particles before any pump (the tree's population baseline: {bk}). Every "
             "shot is a different particle."]  # fmt: skip
    lines.append(
        "Classes (key: description): "
        + "; ".join(f"{cshort(c)}: {about.get(c, '')}" for c in it["classes"])
        + "."
    )
    if poly_orders(pg):
        lines.append(f"Polygon orders found in the data: {poly_text(pg)}; a single above the cuts of two orders is given the "
                     "higher fold; the singles of no polygon order are isotropic or elongated.")  # fmt: skip
    else:
        lines.append(
            "No polygon order in the data: the classes are isotropic and elongated orientation sectors only."
        )
    lines += intact_lines(it)
    # the picture described from the panels it has (a tree built before has fewer)
    keys = {q["key"] for q in it["panels"]}
    sk = sorted(int(x[-1]) for x in keys if x.startswith("symmetry") and x[-1].isdigit())
    part = []
    if "aspect" in keys:
        part.append(
            "the aspect ratio of the singles of no polygon order (the isotropic cut and the aspect-bin cuts)"
        )
    if "theta" in keys:
        part.append(
            "the long-axis angle 0-90 deg from the image horizontal of the elongated ones (the orientation-sector boundaries)"
        )
    if sk:
        part.append(f"the {'-'.join(map(str, (sk[0], sk[-1]))) if len(sk) > 1 else sk[0]}-fold symmetry "
                    + ", ".join(f"|s{k}|" for k in sk) + " of every single with the stretch removed (red: the "
                    "level an order's upper mode needs and the found or candidate cut; a polygon stands apart above, a disc or "
                    "ellipse near 0; a rod has a low |s3| but, unstretched, a square-like |s4| near 0.2-0.3, so a square order "
                    "counts only the singles below the isotropic cut"
                    + ("; |s5| and |s6| plotted only, no order test: a sharp pentagon ~0.27, a hexagon ~0.20, close to the "
                       "noise of real reconstructions, and a triangle also has a large |s6|, a harmonic of 3" if 5 in sk or 6 in sk else "")
                    + ")")  # fmt: skip
    ks = [o["k"] for o in poly_orders(pg)]
    rows2 = [f"the {POLY_TEXT.get(k, 'polygons')}' aspect (the stretch against the regular shape), the regular ones' orientation "
             f"psi{k} (their sectors)" + (" and the stretched ones' stretch axis" if k % 2 and f"axis{k}" in keys else "")
             for k in ks if f"aspect{k}" in keys]  # fmt: skip
    system = (tree_guide() + "\n\nNow you comment on the intact singles' shape and orientation. The image shows, per "
              "descriptor that defines the classes, a histogram of the intact singles stacked by class (colours as in the "
              "legend) with the kernel density on top (scaled to the counts) and the class boundaries and marks dashed red: "
              + "; ".join(part) + ("; then, per found polygon order, " + "; ".join(rows2) if rows2 else "")
              + ". Here you propose no actions and write no JSON; there is no 'Current state': use only this image and the "
              "numbers below.")  # fmt: skip
    ask = ("\n".join(lines) + "\n\nDescribe the intact singles in exactly this format (these headings only; written as below):\n"
           "Classes: <which families and classes the intact singles fall into, with their counts; one or two sentences>\n"
           "Shape: <the aspect distribution: one or more modes, where they lie against the isotropic cut and the aspect-bin "
           "cuts; one or two sentences>\n"
           "Symmetry: <the k-fold symmetry distributions (|s5| and |s6|, if shown, only as hints: no order test): whether a population of polygons stands apart (above the level "
           "and the cut), also a minority or two orders mixed, or none; name every 'Possible polygon minority' given above "
           "with its count and the class it is put in; one or two sentences>\n"
           "Orientation: <whether an in-plane orientation is preferred: each sector's share against the share a uniform "
           "orientation gives that sector (given above; the sectors differ in width, so the uniform shares differ) and the "
           "test against a uniform orientation (p < 0.05: preferred, e.g. an alignment of the particles; otherwise 'not "
           "resolved'); one or two sentences>\n"
           "Data: <one sentence on how far the number of singles supports these statements>\n"
           "With few singles, shares and modes are uncertain (a share of n singles fluctuates by about its square root): "
           "be specific about numbers, cautious about uncertainty, and do not invent anything not supported by the image "
           "or the numbers.")  # fmt: skip
    return system, ask


@plotting
def population_image(v) -> bytes:
    """The population panels as the tab shows them: violins of the aspect and of the support area
    per delay (the baseline dashed, red = differs beyond the noise, pale = few), the class shares per delay, and the
    median aspect (and |s_k|) per orientation sector against the sector's own baseline (filled = differs; dashed)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p, cls = v["population"], list(v["classes"])
    rows = p["by_delay"]
    iso_parent = (v.get("isotropic") or isotropic_info(v))["parent"]
    allc = (v.get("orientation") or {}).get("classes") or cls
    hexc = lambda c: (
        "#%02x%02x%02x"
        % (ISO_RGB if c == "round" and iso_parent else TREE_RGB[allc.index(c) % len(TREE_RGB)])
    )  # noqa: E731
    ko = (
        (v.get("polygon") or {}).get("order") if p.get("kde_symmetry") else None
    )  # a polygon order: its symmetry too
    fig, ax = plt.subplots(2, 3 if ko else 2, figsize=(18 if ko else 13, 7.5))
    panels = [(ax[0, 0], p.get("kde_aspect"), lambda r: r.get("median_aspect"), lambda r: r, "aspect (long / short axis)"),
              (ax[0, 1], p.get("kde_area"), lambda r: (r.get("size") or {}).get("median"), lambda r: r.get("size") or {}, "support area (px)")]  # fmt: skip
    if ko:
        panels.append((ax[0, 2], p["kde_symmetry"], lambda r: (r.get("symmetry") or {}).get("median"), lambda r: r.get("symmetry") or {},
                       f"|s{ko}| ({ko}-fold symmetry; lower = rounder)"))  # fmt: skip
    for a, k, med, sh, what in panels:
        if not k or not k.get("grid"):
            a.set_axis_off()
            continue
        g = np.asarray(k["grid"], float)  # a linear axis
        dens = lambda x: lin_density(g, x, k.get("scale"))  # noqa: E731
        for i, r in enumerate(rows):
            d = k["by_delay"][i]
            if k.get("baseline") and not r["in_baseline"]:
                b = dens(k["baseline"]) / max(dens(k["baseline"]).max(), 1e-12) * 0.42
                a.plot(i + b, g, color="#6366f1", ls="--", lw=0.7)
                a.plot(i - b, g, color="#6366f1", ls="--", lw=0.7)
            if d:
                w = dens(d) / max(dens(d).max(), 1e-12) * 0.42
                s_ = sh(r)
                sig = not r["in_baseline"] and not s_.get("few") and s_.get("ks_significant")
                a.fill_betweenx(g, i - w, i + w, color="#c7d2fe" if r["in_baseline"] else "#cbd5e1", alpha=0.35 if r["n"] < 10 else 0.8,
                                edgecolor="#dc2626" if sig else "#64748b", lw=1.6 if sig else 0.8)  # fmt: skip
            m = med(r)
            if m:
                a.plot([i - 0.2, i + 0.2], [m] * 2, color="#0f172a", lw=2)
        a.set_ylim(g[0], g[-1])
        a.set_xticks(range(len(rows)), [str(r["delay"]) for r in rows])
        a.set_title(f"{what} per delay (dashed: baseline; red: differs; pale: < 10)", fontsize=9)
    a = ax[1, 0]  # class shares
    bottom = np.zeros(len(rows))
    for c in [
        c for c in p["classes"] if c in cls
    ]:  # the sectors without singles left out (as the tab)
        y = np.array([r["shares"][c]["share"] for r in rows])
        a.bar(range(len(rows)), y, bottom=bottom, color=hexc(c), label=cshort(c))
        bottom += y
    a.set_xticks(range(len(rows)), [f"{r['delay']}\nn {r['n']}" for r in rows], fontsize=8)
    a.set_title("class shares per delay", fontsize=9)

    def sectors(a, by, what):  # the per-sector medians, each against its own baseline
        for c, rs in ((c, rs) for c, rs in (by or {}).items() if c in cls):
            xs = [i for i, x in enumerate(rs) if x.get("median") is not None]
            a.plot(xs, [rs[i]["median"] for i in xs], "-", color=hexc(c), label=cshort(c))
            for i in xs:
                sig = rs[i].get("ks_significant") and not rs[i].get("few")
                a.plot(i, rs[i]["median"], "o", color=hexc(c), mfc=hexc(c) if sig else "white")
            b0 = next(
                (x["baseline_median"] for x in rs if x.get("baseline_median") is not None), None
            )
            if b0 is not None:
                a.plot([-0.3, len(rows) - 0.7], [b0, b0], color=hexc(c), ls="--", lw=0.8)
        a.set_xticks(range(len(rows)), [str(r["delay"]) for r in rows])
        a.set_title(
            f"median {what} per orientation sector (filled: differs; dashed: the sector's baseline)",
            fontsize=9,
        )

    sectors(ax[1, 1], p.get("by_sector"), "aspect")
    if ko:
        sectors(ax[1, 2], p.get("by_sector_symmetry"), f"|s{ko}|")
    h, lab = ax[
        1, 0
    ].get_legend_handles_labels()  # one legend for all panels (the same colours), below: no data hidden
    nr = -(-len(lab) // 4)
    fig.legend(h, lab, loc="lower center", ncol=min(4, len(lab)), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.035 * nr, 1, 1))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    return buf.getvalue()


def intact_lines(intact) -> list[str]:
    """The intact singles' class-descriptor numbers for the VLM: per panel the median, the density's modes and
    the singles between its boundaries / marks; for an angle the share a uniform orientation would give (the interval's
    width over the range) and a chi-square test against it (p by 20,000 multinomial draws; "no test" for one sector);
    for |s4| the singles at its level split into elongated (rods: square-like once unstretched) and regular ones; for
    |s3| / |s4| without an order found the singles at the level as a "possible polygon minority"."""
    if not (intact and intact.get("panels")):
        return []
    out, minority = [], []
    for q in intact["panels"]:
        if not q.get("n"):
            continue
        v = np.asarray(q["values"], float)
        g, d = np.asarray(q["grid"]), lin_density(q["grid"], q["density"], q.get("scale"))
        pk = (
            [
                j
                for j in range(1, len(d) - 1)
                if d[j] >= d[j - 1] and d[j] > d[j + 1] and d[j] >= 0.2 * d.max()
            ]
            if len(d)
            else []
        )
        keep = []  # a mode counts when the density dips between it and the previous one (below 90 % of the lower peak)
        for j in pk:
            if keep and d[keep[-1] : j + 1].min() >= 0.9 * min(d[keep[-1]], d[j]):
                keep[-1] = j if d[j] > d[keep[-1]] else keep[-1]
            else:
                keep.append(j)
        modes = [g[j] for j in keep]
        f_ = ".3g"
        mk = sorted((m for m in q["marks"] if q["lo"] < m["x"] < q["hi"]), key=lambda m: m["x"])
        lin = (
            q["key"].rstrip("0123456789") in ANGLE_PANELS
        )  # an angle: its full range is the range of the possible values (0-90, 0-90 / k ...)
        cuts = [q["lo"] if lin else -np.inf] + [m["x"] for m in mk] + [q["hi"] if lin else np.inf]
        parts = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            n = int(((v >= a) & (v < b if b < cuts[-1] else v <= b)).sum())
            rng = (
                f"below {format(b, f_)}"
                if not np.isfinite(a)
                else f"{format(a, f_)} and above"
                if not np.isfinite(b)
                else f"{format(a, f_)}-{format(b, f_)}"
            )
            uni = (
                f", a uniform orientation: {100 * (b - a) / (q['hi'] - q['lo']):.0f} %"
                if lin
                else ""
            )
            parts.append(f"{rng}: {n} singles = {100 * n / len(v):.0f} %{uni}")
        out.append(f"{q['label']}: n {q['n']}, median {format(float(np.median(v)), f_)}"
                   + (f", modes {'/'.join(format(float(x), f_) for x in modes)}" if modes else "")
                   + f", values {format(float(v.min()), f_)}-{format(float(v.max()), f_)}; "
                   + ("marks (not class boundaries): " if q["key"].startswith("symmetry") else "class boundaries: ")
                   + (", ".join(f"{format(m['x'], f_)} ({re.sub(r' [0-9.]+°?(?= |$)', '', m['label'], count=1)})" for m in mk) or "none")
                   + f"; the singles {'; '.join(parts)}")  # fmt: skip
        # the rods' square-like |s4| apart from possible squares
        if q["key"] == "symmetry4" and "regular" in q:
            lev = next((m["x"] for m in q["marks"] if m["label"].startswith("level")), None)
            if lev:
                rg = np.asarray(q["regular"], bool)
                ne, nr = int(((v >= lev) & ~rg).sum()), int(((v >= lev) & rg).sum())
                out[-1] += (f" (of the singles at |s4| >= {format(lev, f_)}: {ne} elongated, aspect >= the isotropic cut: rods, "
                            f"square-like once unstretched, not squares; {nr} below the isotropic cut: possible squares)")  # fmt: skip
        # a polygon minority
        if q["key"] in ("symmetry3", "symmetry4") and not any(
            "found" in m["label"] for m in q["marks"]
        ):
            kk, lev = (
                q["key"][-1],
                next((m["x"] for m in q["marks"] if m["label"].startswith("level")), None),
            )
            # an even order counts only the singles below the isotropic cut (a rod looks square once unstretched)
            below = not int(kk) % 2 and "regular" in q
            cand = np.asarray(q["regular"], bool) if below else np.ones(len(v), bool)
            na = int(((v >= lev) & cand).sum()) if lev else 0
            if na:
                cl = collections.Counter(
                    c for x, c, ok in zip(v, q["classes"], cand) if x >= lev and ok
                )
                minority.append(f"{na} of the {int(cand.sum())} singles{' below the isotropic cut' if below else ''} have "
                                f"|s{kk}| >= {format(lev, f_)} (the level of an order's upper mode) "
                                f"although no {kk}-fold order was found: possibly a minority of {POLY_TEXT.get(int(kk), 'polygons')} "
                                f"(too few or not separated for an order of their own), so they are classed as "
                                f"{', '.join(f'{cshort(c)} {n}' for c, n in cl.items())}")  # fmt: skip
        if lin and len(cuts) == 2:
            out[-1] += " (one sector: no test against a uniform orientation)"
        # the sectors are not equally wide: a uniform orientation's shares stated on their own
        if lin and len(cuts) > 2:
            w = [b - a for a, b in zip(cuts[:-1], cuts[1:])]
            pu = np.asarray(w) / sum(w)
            obs = np.array(
                [
                    int(((v >= a) & (v < b if b < cuts[-1] else v <= b)).sum())
                    for a, b in zip(cuts[:-1], cuts[1:])
                ]
            )
            chi = lambda o: (((o - len(v) * pu) ** 2) / (len(v) * pu)).sum()  # noqa: E731
            sim = np.random.default_rng(0).multinomial(
                len(v), pu, 20000
            )  # small counts: the p-value by simulation
            pv = float(
                (((sim - len(v) * pu) ** 2) / (len(v) * pu)).sum(1).__ge__(chi(obs) - 1e-12).mean()
            )
            out[-1] += (f" (the {len(w)} sectors are {' / '.join(format(x, f_) for x in w)} deg wide, so a uniform orientation would "
                        f"put {' / '.join(f'{100 * x:.0f} %' for x in pu)} of the singles in them, not equal shares; test "
                        f"against a uniform orientation (chi-square, p by simulation): p = {pv:.2f}, "
                        + ("a preferred orientation" if pv < 0.05 else "consistent with a uniform orientation") + ")")  # fmt: skip
    cnt = ", ".join(f"{cshort(c)} {n}" for c, n in intact.get("counts", {}).items())
    return ([f"The intact singles by class: {cnt}.", "Over the descriptors that define the classes: " + " | ".join(out) + "."]
            + [f"Possible polygon minority: {x}." for x in minority])  # fmt: skip


def kde_modes(k, i) -> list:
    """The modes (local maxima >= 20 % of the highest) of a stored kernel density (delay index i; None: the baseline)."""
    d = k["baseline"] if i is None else k["by_delay"][i]
    if not d:
        return []
    d = lin_density(k["grid"], d, k.get("scale"))  # the modes of the values
    pk = [
        j
        for j in range(1, len(d) - 1)
        if d[j] >= d[j - 1] and d[j] > d[j + 1] and d[j] >= 0.2 * d.max()
    ]
    return [k["grid"][j] for j in pk]


def population_comment(cfg, tj, fl, v) -> tuple[str, str]:
    """The system text and the request for the comment on the population panels (shape and size per delay, change by
    orientation, flows between delays)."""
    p, cls, dels = v["population"], list(v["classes"]), v["delays"]
    b0, rows = p["baseline"], p["by_delay"]
    num = lambda x, f=".2f": format(x, f) if isinstance(x, (int, float)) and np.isfinite(x) else "–"  # noqa: E731
    flag = lambda x: (
        (" significant" if x.get("ks_significant") and not x.get("few") else "")
        + (" few (< 10 singles)" if x.get("few") else "")
    )  # noqa: E731
    bname = " + ".join(str(x) for x in p.get("baseline_columns", [])) or "none"
    iso, ft = v["isotropic"], family_texts(v)
    lines = [f"Delay tree population, pump fluence {fl} (the run log's units; one fluence: the columns are delays, not "
             f"fluences), processing {cfg.get('processing')}. Delays "
             f"(the run log's units; 'intact' = no pump; '≤0' = the pumped singles at delays ≤ 0 pooled): {', '.join(str(x) for x in dels)}. "
             f"The baseline (before the pump acts) = {bname}, {b0['n']} singles" + (" (few: its comparisons are uncertain)" if b0["n"] < 30 else "")
             + f"; {100 * iso['share']:.0f} % isotropic {iso['of']} ({'mostly isotropic particles' if iso['parent'] else 'mostly ' + ft['major']}). "
             f"Every shot is a different particle: the change is read from the population, not from particle tracks. Isotropic "
             f"= {ft['iso']}."]  # fmt: skip
    ko = (v.get("polygon") or {}).get("order") if p.get("kde_symmetry") else None
    if poly_orders(v.get("polygon")):
        lines.append(f"Polygon orders found in the data: {poly_text(v.get('polygon'))} (|s_k| with the stretch removed; a single "
                     "above two cuts takes the higher fold), in sectors of their orientation (regular ones) or of their stretch "
                     "axis (stretched ones); |s| falls as they round off"
                     + (f"; the symmetry panels and numbers here are the {ko}-fold |s{ko}|" if ko else "") + ".")  # fmt: skip
    for what, kk, med, sub, f_, bm in (("Aspect ratio (long / short axis)", "kde_aspect", "median_aspect", None, ".2f", b0.get("median_aspect")),
                                       ("Support area (px)", "kde_area", None, "size", ".0f", b0.get("median_area")),
                                       *([(f"{ko}-fold symmetry |s{ko}|", "kde_symmetry", None, "symmetry", ".2f", b0.get("median_symmetry"))] if ko else [])):  # fmt: skip
        k = p.get(kk) or {}
        mo = lambda i: (
            ("modes " + "/".join(num(x, f_) for x in kde_modes(k, i)))
            if k.get("grid") and kde_modes(k, i)
            else ""
        )  # noqa: E731
        parts = []
        for i, r in enumerate(rows):
            s_ = r if sub is None else (r.get(sub) or {})
            m = s_.get(med) if med else s_.get("median")
            if r["in_baseline"]:
                parts.append(
                    f"{r['delay']} (baseline): n {r['n']}, median {num(m, f_)}{', ' + mo(i) if mo(i) else ''}"
                )
            else:
                parts.append(f"{r['delay']}: n {r['n']}, median {num(m, f_)}{', ' + mo(i) if mo(i) else ''}, changed share "
                             f"{num(100 * s_['ks'], '.0f') if s_.get('ks') is not None else '–'} % of the particles, {cword(s_.get('ks_direction', ''))} "
                             f"(noise {num(100 * s_.get('ks_noise95', float('nan')), '.0f')} %){flag(s_)}")  # fmt: skip
        lines.append(f"{what} per delay against the baseline (median {num(bm, f_)}{', ' + mo(None) if mo(None) else ''}; "
                     "changed share = the Kolmogorov-Smirnov distance = the minimum share of the particles whose value changed "
                     "(a share of particles, NOT a change of the value: compare the medians for how much the value changed), "
                     "significant above its noise level; modes = peaks of the kernel density): " + "; ".join(parts) + ".")  # fmt: skip
    for what, key, f_, base in (
        ("aspect", "by_sector", ".2f", b0.get("median_aspect")),
        ("support area (px)", "by_sector_size", ".0f", b0.get("median_area")),
        *([(f"|s{ko}|", "by_sector_symmetry", ".2f", b0.get("median_symmetry"))] if ko else []),
    ):
        # sectors with singles only
        for c, rs in ((c, rs) for c, rs in (p.get(key) or {}).items() if c in cls):
            lines.append(f"Median {what} of the {cshort(c)} sector (its own singles and, weighted by its share, the "
                         f"isotropic ones) against the same selection of the baseline ({num(rs[0].get('baseline_median') if rs else base, f_)}): "
                         + ", ".join(f"{x['delay']} {num(x.get('median'), f_)}{' *' if x.get('ks_significant') and not x.get('few') else ''}"
                                     f"{' (few)' if x.get('few') else ''}" for x in rs if x.get("median") is not None) + " (* = differs).")  # fmt: skip
    lines.append("Class shares per delay (baseline in brackets): " + "; ".join(
        f"{cshort(c)} ({100 * b0['shares'][c]['share']:.0f} %): " + ", ".join(f"{r['delay']} {100 * r['shares'][c]['share']:.0f} %" for r in rows)
        for c in p["classes"] if c in cls) + ".")  # fmt: skip
    if "round" in cls:
        lines.append(f"Minimum share that changed between isotropic and {ft['rest']} against the baseline (95 % interval; noise): "
                     + ", ".join(f"{r['delay']}: {100 * r['changed']:.0f} % {cword(r.get('direction', ''), ft)} ({fmt_ci(r)}; "
                                 f"noise {100 * r.get('noise95', float('nan')):.0f} %)"
                                 for r in rows if not r["in_baseline"]) + ".")  # fmt: skip
    fw = []
    for st in v.get("flows") or []:
        cm = st.get("class_mass") or {}
        tot = sum(m for c0 in cm for m in cm[c0].values())
        sp = []
        for c0 in cls:
            out = {c1: m for c1, m in (cm.get(c0) or {}).items() if m > 0}
            t0 = sum(out.values())
            to = [c1 for c1 in cls if out.get(c1, 0) >= 0.01 and out[c1] >= 0.05 * t0]
            if len(to) > 1 or (to and to[0] != c0):
                sp.append(
                    f"{cshort(c0)} → "
                    + ", ".join(f"{cshort(c1)} {100 * out[c1] / t0:.0f} %" for c1 in to)
                )
        fw.append(
            f"{st['from']} → {st['to']}: {100 * tot:.0f} % of the singles matched"
            + (f" ({'; '.join(sp)})" if sp else ", every class to itself")
        )
    if fw:
        lines.append(f"Flows between consecutive delays by the unbalanced optimal transport ({ft['rule']}; the unmatched part = singles unlike any of the other delay; per "
                     "class: where its matched singles go, >= 5 % of them and >= 1 % of all): " + "; ".join(fw) + ".")  # fmt: skip
    system = (tree_guide() + "\n\nNow you comment on the population panels of a delay tree. The image shows: top, "
              f"violins of the aspect ratio and of the support area{f' and of the {ko}-fold symmetry |s{ko}|' if ko else ''} per delay (linear axes; each delay's kernel density, estimated on the log values, scaled to "
              "the same width, the baseline's dashed, the median as a bar; red outline = differs from the baseline beyond the "
              "noise; pale = fewer than 10 singles); bottom left, the class shares per delay; then the median aspect "
              f"{f'and the median |s{ko}| ' if ko else ''}per orientation sector (filled dots = differs from the sector's own baseline, its dashed line in the sector's colour). Here you propose no actions and write no "
              "JSON; there is no 'Current state': use only this image and the numbers below.")  # fmt: skip
    ask = ("\n".join(lines) + "\n\nDescribe the population changes in exactly this format (these headings only; written as below):\n"
           "Overall: <one or two sentences on the main tendency from the baseline over the delays>\n"
           "Shape: <the aspect distribution against the baseline: when it shifts beyond the noise, in which direction, by how "
           "much (the medians for the value, the changed share for the share of particles); whether it becomes bimodal "
           "(modes); one to three sentences>\n"
           "Size: <the same for the support area; growth can mean melting, fragmentation or blur; one or two sentences>\n"
           + (f"Symmetry: <the {ko}-fold symmetry |s{ko}| against the baseline: when and how much the polygons round off, and "
              "whether some orientations round off first; one or two sentences>\n" if ko else "")
           +
           "Orientation: <whether the change differs between the orientation sectors (e.g. along the pump polarisation), "
           "from the per-sector medians; 'not resolved' if the sectors agree within their noise>\n"
           "Flows: <the class shares and the transport between the delays: which classes grow or shrink, where singles "
           "go, how much stays unmatched; one to three sentences>\n"
           "Data: <one sentence on where the singles are too few to conclude>\n"
           "Many delays, sectors and descriptors are tested, each at 95 %, so a few isolated 'significant' marks are expected by "
           "chance: call a change real only when it is significant at consecutive delays (or at most of the late ones). "
           "Be specific about delays and numbers, cautious about uncertainty, and do not invent anything not supported by "
           "the image or the numbers.")  # fmt: skip
    return system, ask


def tree_tile_prompt(cfg, tj, fl, v, tc) -> tuple[str, str]:
    """The system text and the request for one tile's comment: its classes' nodes, presence, branching (the optimal
    transport within the tile), shares, its sector's aspect and size against the baseline, the isotropic share."""
    dels, cls = v["delays"], list(v["classes"])
    bins = (v.get("aspect_bins") or {}).get("names") or ["all"]
    iso, ra = v["isotropic"], (v.get("orientation") or {}).get("round_aspect")
    ft = family_texts(v)
    mine = list(dict.fromkeys([tc, *(["round"] if "round" in cls else [])]))
    el = tc if tc != "round" else None  # the tile's elongated class
    num = lambda x, f=".2f": format(x, f) if isinstance(x, (int, float)) and np.isfinite(x) else "–"  # noqa: E731
    lines = [f"Delay tree, pump fluence {fl} (the run log's units; one fluence: the columns are delays, not fluences), "
             f"processing {cfg.get('processing')}. Columns (delays in the run log's units; 'intact' = no pump, the same singles in every fluence's tree; '≤0' = the pumped singles at "
             f"delays ≤ 0 pooled): {', '.join(str(x) for x in dels)}."
             + (" Refined final images of other binnings are Fourier-resampled to the processing's binning (one of a smaller "
                "binning, i.e. a smaller q range, keeps its lower real-space resolution: blurrier edges)." if tj.get("resolution") else ""),
             (f"This comment is on one tile of the tree: the {cshort(el)} class ("
              + (v["classes"][el].get("about") or f"elongated singles whose long axis is {el.split(' (')[1].rstrip(')') if ' (' in el else 'at any angle'} from the horizontal")
              + ")"
              + (f" and the {ft['iso']}, its bottom lane; the same isotropic nodes appear in every tile, and "
                 "the transport joins the isotropic singles to every orientation class" if "round" in cls else "") + "."
              if el else f"This tile is the isotropic class alone (aspect < {ra}: no defined axis): the tree has no other class."),
             (f"Mostly isotropic particles {'before the pump' if 'baseline' in iso['of'] else 'over all delays (fewer than 10 baseline singles)'} "
              f"({100 * iso['share']:.0f} % isotropic {iso['of']}): the isotropic class is the parent class." if iso["parent"] else
              f"Mostly {ft['major']} {'before the pump' if 'baseline' in iso['of'] else 'over all delays (fewer than 10 baseline singles)'} "
              f"({100 * iso['share']:.0f} % isotropic {iso['of']}): the isotropic singles are not the parent class (e.g. {ft['iso_eg']})."),
             "Per class and delay: number of singles; per node (its lane: one aspect-ratio bin; the isotropic class and regular "
             "polygons have one lane): its size n, median aspect ratio (long / short axis), median support area (pixels), "
             "median axis angle theta (deg from horizontal; elongated and stretched classes)"
             + (", for polygons the median k-fold symmetry |s_k| of their own order (3 triangles, 4 squares; regular ~0.6 for "
                "triangles, ~0.4 for squares, 0 for a disc: rounding off lowers it), for regular ones the median orientation "
                "(deg, folded by the twin image and the mirror) and for stretched ones the shape angle"
                if poly_orders(v.get("polygon")) else "")
             + ":"]  # fmt: skip
    for c in mine:
        row = []
        for dl in dels:
            nodes = sorted(
                (n for n in v["classes"][c]["nodes"] if n["delay"] == dl),
                key=lambda n: -(n.get("bin") or 0),
            )
            if not nodes:
                row.append(f"{dl}: 0")
                continue
            lanes = v["classes"][c].get("lanes") or [
                f"aspect {x}" for x in bins
            ]  # a regular polygon class: one lane
            row.append(f"{dl}: {sum(n['n'] for n in nodes)} singles [" + "; ".join(
                (f"{lanes[min(n.get('bin') or 0, len(lanes) - 1)]}: " if c != "round" and len(lanes) > 1 else "")
                + f"n {n['n']}, aspect {num(n['aspect'])}, area {num((tj.get('window') or 64) ** 2 * n['area'], '.0f')} px"
                + (f", theta {num(n.get('theta'), '.0f')}" if c != "round" and "orientation" not in n else "")
                + (f", orientation {num(n['orientation'], '.0f')}" if "orientation" in n else "")
                + (f", |s| {num(n['symmetry'])}" if "symmetry" in n else "") + (f", shape angle {num(n['shape_angle'], '.0f')}" if "shape_angle" in n else "")
                for n in nodes) + "]")  # fmt: skip
        lines.append(f"- {cname(c)}: " + "; ".join(row))
    pres = []
    for c in mine:
        at = [dl for dl in dels if any(n["delay"] == dl for n in v["classes"][c]["nodes"])]
        pres.append(f"{cshort(c)}: " + ("every delay" if len(at) == len(dels) else
                    f"at {', '.join(str(x) for x in at) or 'none'} (absent at {', '.join(str(x) for x in dels if x not in at)})"))  # fmt: skip
    lines.append("Class presence (a node with singles): " + "; ".join(pres) + ".")
    fw = []  # where the matched singles of a class go at the next delay, within the tile
    for st in v.get("flows") or []:
        cm, cf = st.get("class_mass") or {}, st.get("class_flow") or {}
        for c0 in mine:
            out = {c1: m for c1, m in (cm.get(c0) or {}).items() if m > 0}
            tot = sum(out.values())
            to = [c1 for c1 in mine if out.get(c1, 0) >= 0.01 and out[c1] >= 0.05 * tot]
            if len(to) > 1 or (to and to[0] != c0):
                fw.append(f"{cshort(c0)} at {st['from']} → " + ", ".join(
                    f"{cshort(c1)} {100 * out[c1] / tot:.0f} %" + ("" if c1 == c0 else f" (= {100 * (cf.get(c1) or {}).get(c0, 0):.0f} % "
                    f"of the {cshort(c1)} singles at {st['to']})") for c1 in to))  # fmt: skip
    if len(mine) > 1:
        lines.append(f"Branching between {cshort(el)} and isotropic by the optimal transport between consecutive delays (per "
                     "class and delay: where its matched singles go at the next delay, as shares of all its matched singles, "
                     "other tiles' classes included; in brackets the share of the receiving class's singles that come from "
                     "it; only >= 5 % of them and >= 1 % of all singles; population flows, every shot is a different "
                     "particle): " + ("; ".join(fw) or "no singles go from one class to the other") + ".")  # fmt: skip
    pop = v.get("population")
    # no baseline singles: no comparison with it
    if pop and pop.get("classes") and not pop["baseline"]["n"]:
        lines.append(
            f"No baseline singles (the baseline: {pop.get('baseline_kind', 'intact')}; none labelled): the comparisons with the baseline are not available; compare the delays with each other only."
        )
    # a single's shape does not tell its origin; the class shares vs the baseline
    elif pop and pop.get("classes"):
        b0 = pop["baseline"]
        bname = " + ".join(str(x) for x in pop.get("baseline_columns", [])) or "none"
        lines.append(
            f"Class shares of all singles (the baseline = {bname}, {b0['n']} singles"
            + (", few: its comparisons are uncertain" if b0["n"] < 30 else "")
            + "): "
            + "; ".join(
                f"{cshort(c)}: baseline {100 * b0['shares'][c]['share']:.0f} %, by delay "
                + ", ".join(
                    f"{r['delay']} {100 * r['shares'][c]['share']:.0f} %" for r in pop["by_delay"]
                )
                for c in mine
                if c in b0["shares"]
            )
            + "."
        )
        sig = lambda x: (
            (" *" if x.get("ks_significant") and not x.get("few") else "")
            + (" (few)" if x.get("few") else "")
        )  # noqa: E731
        if el and (pop.get("by_sector") or {}).get(el):
            ko = (v.get("polygon") or {}).get("order") if pop.get("by_sector_symmetry") else None
            # another order's sector: the main order's |s_k| means nothing there
            if ko and (v["classes"].get(el) or {}).get("order") != ko:
                ko = None
            for what, key, f_, base in (
                ("aspect", "by_sector", ".2f", b0.get("median_aspect")),
                ("support area (px)", "by_sector_size", ".0f", b0.get("median_area")),
                *(
                    [
                        (
                            f"{ko}-fold symmetry |s{ko}|",
                            "by_sector_symmetry",
                            ".2f",
                            b0.get("median_symmetry"),
                        )
                    ]
                    if ko
                    else []
                ),
            ):
                rs = (pop.get(key) or {}).get(el) or []
                lines.append(f"Median {what} of the {cshort(el)} sector (its own singles and, weighted by the sector's "
                             f"share, the isotropic ones) by delay, against the same selection of the baseline "
                             f"({num(rs[0].get('baseline_median') if rs else base, f_)}): "
                             + ", ".join(f"{x['delay']} {num(x.get('median'), f_)}{sig(x)}" for x in rs if x.get("median") is not None)
                             + " (* = differs from the baseline beyond its noise level, Kolmogorov-Smirnov; few = < 10 "
                             "singles, pooled with the neighbouring delays for the test).")  # fmt: skip
        else:  # only isotropic singles: the whole tree's shifts
            lines.append(f"Median aspect and support area by delay against the baseline (aspect {num(b0.get('median_aspect'))}, "
                         f"area {num(b0.get('median_area'), '.0f')} px): " + ", ".join(
                             f"{r['delay']}: aspect {num(r.get('median_aspect'))}{sig(r)}, area {num((r.get('size') or {}).get('median'), '.0f')}"
                             f"{sig(r.get('size') or {})}" for r in pop["by_delay"] if not r["in_baseline"]) + " (* = differs from the baseline).")  # fmt: skip
        if "round" in cls:
            lines.append(f"Minimum share of particles that changed between isotropic and {ft['rest']} against the baseline "
                         "(|isotropic share - baseline|; in brackets the 95 % interval of the isotropic share's change, signed, "
                         "and the noise level = what the few singles alone give): "
                         + ", ".join(f"{r['delay']}: {100 * r['changed']:.0f} % {cword(r.get('direction', ''), ft)} "
                                     f"({fmt_ci(r)}; noise {100 * r.get('noise95', float('nan')):.0f} %)"
                                     for r in pop["by_delay"] if not r["in_baseline"]) + ".")  # fmt: skip
    rl = []  # the isotropic nodes linked (>= 20 % of their singles) to this tile's class at the neighbouring delays
    for n in v["classes"].get("round", {}).get("nodes", []) if el else []:
        ln = [l_ for l_ in n.get("links", []) if l_["connected"] and l_["class"] == el]
        if ln:
            rl.append(f"{n['delay']} (n {n['n']}): " + ", ".join(f"{'from' if l_['side'] == 'previous' else 'to'} "
                      f"{cshort(el)} at {l_['delay']} {100 * l_['share']:.0f} %" for l_ in ln))  # fmt: skip
    if rl:
        lines.append(
            f"Isotropic nodes linked by the optimal transport to {cshort(el)} nodes of the neighbouring delays (share "
            "of the isotropic node's singles): " + "; ".join(rl) + "."
        )
    system = (tree_guide() + "\n\nNow you comment on one tile of a delay tree. The image shows the tile as the Delay "
              "tree tab draws it: its lanes by aspect-ratio bin (most elongated on top; a regular polygon class has one) and the "
              "isotropic lane at the bottom "
              "(each isotropic node with the image chosen for this tile), columns = delays; each box is a node: its "
              "representative single (the image chosen in the tab, else the medoid), its number of singles n under the box, the border "
              "in the class's colour; ★ = an image chosen in the tab; lines = the optimal transport between "
              "nodes of consecutive delays (width by the share of the singles moved). Reconstructions are 2D projections in "
              "arbitrary contrast, the twin image is equivalent. Here you propose no actions and write no JSON; there is no "
              "'Current state': use only this image and the numbers below.")  # fmt: skip
    iso_ask = ("<the parent class: how the isotropic singles change over the delays (size, number) and when they turn "
               f"into {cshort(el)}; one to three sentences>" if iso["parent"] else
               f"<the isotropic singles in this tile: how many, and how they are joined to {cshort(el)} (from it, to it) "
               "over the delays; one or two sentences>") if el else "<how the isotropic singles change over the delays: size, aspect, number; when changes start; one to three sentences>"  # fmt: skip
    ask = ("\n".join(lines) + "\n\nDescribe the time dynamics of this tile in exactly this format (these headings "
           "only; written as below):\n"
           "Overall: <one or two sentences on the main tendency of this tile from 'intact' over the delays>\n"
           + "".join(x for x in ((f"{cshort(el)}: <how this class changes over the delays: shape, size (area), aspect "
                                  f"ratio{', its symmetry |s| (rounding off)' if v['classes'][el].get('family') == 'polygon' else ''}; "
                                  "when changes start; one to three sentences>\n" if el else ""),
                                 (f"Isotropic: {iso_ask}\n" if "round" in cls else ""))[:: -1 if iso["parent"] else 1])
           + ("Branching: <one or two sentences from the 'Branching' and 'Class presence' lines only: which class goes into "
              "which at which delay (with its shares) and when a class first appears or disappears; 'none' if none>\n"
              if len(mine) > 1 else "")
           + "Conversion: <one sentence on the class shares against the baseline and the minimum changed share: when they "
           "change, in which direction and by how much>\n"
           "Size: <one sentence on the size (support area) against the baseline, where it differs beyond the noise>\n"
           "Data: <one sentence on where the singles are too few to conclude>\n"
           "Many delays, sectors and descriptors are tested, each at 95 %, so a few isolated 'significant' marks are expected by "
           "chance: call a change real only when it is significant at consecutive delays (or at most of the late ones). "
           "Be specific about delays and numbers, cautious about uncertainty, and do not invent anything not supported by "
           "the image or the numbers.")  # fmt: skip
    return system, ask


def state_text(p):
    d = run_data(p["config"])
    lines = [f"configuration: {json.dumps(p['config'])}"]
    if d:
        keep, excl = selection_sets(p, d)
        lines.append(f"processing {p['config'].get('processing')} (steps 5–7, +), grouping {d['grouping']}: {len(d['keys'])} "
                     "hits; groups (id, hits, median <RF>q, name, category given by the VLM, status, default):")  # fmt: skip
        lines.append("default exclusion rule: the empty group -1 (no object in the reconstruction), the group -2 (hits without "
                     "excess photons over their run template: non-hits) and the groups above the largest gap in median <RF>q "
                     "(poor fits); the VLM category is not used by the rule")  # fmt: skip
        for g in d["summary"]["groups"]:
            nm = d["names"].get(g["group"], {})
            why = ("empty reconstruction" if g["group"] == -1 else "no excess photons over the run template (non-hit)"
                   if g["group"] == -2 else "<RF>q above the largest gap" if g["default_exclude"] else "kept")  # fmt: skip
            lines.append(f"  {g['group']}: {g['n']} hits, <RF>q {g['rq_fit_median']:.2f}, {nm.get('name', '-')}, "
                         f"{nm.get('category', '-')}, {'kept' if g['group'] in keep else 'excluded'}, "
                         f"default {why}")  # fmt: skip
        nl = read_labels(p["config"])
        lines.append(f"shot labels by the user: {len(nl)} ({sum(v == 1 for v in nl.values())} single, "
                     f"{sum(v == 0 for v in nl.values())} multiple, {sum(v == -1 for v in nl.values())} non-hit); "
                     f"recommendations: {'yes' if np.isfinite(d['p']).any() else 'not yet'}; "
                     f"hits queued for refinement: {len(p['selection'].get('refine', []))}")  # fmt: skip
    try:
        stv = status_view(p["config"])
        lines.append(
            "steps (state, reasons): "
            + "; ".join(
                f"{x['number']} {x['state']}{' (' + ', '.join(x['reasons']) + ')' if x['reasons'] else ''}"
                f"{' after ' + ', '.join(x['after']) if x.get('after') else ''}"
                for x in stv["steps"]
            )
        )
        lines.append(
            "steps to run now (Run the needed steps): "
            + (", ".join(f"{x['number']} ({x['mode']})" for x in stv["plan"]) or "none")
        )
    except Exception as e:  # noqa: BLE001
        lines.append(f"steps: unknown ({e})")
    lines.append("jobs: " + "; ".join(f"{j['id']} {'running' if j['running'] else 'rc ' + str(j['returncode'])}"
                                      for j in job_list()[:6]))  # fmt: skip
    st = VIEW.status() if VIEW else {"status": "idle"}
    rs = ", ".join(f"{r['series']} run {r['run']}" for r in st.get("runs", [])[:8])
    lines.append(f"run viewer: {st.get('status')} {rs}")
    return "\n".join(lines)


THINK_BUDGET = {
    "low": 512,
    "medium": 2048,
    "high": 8192,
}  # thinking tokens per effort; Qwen3.5 itself has
# only thinking on / off, so the effort is a budget: the thinking is closed when it runs out (Qwen's budget phrase)
THINK_CLOSE = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"


RUNLOG: dict = {}  # csv path -> {"sheet_rows", "info"} of the last reading


def runlog_csv(cfg: dict, sheet: str) -> str:
    """The CSV of a sheet: <gs_csv_dir or <data dir>/run_logs>/<sheet>.csv (inside the configured directories)."""
    if not sheet:
        raise ValueError("no sheet chosen")
    d = os.path.expanduser(cfg.get("gs_csv_dir") or os.path.join(D(cfg), "run_logs"))
    out = os.path.join(d, f"{re.sub(r'[^A-Za-z0-9_.@-]+', '_', sheet)}.csv")
    inside_root(out, cfg)
    return out


def runlog_meta(csv_path: str) -> dict:
    f = csv_path + ".meta.json"
    return json.load(open(f)) if os.path.exists(f) else {}


def runlog_flags(cfg: dict, keys) -> dict:
    """{"<series>|<run>": [flags]}: DIR_NOT_EXIST (no raw directory, checked now with the detector code), RAW_CORRUPTED
    (step 1's unreadable files, index_problems.json; step 3's failed runs, problems.txt of the cache)."""
    from workbench.lib import paths as P

    set_detector(cfg)
    det, raw = P.detector(), os.pathsep.join(as_list(cfg["raw_dir"]))
    bad = {}
    f = os.path.join(D(cfg), "index_problems.json")
    for k, v in (json.load(open(f)) if os.path.exists(f) else {}).items():
        if v == "RAW_CORRUPTED":
            bad.setdefault(k, set()).add(v)
    f = os.path.join(C(cfg), "problems.txt")
    for line in open(f).read().splitlines() if os.path.exists(f) else []:
        m = re.match(r"^(\S+) (\d+): (FAILED|TIMEOUT|unreadable)", line)
        if m:
            bad.setdefault(f"{m.group(1)}|{int(m.group(2))}", set()).add("RAW_CORRUPTED")
    out = {}
    for k in keys:
        fn, run = k.rsplit("|", 1)
        fl = set(bad.get(k, ()))
        if det.run_dir(raw, fn, int(run)) is None:
            fl.add("DIR_NOT_EXIST")
        if fl:
            out[k] = sorted(fl)
    return out


def _gs_auth(cfg: dict) -> str:
    key = cfg.get("gs_key") or ""
    if not key:
        raise ValueError("set the service-account key file first")
    if not os.path.isfile(key):
        raise ValueError(f"the key file {key} does not exist")
    return key


def runlog_lists(cfg: dict) -> dict:
    """The spreadsheets the account sees and the sheets of the configured document (with the tracked sheets' state)."""
    from workbench import sheets as GS

    key = _gs_auth(cfg)
    out = {
        "account": GS.account_email(key),
        "documents": GS.list_documents(key),
        "sheets": [],
        "last_update": None,
    }
    if cfg.get("gs_document"):
        out.update(GS.list_sheets(key, cfg["gs_document"]))
    return out


def runlog_tracked(cfg: dict) -> list[dict]:
    """The tracked sheets: CSV, its runs, the last update (ours) and the document's last edit then."""
    out = []
    for sh in as_list(cfg.get("gs_sheets")):
        f = runlog_csv(cfg, sh)
        m = runlog_meta(f)
        n = sum(1 for _ in open(f)) - 1 if os.path.exists(f) else None
        pend = None
        if f in RUNLOG:  # read in this session: what saving would change
            try:
                pend = runlog_table(cfg, sh, read_sheet=False)["pending"]
            except Exception as e:  # noqa: BLE001
                pend = {"error": str(e)}
        out.append({"sheet": sh, "csv": f, "runs": n, "updated": m.get("written_at"), "read": m.get("read_at"),
                    "doc_update": m.get("doc_update"), "in_run_logs": f in as_list(cfg.get("run_log")), "pending": pend})  # fmt: skip
    return out


def runlog_table(cfg: dict, sheet: str, read_sheet: bool) -> dict:
    """A sheet's table: the sheet (read now, or the last reading; else the CSV only) merged with its CSV."""
    from workbench import sheets as GS

    out = runlog_csv(cfg, sheet)
    info = {}
    if read_sheet:
        key = _gs_auth(cfg)
        if not cfg.get("gs_document"):
            raise ValueError("choose the spreadsheet (document) first")
        rows, info = GS.read_sheet(key, cfg["gs_document"], sheet, log_cols(cfg))
        info.update(account=GS.account_email(key), read_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        RUNLOG[out] = {"sheet_rows": rows, "info": info}
    sheet_rows = (RUNLOG.get(out) or {}).get("sheet_rows")
    keys = [GS.key_of(r["series"], r["run"]) for r in (sheet_rows or [])] + list(
        GS.read_csv(out, log_cols(cfg))
    )
    cached = lambda fn, run: os.path.exists(os.path.join(C(cfg), f"{fn}_{int(float(run)):05d}.h5"))  # noqa: E731
    rows = GS.table(sheet_rows, out, runlog_flags(cfg, set(keys)), cached, log_cols(cfg))
    pend = GS.pending(rows, out, log_cols(cfg))
    for r in rows:
        r["pending"] = pend["rows"].get(r["key"])
    if read_sheet:  # the reading's times (the CSV itself is written only by Save)
        meta = {**runlog_meta(out), "document": cfg.get("gs_document"), "sheet": sheet, "read_at": info.get("read_at"),
                "doc_update": info.get("last_update")}  # fmt: skip
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".meta.json.tmp", "w") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(out + ".meta.json.tmp", out + ".meta.json")
    return {"sheet": sheet, "csv": out, "exists": os.path.isfile(out), "from_sheet": sheet_rows is not None,
            "pending": {k: v for k, v in pend.items() if k != "rows"},
            "info": (RUNLOG.get(out) or {}).get("info", info), "rows": rows, "meta": runlog_meta(out),
            "in_run_logs": out in as_list(cfg.get("run_log"))}  # fmt: skip


def log_cols(cfg: dict) -> dict:
    """The run-log column names of the configuration: {series, run, fluence, delay}."""
    return {f: cfg.get(f"log_col_{f}") for f in ("series", "run", "fluence", "delay")}


def runlog_write(cfg: dict, sheet: str, write: dict, clear: list) -> dict:
    """Write a sheet's CSV from its table (the chosen rows; Log cleared for ``clear``), add it to the run logs and the
    tracked sheets; the times in <csv>.meta.json."""
    from workbench import sheets as GS

    t = runlog_table(cfg, sheet, read_sheet=False)
    res = GS.write_csv(
        t["rows"], t["csv"], write, set(clear), from_sheet=t["from_sheet"], cols=log_cols(cfg)
    )
    res["changed_values"] = sum(
        1 for r in t["rows"] if r["status"] == "changed" and write.get(r["key"], r["write"])
    )
    meta = {**runlog_meta(t["csv"]), "document": cfg.get("gs_document"), "sheet": sheet,
            "written_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
    if t["from_sheet"]:
        meta.update(saved_read_at=t["info"].get("read_at"))  # the reading the saved CSV is based on
    with open(t["csv"] + ".meta.json.tmp", "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(t["csv"] + ".meta.json.tmp", t["csv"] + ".meta.json")

    def upd(q_):
        c = q_["config"]
        same = lambda x: os.path.realpath(os.path.expanduser(str(x))) == os.path.realpath(t["csv"])  # noqa: E731
        if not any(same(x) for x in as_list(c.get("run_log"))):
            c["run_log"] = as_list(c.get("run_log")) + [t["csv"]]
            res["added_to_run_logs"] = True
        if sheet not in as_list(c.get("gs_sheets")):
            c["gs_sheets"] = as_list(c.get("gs_sheets")) + [sheet]

    update_project(upd)
    return {**res, "meta": meta}


def runlog_update(cfg: dict, sheets: list) -> list[dict]:
    """Read sheets again (a new one is tracked): nothing is written; per sheet what saving would change."""
    out = []
    for sh in sheets:
        t = runlog_table(cfg, sh, read_sheet=True)
        st = collections.Counter(r["status"] for r in t["rows"])
        out.append({"sheet": sh, "csv": t["csv"], "pending": t["pending"], "runs": len(t["rows"]), "new": st.get("new", 0),
                    "changed": st.get("changed", 0), "flagged": sum(1 for r in t["rows"] if r["flags"]),
                    "read_at": t["info"].get("read_at"), "doc_update": t["info"].get("last_update")})  # fmt: skip

    def upd(q_):
        c = q_["config"]
        c["gs_sheets"] = as_list(c.get("gs_sheets")) + [
            sh for sh in sheets if sh not in as_list(c.get("gs_sheets"))
        ]

    update_project(upd)
    return out


def chat(p, message, history, group_image=None, thinking=False, effort="low", subject_text=""):
    """One assistant answer. ``thinking``: Qwen3.5's thinking mode (sampled as Qwen recommends: temperature 1.0,
    top_p 0.95, top_k 20) for at most THINK_BUDGET[effort] tokens, then the JSON answer (greedy); off (the default):
    greedy, no thinking."""
    import torch
    from PIL import Image

    proc, model, dev = vlm(p["config"])
    sysmsg = SYSTEM % (open(GUIDE).read(), "\n".join(f"- {k}: {v}" for k, v in ACTIONS.items()))
    msgs = [
        {
            "role": "system",
            "content": [{"type": "text", "text": sysmsg + "\n\nCurrent state:\n" + state_text(p)}],
        }
    ]
    for h in history_window(history):  # your facts (e.g. the experiment's) stay in view longer
        msgs.append({"role": h["role"], "content": [{"type": "text", "text": h["text"]}]})
    content = [{"type": "text", "text": (subject_text + "\n\n" if subject_text else "") + message}]
    if group_image is not None:
        content = [
            {"type": "image", "image": Image.open(io.BytesIO(group_image)).convert("RGB")}
        ] + content
    msgs.append({"role": "user", "content": content})
    pre = '{"reply": "'  # the answer starts in the JSON format (the model continues it)
    imgs = [c["image"] for m_ in msgs for c in m_["content"] if c.get("type") == "image"]
    think, info = "", {"thinking": bool(thinking)}
    t0 = time.time()
    if VLM.get("engine") == "vllm":  # the same text, images and sampling on the vLLM server
        text = proc.apply_chat_template(
            msgs, enable_thinking=bool(thinking), tokenize=False, add_generation_prompt=True
        )
        if thinking:
            budget = THINK_BUDGET.get(effort, THINK_BUDGET["low"])
            o = vllm_generate([{"prompt": text, "images": imgs, "max_tokens": budget, "temperature": 1.0, "top_p": 0.95,
                                "top_k": 20, "stop": ["</think>"]}])[0]  # fmt: skip
            vlm_check()
            n_think, think = o["n_tokens"], o["text"]
            cut = "</think>" not in think
            think = think.split("</think>")[0]
            text = text + think + (THINK_CLOSE if cut else "</think>\n\n")
            info.update(effort=effort, budget=budget, thinking_tokens=n_think, budget_reached=cut,
                        thinking_seconds=round(time.time() - t0, 1))  # fmt: skip
        out = vllm_generate([{"prompt": text + pre, "images": imgs, "max_tokens": VLM_MAX_TOKENS}])[
            0
        ]["text"]
        vlm_check()
        txt = re.sub(r"<think>.*?</think>", "", pre + out, flags=re.S).strip()
        info["seconds"] = round(time.time() - t0, 1)
        return {**parse_answer(txt), "raw": txt, "think": think.strip(), **info}
    with CM.GPU_LOCK:
        text = proc.apply_chat_template(
            msgs, enable_thinking=bool(thinking), tokenize=False, add_generation_prompt=True
        )
        if thinking:  # the template opened "<think>"; think until "</think>" or the budget
            budget = THINK_BUDGET.get(effort, THINK_BUDGET["low"])
            inp = proc(text=[text], images=imgs or None, return_tensors="pt").to(dev)
            with torch.no_grad():
                o = model.generate(**inp, max_new_tokens=budget, do_sample=True, temperature=1.0, top_p=0.95, top_k=20,
                                   stop_strings=["</think>"], tokenizer=proc.tokenizer, stopping_criteria=vlm_stopper())  # fmt: skip
            vlm_check()
            n_think = int(o.shape[1] - inp["input_ids"].shape[1])
            think = proc.tokenizer.decode(
                o[0, inp["input_ids"].shape[1] :], skip_special_tokens=True
            )
            cut = "</think>" not in think
            think = think.split("</think>")[0]
            text = text + think + (THINK_CLOSE if cut else "</think>\n\n")
            info.update(effort=effort, budget=budget, thinking_tokens=n_think, budget_reached=cut,
                        thinking_seconds=round(time.time() - t0, 1))  # fmt: skip
        inp = proc(text=[text + pre], images=imgs or None, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model.generate(
                **inp,
                max_new_tokens=VLM_MAX_TOKENS,
                do_sample=False,
                stopping_criteria=vlm_stopper(),
            )
        vlm_check()
    txt = pre + proc.tokenizer.decode(o[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    info["seconds"] = round(time.time() - t0, 1)
    return {**parse_answer(txt), "raw": txt, "think": think.strip(), **info}


HISTORY_CHARS = 16000  # the conversation passed to the assistant (was its last 6 messages)


def history_window(history) -> list:
    """The latest messages of the conversation, at most HISTORY_CHARS characters (whole messages)."""
    out, n = [], 0
    for h in reversed(history or []):
        n += len(str(h.get("text", "")))
        if n > HISTORY_CHARS and out:
            break
        out.append(h)
    return out[::-1]


def parse_answer(txt: str) -> dict:
    """{"reply", "actions"} from the VLM's JSON answer; lenient: a reply with unescaped line breaks or quotes still
    gives its text, and the actions list is read on its own."""
    js = None
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            js = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            js = None
    if js is None:
        acts = []
        ma = re.search(r'"actions"\s*:\s*(\[.*\])\s*\}?\s*$', txt, re.S)
        if ma:
            try:
                acts = json.loads(ma.group(1))
            except Exception:  # noqa: BLE001
                acts = [
                    json.loads(x)
                    for x in re.findall(r'\{[^{}]*"type"[^{}]*\}', ma.group(1))
                    if _is_json(x)
                ]
        mr = re.search(r'"reply"\s*:\s*"(.*?)"\s*,\s*"actions"', txt, re.S)
        if mr:
            reply = mr.group(1)
        else:  # no actions part: the reply up to the end, without a closing '"}'
            mr = re.search(r'"reply"\s*:\s*"(.*)', txt, re.S)
            reply = re.sub(r'"\s*\}\s*$', "", mr.group(1)) if mr else txt
        reply = reply.replace("\\n", "\n").replace('\\"', '"')
        js = {"reply": reply, "actions": acts}
    acts = [x for x in js.get("actions", []) if isinstance(x, dict) and x.get("type") in ACTIONS]
    return {"reply": str(js.get("reply", txt)), "actions": acts}


def _is_json(x: str) -> bool:
    try:
        json.loads(x)
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------- the assistant's subjects ----------
INFO_CHARS = 4000  # your messages passed on as information (the latest kept)
INFO_HEAD = ("Information and requests from the user in this conversation, in their own words (use them where they help "
             "and do not contradict the image and the numbers; when the program computed a scale below, give every size "
             "both in px and in nm with it (e.g. '195 px^2 (4345 nm^2)'), and never compute the scale yourself; assume "
             "nothing they do not state):\n")  # fmt: skip


def user_texts(history, message="") -> list:
    xs = [str(h.get("text", "")).strip() for h in history or [] if h.get("role") == "user"] + [
        str(message or "").strip()
    ]
    return [x for x in xs if x]


_NUM = r"(\d+(?:\.\d+)?)"
_LEN = {
    "nm": 1e-9,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
    "micron": 1e-6,
    "microns": 1e-6,
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
}


def experiment_scale(cfg, texts) -> str:
    return _scale(cfg, texts)[0]


def px_to_nm(text: str, dx_nm: float) -> str:
    """Every size in px of a VLM text also in nm: "195 px^2" -> "195 px^2
    (4326 nm²)", "22 px" -> "22 px (104 nm)"; a value already followed by nm left as it is."""
    fmt = lambda v: f"{v:.0f}" if v >= 100 else f"{v:.3g}"  # noqa: E731

    def area(m):
        return m.group(0) + f" ({fmt(float(m.group(1)) * dx_nm**2)} nm²)"

    def length(m):
        return m.group(0) + f" ({fmt(float(m.group(1)) * dx_nm)} nm)"

    text = re.sub(r"(\d+(?:\.\d+)?)\s*px(?:\^2|²)(?!\s*\(?\s*[\d.]+\s*nm)", area, text)
    return re.sub(r"(\d+(?:\.\d+)?)\s*px\b(?!\s*(?:\^|²|\(?\s*[\d.]+\s*nm))", length, text)


def _scale(cfg, texts) -> tuple:
    """The real-space scale from the experiment's facts in your messages: the photon energy (keV / eV), the sample-to-detector distance and the detector pixel size (the
    latest value of each; the binning the processing's, the pattern the model sees). "" if one is missing."""
    t = " ".join(texts)
    e = re.findall(_NUM + r"\s*(keV|eV)\b", t)
    z = re.findall(r"(?:distance|\bz\b)[^0-9]{0,40}?" + _NUM + r"\s*(mm|cm|m)\b", t, flags=re.I)
    px = re.findall(r"pixel[^0-9]{0,40}?" + _NUM + r"\s*(µm|μm|um|microns?|mm)", t, flags=re.I)
    if not (e and z and px):
        return "", None
    ek = float(e[-1][0]) / (1000.0 if e[-1][1] == "eV" else 1.0)
    zm, pm = float(z[-1][0]) * _LEN[z[-1][1].lower()], float(px[-1][0]) * _LEN[px[-1][1].lower()]
    if not (ek > 0 and zm > 0 and pm > 0):
        return "", None
    d = run_data(cfg)
    b = int(d["binning"]) if d else b0_of(cfg)
    bs = re.findall(r"binning[^0-9]{0,15}(\d+)", t, flags=re.I)
    lam = 1.23984e-9 / ek
    dx = lam * zm / (512 * pm * b)
    return (f"Computed by the program from the user's messages (use these numbers; do not compute them again): photon "
            f"energy {ek:g} keV, wavelength {lam * 1e9:.4g} nm; distance {zm:g} m; detector pixel {pm * 1e6:g} um; binning "
            f"{b} (the processing's{f'; the user wrote {bs[-1]}' if bs and int(bs[-1]) != b else ''}): one reconstruction "
            f"pixel = {dx * 1e9:.3g} nm, the 64-pixel window = {64 * dx * 1e9:.3g} nm, 1 px^2 = {(dx * 1e9) ** 2:.3g} nm^2, "
            f"so 100 px^2 = {100 * (dx * 1e9) ** 2:.3g} nm^2 (a length L px = L x {dx * 1e9:.3g} nm).", dx * 1e9)  # fmt: skip


def user_info(history, message="", cfg=None) -> str:
    """Your messages of the conversation (oldest first), at most INFO_CHARS characters (the latest kept), and the
    real-space scale computed from them (``cfg`` given)."""
    out, n = [], 0
    for x in reversed(user_texts(history, message)):
        if n + len(x) > INFO_CHARS:
            break
        out.append(x)
        n += len(x)
    sc = experiment_scale(cfg, user_texts(history, message)) if cfg is not None else ""
    return "\n".join(f"- {x}" for x in reversed(out)) + (f"\n{sc}" if sc else "")


_REPS: dict = {}


def group_reps(cfg, cases: bool = False):
    """The groups' representatives of the configured grouping (name_groups.py --reps-to: in a process of its own;
    sklearn's PCA crashed in the GUI's process beside torch's threads), kept until the grouping changes:
    (group per quality.csv row, rq_fit, the min-cut views, {group: the representatives' rows})."""
    out, gd = PD(cfg), GD(cfg)
    src = f"{gd}/cases_groups.csv" if cases else f"{gd}/groups.csv"
    if cases and not os.path.exists(src):
        raise ValueError("no per-case groups yet: run step 7b (Groups: 'Run per-case grouping')")
    key = (
        gd,
        cases,
        *(
            os.path.getmtime(f)
            for f in (src, f"{gd}/groups.csv", f"{out}/quality.csv", f"{out}/view.npy")
        ),
    )
    if _REPS.get(cases, {}).get("key") != key:
        os.makedirs(LOGS, exist_ok=True)
        f = os.path.join(LOGS, f"assistant_reps{'_cases' if cases else ''}.npz")
        cmd = [PY, "-m", "workbench.steps.name_groups", "--name", cfg.get("processing") or "main", "--grouping",
               os.path.basename(gd), "--reps-to", f] + (["--cases"] if cases else [])  # fmt: skip
        r = subprocess.run(
            cmd,
            cwd=REPO,
            env={**os.environ, **job_env(cfg), "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
        )
        if r.returncode:
            raise RuntimeError(f"the groups' representatives: {r.stderr.strip()[-600:]}")
        z = np.load(f)
        reps = {(str(g) if cases else int(g)): ix[ix >= 0] for g, ix in zip(z["groups"], z["idx"])}
        _REPS[cases] = {
            "key": key,
            "val": (z["lab"], z["rq"], np.load(f"{out}/view.npy", mmap_mode="r"), reps),
        }
    return _REPS[cases]["val"]


def group_panel(cfg, g) -> bytes:
    """A group's 4 x 4 panel of its representatives, as the naming shows it to the VLM (PNG)."""
    from workbench.steps import name_groups as NG

    lab, rq, rec, reps = group_reps(cfg)
    if int(g) not in reps:
        raise ValueError(
            f"no group {g} with representatives in this grouping (groups -1 and -2 are not grouped)"
        )
    buf = io.BytesIO()
    NG.panel(rec, reps[int(g)]).save(buf, format="PNG")
    return buf.getvalue()


def groups_overview(cfg, per=4, tile=96, gap=4) -> bytes:
    """Every group's first representatives in a row, its id and size at the left (PNG; the assistant's view of all groups)."""
    from PIL import Image, ImageDraw

    from workbench.steps.grouping import prepare

    lab, rq, rec, reps = group_reps(cfg)
    gs = list(reps)
    lw = 110
    im = Image.new(
        "RGB", (lw + per * (tile + gap) + gap, len(gs) * (tile + gap) + gap), (40, 40, 40)
    )
    dr = ImageDraw.Draw(im)
    for r, g in enumerate(gs):
        x = prepare(rec[reps[g][:per]])
        y0 = gap + r * (tile + gap)
        dr.text(
            (6, y0 + tile // 2 - 12), f"group {g}\nn {int((lab == g).sum())}", fill=(255, 255, 255)
        )
        for j in range(len(x)):
            t = (
                Image.fromarray((x[j] * 255).astype(np.uint8))
                .resize((tile, tile), Image.BILINEAR)
                .convert("RGB")
            )
            im.paste(t, (lw + gap + j * (tile + gap), y0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def assistant_subjects(cfg) -> list:
    """What the assistant can be shown: [{"subject": {...}, "text": label}] (a hit: the hit shown in Hits, by the page)."""
    out = [{"subject": {"kind": "hit"}, "text": "the hit shown in Hits"}]
    d = run_data(cfg)
    if d is not None:
        out.append({"subject": {"kind": "groups"}, "text": "all groups"})
        for g in d["summary"]["groups"]:
            if g["group"] >= 0:
                nm = d["names"].get(g["group"], {}).get("name")
                out.append(
                    {
                        "subject": {"kind": "group", "group": g["group"]},
                        "text": f"group {g['group']}" + (f" · {nm}" if nm else ""),
                    }
                )
    tf = os.path.join(PD(cfg), "delay_tree", "tree.json")
    if os.path.exists(tf):
        tj = json.load(open(tf))
        if (tj.get("intact") or {}).get("panels"):
            out.append(
                {
                    "subject": {"kind": "tree", "tile": "intact"},
                    "text": "delay tree: intact singles (shape and orientation)",
                }
            )
        fl = sorted(tj.get("fluences", {}), key=float)
        if len(fl) > 1:
            out.append(
                {
                    "subject": {"kind": "tree", "tile": "fluences"},
                    "text": "delay tree: the fluence dependence",
                }
            )
        for f in fl:
            v = tj["fluences"][f]
            if tj.get("intact_only") or all(x == "intact" for x in v.get("delays", [])):
                continue
            if (v.get("population") or {}).get("classes"):
                out.append(
                    {
                        "subject": {"kind": "tree", "fluence": f, "tile": "population"},
                        "text": f"delay tree, fluence {f}: shape, size and flows",
                    }
                )
            for tc in tree_tiles(v):
                out.append(
                    {
                        "subject": {"kind": "tree", "fluence": f, "tile": tc},
                        "text": f"delay tree, fluence {f}: {cshort(tc)}",
                    }
                )
    return out


COMMENT_STYLE = (  # the comments were hard to read and followed every noisy point
    "\n\nHow to write it (it is shown as formatted text):\n"
    "- Put each heading of the format on its own line ('Heading: ...'), with a blank line between sections.\n"
    "- Under a heading, give two or more points as '- ' bullets, one per line; keep sentences short.\n"
    "- Where you compare several delays, classes, sectors or fluences, add one compact Markdown table under that "
    "heading (a header row, then a '|---|' row; at most 6 columns, e.g. | delay | median aspect | median area (px) | "
    "share |; numbers with 2-3 significant digits; only the delays that show the trend: the baseline, the onset, the "
    "plateau or the end).\n"
    "- Experimental data are noisy: describe the general flow over the delays (when the change starts, how it "
    "proceeds, where it levels off), e.g. 'falls from 3.0 (baseline) to about 2.3 at 20-40 ps and stays there', not "
    "every rise and fall. A single delay that departs from its neighbours, or one with few singles, is noise unless "
    "the following delays confirm it; say 'not resolved' rather than over-reading it."
)


def tree_subject(cfg, subj, info=None):
    """(system, request, image, stamp) of a delay-tree comment (its prompts and image); ``info``: your
    information and requests, appended to the request; stamp: {fluence, tile, reps_sig, tree_time} for saving it."""
    rd = os.path.join(PD(cfg), "delay_tree")
    d = need_data(cfg)
    t_tree = os.path.getmtime(
        f"{rd}/tree.json"
    )  # the tree the comment sees (a rebuild meanwhile makes it stale)
    tj = tree_with_reps(cfg, json.load(open(f"{rd}/tree.json")), d)
    tile = subj.get("tile")
    if tile == "intact":  # the intact singles' shape and orientation, a comment of its own
        if not (tj.get("intact") or {}).get("panels"):
            raise ValueError(
                "no intact singles in this tree: label some in Hits (or, for a tree built before this "
                "comment existed, build it again)"
            )
        (system, ask), img, fl, sig = intact_comment(cfg, tj), intact_image(tj), INTACT_KEY, None
    elif tile == "fluences":  # the fluence dependence (two fluences or more)
        if len(tj["fluences"]) < 2:
            raise ValueError("the fluence dependence needs the trees of two fluences or more")
        (system, ask), img, fl, sig = fluence_comment(cfg, tj), fluence_image(tj), FLU_KEY, None
    else:
        fl = str(subj["fluence"])
        # no pumped delay to describe
        if tj.get("intact_only") or all(
            x == "intact" for x in tj["fluences"][fl].get("delays", [])
        ):
            raise ValueError("only intact singles in this tree: no pumped delays for a tile or population comment; label "
                             "pumped singles in Hits and build the tree again (the intact singles have their own comment)")  # fmt: skip
        v = tj["fluences"][fl]
        if tile == "population":  # the comment on the population panels
            if not (v.get("population") or {}).get("classes"):
                raise ValueError(
                    f"fluence {fl}: no population statistics in this tree (build it again)"
                )
            if not v["population"]["baseline"]["n"]:
                raise ValueError(f"fluence {fl}: no baseline singles (the baseline: {v['population'].get('baseline_kind', 'intact')}): "
                                 "label intact (or delay ≤ 0) singles in Hits, or choose another baseline (Configuration), then "
                                 "build the tree again")  # fmt: skip
            (system, ask), img, sig = population_comment(cfg, tj, fl, v), population_image(v), None
        else:
            if tile not in tree_tiles(v):
                raise ValueError(f"no tile {tile!r} in fluence {fl}")
            (system, ask), img, sig = (
                tree_tile_prompt(cfg, tj, fl, v, tile),
                tree_image(cfg, d, v, [tile]),
                v["reps_sig_tiles"].get(tile),
            )
    ask += COMMENT_STYLE
    if info:
        ask += "\n\n" + INFO_HEAD + info
    return system, ask, img, {"fluence": fl, "tile": tile, "reps_sig": sig, "tree_time": t_tree}


def object_size(img) -> dict:
    """The main object of a reconstruction (realspace.main_region, as the delay tree's descriptors): its support area
    (px) and its extents along its long and short axes (px; the intensity-weighted second moments' axes)."""
    from workbench.lib.realspace import main_region

    x = np.clip(np.asarray(img, np.float64), 0, None)
    m = main_region(x[None])[0]
    w = x * m
    if w.sum() <= 0:
        return {}
    yy, xx = np.nonzero(m)
    t = w[yy, xx]
    cy, cx = (t * yy).sum() / t.sum(), (t * xx).sum() / t.sum()
    cov = np.cov(np.stack([xx - cx, yy - cy]), aweights=t)
    ev, vec = np.linalg.eigh(cov)
    ext = [float(np.ptp(np.stack([xx - cx, yy - cy]).T @ vec[:, k]) + 1) for k in (1, 0)]
    return {"area": int(m.sum()), "long": ext[0], "short": ext[1]}


def subject_context(cfg, subj) -> tuple:
    """(image PNG or None, text) of what the assistant is shown for a question."""
    k = (subj or {}).get("kind")
    if k == "group":
        g = int(subj["group"])
        d = need_data(cfg)
        lab, rq, rec, reps = group_reps(cfg)
        nm = d["names"].get(g, {})
        return group_panel(cfg, g), (
            f"The attached image: 16 representative reconstructions of group {g} ({int((lab == g).sum())} hits, median fitted "
            f"<RF>q {np.nanmedian(rq[lab == g]):.2f}{', named ' + repr(nm['name']) if nm.get('name') else ''}): the half of the group "
            "nearest its mean in the grouping's feature space, of these the best fitted; each tile the 64 x 64 pixel "
            "reconstruction window (min-cut placement), scaled to its own maximum; a tile and its 180-degree-rotated copy are "
            "equivalent (twin image).")  # fmt: skip
    if k == "groups":
        lab, rq, rec, reps = group_reps(cfg)
        return groups_overview(cfg), (
            "The attached image: one row per group (its id and size at the left), each with its first 4 representatives "
            "(the best fitted of those nearest the group's mean); each tile the 64 x 64 pixel reconstruction window, scaled "
            "to its own maximum.")  # fmt: skip
    if k == "hit":
        key = check_key(subj.get("key"))
        d = need_data(cfg)
        h = hit_at(cfg, key, int(d["binning"]))
        i, lab = d["pos"][tuple(key.split("|"))], read_labels(cfg).get(key)
        fl, de = d["case"][i]
        pat = np.log1p(
            np.where(h["ok"], np.clip(h["sub"], 0, None), 0)
        )  # the pattern on a log scale, the image linear
        sz = object_size(
            h["view"]
        )  # measured by the program (the VLM's own pixel counts were wrong)
        szt = (f" Measured by the program on the reconstruction's main object: support area {sz['area']} px^2, extent along "
               f"its long axis {sz['long']:.0f} px, along its short axis {sz['short']:.0f} px (of the 64 x 64 window; use "
               "these numbers, do not count pixels yourself).") if sz else ""  # fmt: skip
        return png([pat, h["view"]], ncol=2, size=256), (
            f"The attached image: hit {key} (fluence {fl:g}, delay {de:g}, group {int(d['group'][i])}, fitted <RF>q {h['q']['rq']:.2f}, "
            f"<D>q {h['q']['dq']:.2f}, your label {LABEL_TEXT.get(lab, 'none').lower()}): left its "
            "background-subtracted diffraction pattern on the measured bins (log grey, log(1 + photons) scaled to its maximum; "
            "masked bins black), right the model's reconstruction (the 64 x 64 pixel window, min-cut placement, linear grey; "
            "shown 4 x enlarged)." + szt)  # fmt: skip
    if k == "tree":
        system, ask, img, _ = tree_subject(cfg, subj)
        about = re.sub(
            r"\s*Here you propose no actions.*$",
            "",
            system[len(tree_guide()) :].strip(),
            flags=re.S,
        )
        return img, ("About the attached image (as for its comment): " + about.replace("Now you comment on", "It shows")
                     + "\n\nIts numbers:\n" + ask.split("\n\nDescribe ")[0])  # fmt: skip
    return None, ""


def assistant_comment(cfg, body, progress=None) -> dict:
    """The comment on a delay-tree subject with your information:
    not saved; the answer carries the save_comment action (saved on Apply, with the tree it saw)."""
    progress and progress("writing the comment")
    info = user_info(body.get("history"), body.get("message"), cfg)
    system, ask, img, stamp = tree_subject(cfg, body["subject"], info)
    txt = vlm_generate(cfg, system, ask, img)
    dx = _scale(cfg, user_texts(body.get("history"), body.get("message")))[1]
    if dx:  # the sizes also in nm, by the program
        txt = px_to_nm(txt, dx)
    act = {"type": "save_comment", **stamp, "text": txt}
    assist_add("assistant", "comment", txt, action=act)
    return {"text": txt, "action": act}


def assistant_names(cfg, body, progress=None) -> dict:
    """The group names by the in-process VLM (name_groups.py's prompt and representatives) with your information: not saved; the answer
    carries the set_group_names action (names.json on Apply)."""
    import torch

    from workbench.steps import name_groups as NG

    info = user_info(body.get("history"), body.get("message"), cfg)
    mode = (
        body.get("mode") or "groups"
    )  # "groups", "case" (body["case"] "fluence,delay") or "cases"
    progress and progress("the groups' representatives")
    lab, rq, rec, reps = group_reps(cfg, cases=mode != "groups")
    vlm_check()
    if mode == "case":
        fl, dl = (float(x) for x in str(body["case"]).split(","))
        reps = {k: v for k, v in reps.items() if k.startswith(f"{fl:g},{dl:g},")}
        if not reps:
            raise ValueError(f"no per-case groups of the case {fl:g}, {dl:g} (step 7b)")
    ask = NG.prompt(info)
    proc, model, dev = vlm(cfg)
    rows, items = [], list(reps.items())
    tok = proc.tokenizer
    for b0 in range(0, len(items), NAME_BATCH):  # several groups per generation
        vlm_check()
        part = items[b0 : b0 + NAME_BATCH]
        progress and progress(f"groups {b0 + 1}-{b0 + len(part)} of {len(items)}")
        texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ask}]}],
                                          enable_thinking=False, tokenize=False, add_generation_prompt=True) for _ in part]  # fmt: skip
        imgs = [NG.panel(rec, idx).convert("RGB") for _, idx in part]
        t1 = time.time()
        if VLM.get("engine") == "vllm":  # one request per group, run together on the vLLM server
            outs = [
                o_["text"]
                for o_ in vllm_generate(
                    [
                        {"prompt": t_, "images": [i_], "max_tokens": 512}
                        for t_, i_ in zip(texts, imgs)
                    ]
                )
            ]
        else:
            with CM.GPU_LOCK:
                side, tok.padding_side = tok.padding_side, "left"
                try:
                    inp = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(dev)
                finally:
                    tok.padding_side = side
                # never padded: the same prompt and panel size
                if "attention_mask" in inp and not bool(inp["attention_mask"].all()):
                    raise RuntimeError(
                        "the naming prompts differ in length (padding would change the answers)"
                    )
                with torch.no_grad():
                    o = model.generate(
                        **inp, max_new_tokens=512, do_sample=False, stopping_criteria=vlm_stopper()
                    )
            outs = [
                tok.decode(o[k, inp["input_ids"].shape[1] :], skip_special_tokens=True)
                for k in range(len(part))
            ]
        vlm_check()
        sec = (time.time() - t1) / len(part)
        for k, (g, idx) in enumerate(part):
            txt = outs[k]
            if mode == "groups":
                rows.append(NG.answer_row(g, lab, rq, idx, txt, sec))
            else:  # a per-case group: "fluence,delay,group"
                fl_, dl_, gg = g.split(",")
                rows.append({"case": f"{fl_},{dl_}", "group": int(gg), "n": int((lab == g).sum()), "rq_rep_median": float(np.median(rq[idx])),
                             "raw": txt, **NG.parse(txt), "sec": sec})  # fmt: skip
    dt = VLM.get("dtype") or str(next(model.parameters()).dtype).replace("torch.", "").replace(
        "bfloat16", "bf16"
    ).replace("float16", "fp16").replace("float32", "fp32")
    act = {"type": "set_group_names" if mode == "groups" else "set_case_names", "grouping": os.path.basename(GD(cfg)), "dtype": dt,
           "prompt": ask, "info": info, "answers": rows}  # fmt: skip
    said = "Proposed group names: " + "; ".join(f"{'case ' + r['case'] + ' ' if 'case' in r else ''}group {r['group']}: {r.get('name') or '?'} "
                                                f"({r.get('category') or '?'}) - {r.get('description') or ''}" for r in rows)  # fmt: skip
    assist_add("assistant", "names", said, names=rows, mode=mode, action=act)
    return {"names": rows, "mode": mode, "action": act}


NAME_BATCH = 4  # groups per generation (their prompts are identical in length: no padding)
APPLY_ONLY = {
    "save_comment",
    "set_group_names",
    "set_case_names",
}  # actions the program attaches to an answer (the model cannot propose them)


def apply_result(cfg, act) -> dict:
    """save_comment: a delay-tree comment into comments.json (with the tree and node images it saw); set_group_names:
    the group names (names.json, as name_groups.py writes them)."""
    if act["type"] == "save_comment":
        rd = os.path.join(PD(cfg), "delay_tree")
        fl, tc = str(act.get("fluence")), str(act.get("tile"))
        if not (
            fl in (INTACT_KEY, FLU_KEY)
            or fl in json.load(open(f"{rd}/tree.json")).get("fluences", {})
        ):
            raise ValueError(f"no fluence {fl} in the delay tree")
        rec = save_tree_comment(
            rd, fl, tc, str(act.get("text") or ""), act.get("reps_sig"), act.get("tree_time")
        )
        return {"saved": {"fluence": fl, "tile": tc, **rec}}
    gd = GD(cfg)
    # the per-case groups' names: cases_names.json {"fluence,delay": {group: ...}}
    if act["type"] == "set_case_names":
        if act.get("grouping") != os.path.basename(gd):
            raise ValueError(
                f"these names belong to the grouping {act.get('grouping')}, but the configured grouping is {os.path.basename(gd)}: name the groups again"
            )
        f = inside_root(f"{gd}/cases_names.json", cfg)
        cn = json.load(open(f)) if os.path.exists(f) else {}
        new = collections.defaultdict(dict)
        for a in act.get("answers") or []:
            new[str(a["case"])][str(int(a["group"]))] = {
                k: a.get(k) for k in ("name", "description", "category", "n", "rq_rep_median")
            }
        cn.update(new)  # a case named again: its names replaced; the other cases kept
        cn["_meta"] = {"model": "Qwen3.5-9B", "dtype": act.get("dtype"), "grouping": act["grouping"], "prompt": act.get("prompt"),
                       "info": act.get("info"), "time": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        with open(f + ".tmp", "w") as fh:
            json.dump(cn, fh, indent=1)
        os.replace(f + ".tmp", f)
        return {"named": sum(len(v) for v in new.values()), "cases": sorted(new)}
    if act.get("grouping") != os.path.basename(gd):
        raise ValueError(
            f"these names belong to the grouping {act.get('grouping')}, but the configured grouping is {os.path.basename(gd)}: name the groups again"
        )
    groups = {
        int(g["group"])
        for g in json.load(open(f"{gd}/summary.json"))["groups"]
        if int(g["group"]) >= 0
    }
    ans = [a for a in act.get("answers") or [] if int(a.get("group", -9)) in groups]
    res = {"model": "Qwen3.5-9B", "dtype": act.get("dtype"), "grouping": act["grouping"], "by": "assistant",
           "prompt": act.get("prompt"), "info": act.get("info"), "load_sec": None, "answers": ans}  # fmt: skip
    f = inside_root(f"{gd}/names.json", cfg)
    with open(f + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(f + ".tmp", f)
    return {"named": len(ans)}


def apply_action(p, act):
    t = act.get("type")
    if t in APPLY_ONLY:  # an answer's result (a comment, the group names) saved on Apply
        return apply_result(p["config"], act)
    sel = p["selection"]
    if t == "set_config":
        if act.get("key") not in DEFAULT["config"]:
            raise ValueError(f"unknown configuration key {act.get('key')}")
        act["value"] = check_config({act["key"]: act.get("value")})[act["key"]]
        p["config"][act["key"]] = act["value"]
    elif t == "run_step":
        return {
            "job": start_job(
                act.get("step"), p, {k: act[k] for k in ("case", "runs", "vlm") if act.get(k)}
            )
        }
    elif t == "run_needed":
        return {"chain": chain_start(act.get("up_to"), act.get("vlm"))}
    elif t == "stop_job":
        return {"stopped": stop_job(act.get("id"))}
    elif t in ("keep_groups", "exclude_groups"):
        keep, excl = selection_sets(p, need_data(p["config"]))
        gs = [int(g) for g in act.get("groups", [])]
        if t == "keep_groups":
            keep, excl = sorted(set(keep) | set(gs)), sorted(set(excl) - set(gs))
        else:
            keep, excl = sorted(set(keep) - set(gs)), sorted(set(excl) | set(gs))
        sel["keep"], sel["exclude"], sel["for"] = keep, excl, grouping_id(p["config"])
    elif t == "reset_selection":
        sel["keep"] = sel["exclude"] = None
    elif t == "label_hits":
        with LAB_UPDATE:
            lab = read_labels(p["config"])
            v = int(act.get("label", 1))
            if v not in LABEL_TEXT:
                raise ValueError(f"label {v}: 1 (single), 0 (multiple) or -1 (non-hit)")
            for h in act.get("hits", []):
                lab[check_key(h)] = v
            write_labels(p["config"], lab)
    elif t == "refine_hits":
        sel["refine"] = list(
            dict.fromkeys(sel.get("refine", []) + [check_key(h) for h in act.get("hits", [])])
        )
    elif t == "show_group":
        return {"show_group": int(act.get("group", 0))}
    elif t == "view_run":
        runs = act.get("runs") or [{"series": act.get("series"), "run": act.get("run")}]
        return {"view_run": [{"series": r.get("series"), "run": r.get("run")} for r in runs]}

    # the selection as changed here, a set_config's one key; nothing else of the project touched
    def upd(
        q,
    ):
        q["selection"] = p["selection"]
        if t == "set_config":
            q["config"][act["key"]] = act.get("value")

    update_project(upd)
    return {"ok": True}


# ---------- the steps' state and "Run the needed steps" --------------------------------------------------------
H = types.SimpleNamespace(
    D=D, C=C, V=V, PD=PD, GD=GD, centre_path=centre_path, as_list=as_list, labels_file=labels_file,
    vlabels_file=vlabels_file, STATE=STATE, LOGS=LOGS, PROJECT=PROJECT, ENCODER=encoder_path, LABELS5=step5_label_sig, METHOD5=hit_method, MODEL=lambda cfg: [os.path.abspath(CM.model_path(cfg)), (W.stamp(CM.model_path(cfg)) or [None, None])[1]],
    keep_hash=lambda cfg: W.jhash([load_project()["selection"].get(x) for x in ("keep", "exclude", "for")]),
    NUM=STEP_NUMBERS, labels_hash=lambda cfg: label_state(cfg)["h"], labels_both=lambda cfg: label_state(cfg)["both"],
    singles_hash=lambda cfg: label_state(cfg)["s"],
    finals_hash=lambda cfg: W.jhash(sorted(refine_store(cfg).finals().items())),
    running_logs=lambda: {j["log"] for j in list(JOBS.values()) if j["proc"].poll() is None},
)  # fmt: skip
CHAIN: dict = {"active": False, "msg": ""}
CHAIN_LOCK = threading.Lock()


def chain_scope(target):
    """The target step and every step it depends on (None: all steps)."""
    if not target:
        return None
    out, todo = {target}, [target]
    while todo:
        for d in W.DEPS.get(todo.pop(), []):
            if d not in out:
                out.add(d)
                todo.append(d)
    return out


def chain_start(target=None, vlm=None):
    """The VLM question once, for every step of the plan that may use its GPU ("unload": unloaded
    now; a VLM loaded again later runs alongside the chain's steps)."""
    with CHAIN_LOCK:
        if CHAIN.get("active"):
            raise ValueError("the needed steps are already running")
        if target and target not in W.ORDER:
            raise ValueError(f"not a step of the chain: {target}")
    p = load_project()
    scope = chain_scope(target)
    plan = [
        k
        for k, _ in W.status(p["config"], H, running_jobs())["plan"]
        if scope is None or k in scope
    ] + ([target] if target else [])
    q = next((x for x in (vlm_shared(k, p["config"]) for k in plan) if x), None)
    if q and vlm == "unload":
        release_vlm(wait=True)
    elif q and vlm != "alongside":
        raise StepBlocked(f"the assistant (VLM) is loaded on GPU {', '.join(map(str, q['shared']))}, which the steps to run may use",
                          "vlm", info={**q, "title": "the needed steps"})  # fmt: skip
    with CHAIN_LOCK:
        if CHAIN.get("active"):
            raise ValueError("the needed steps are already running")
        CHAIN.clear()
        CHAIN.update(
            active=True, target=target, ran=[], job=None, msg="starting", start=time.time()
        )
    chain_tick()
    return dict(CHAIN)


def chain_stop(msg="stopped by you: the running step goes on (its own stop button stops it)"):
    with CHAIN_LOCK:
        CHAIN.update(active=False, msg=msg, end=time.time())


def chain_tick():
    """One step of "Run the needed steps": after the current step, the state is found again and the first step of the
    new plan starts (so a step runs only if it still has to after the ones before it); a failed step, a step that would
    run twice or a step that cannot run stops the chain; an error stops it too (never left "active")."""
    try:
        _chain_tick()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        with CHAIN_LOCK:
            CHAIN.update(
                active=False, end=time.time(), msg=f"stopped by an error: {type(e).__name__}: {e}"
            )


def _chain_tick():
    with CHAIN_LOCK:
        if not CHAIN.get("active"):
            return
        j = JOBS.get(CHAIN.get("job"))
        if j is not None:
            rc = j["proc"].poll()
            if rc is None:
                return
            if rc != 0:
                CHAIN.update(
                    active=False,
                    end=time.time(),
                    msg=f"stopped: {j['title']} {'was stopped' if j.get('stopped') else f'failed (exit code {rc}): see its log'}",
                )
                return
            with LOCK:
                finalize(j)  # its record before the state is found again
        p = load_project()
        cfg = p["config"]
        st = W.status(cfg, H, running_jobs())
        scope = chain_scope(CHAIN.get("target"))
        plan = [(k, m) for k, m in st["plan"] if scope is None or k in scope]
        tg = CHAIN.get("target")
        # an optional target (7b, +) runs once its upstream is done
        if not plan and tg and tg not in CHAIN["ran"]:
            x = next(x for x in st["steps"] if x["step"] == tg)
            if (
                x["state"] in ("optional", "run", "outdated", "update")
                and not x.get("blocked_by")
                and not x.get("after")
            ):
                plan = [(tg, x["mode"] or "full")]
        if not plan:
            busy = [
                x
                for x in st["steps"]
                if x["state"] == "running" and (scope is None or x["step"] in scope)
            ]
            if busy:
                CHAIN["msg"] = "waiting for step " + ", ".join(
                    STEP_NUMBERS[x["step"]] for x in busy
                )
                return
            blk = (
                next(
                    (
                        x.get("blocked_by")
                        for x in st["steps"]
                        if x["step"] == tg and x.get("blocked_by")
                    ),
                    None,
                )
                if tg
                else None
            )
            CHAIN.update(active=False, end=time.time(), msg=f"done: {len(CHAIN['ran'])} step(s) run; " + (
                f"{STEP_TITLES.get(tg, tg)} not run: {blk}" if blk else "everything " + (
                    f"up to step {STEP_NUMBERS[tg]} ({STEP_TITLES.get(tg, tg)}) " if tg else "") + "is up to date"))  # fmt: skip
            return
        step, mode = plan[0]
        if step in CHAIN["ran"]:
            why = next(x for x in st["steps"] if x["step"] == step)["reasons"]
            CHAIN.update(active=False, end=time.time(), msg=f"stopped: step {STEP_NUMBERS[step]} still needs to run after it ran "
                         f"({'; '.join(why)}): see its log")  # fmt: skip
            return
        try:
            jid = start_job(
                step, p, {"mode": mode, "force": True, "vlm": "alongside"}
            )  # asked at the start
        except StepBlocked as e:
            if e.kind == "conflict":
                CHAIN["msg"] = f"waiting: {e}"
                return
            CHAIN.update(
                active=False, end=time.time(), msg=f"stopped before step {STEP_NUMBERS[step]}: {e}"
            )
            return
        except Exception as e:  # noqa: BLE001
            CHAIN.update(
                active=False,
                end=time.time(),
                msg=f"stopped: step {STEP_NUMBERS[step]} did not start: {e}",
            )
            return
        JOBS[jid]["chain"] = True
        CHAIN["job"] = jid
        CHAIN["ran"].append(step)
        CHAIN["msg"] = f"running step {STEP_NUMBERS[step]} ({len(CHAIN['ran'])} so far)"


def status_view(cfg) -> dict:
    st = W.status(cfg, H, running_jobs())
    for x in st["steps"]:
        x["number"], x["title"] = (
            STEP_NUMBERS.get(x["step"], ""),
            STEP_TITLES.get(x["step"], x["step"]),
        )
    st["plan"] = [
        {"step": k, "mode": m, "number": STEP_NUMBERS[k], "title": STEP_TITLES[k]}
        for k, m in st["plan"]
    ]
    st["likely"] = [{"step": k, "number": STEP_NUMBERS[k]} for k in st["likely"]]
    st["chain"] = {
        k: v for k, v in CHAIN.items() if k in ("active", "msg", "target", "ran", "start", "end")
    }
    return st


def clear_caches():
    _CACHE.clear()
    _HITCACHE.clear()
    _CSV.clear()
    _LH.clear()
    for c in (W._HASH, W._SCAN, W._ROWS):
        c.clear()


def watcher():
    """Finished jobs recorded and the chain moved on without the page (every 2 s)."""
    while True:
        try:
            job_list()
            chain_tick()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        time.sleep(2)


# ---------- HTTP -----------------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(clean(body)).encode()
        gz = (
            ctype == "application/json"
            and len(body) > 32768
            and "gzip" in (self.headers.get("Accept-Encoding") or "")
        )
        if gz:  # e.g. a Refine hit's masks (~350 kB each as JSON, a few kB compressed)
            import gzip

            body = gzip.compress(body, compresslevel=1)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _bin(self, a, meta=None):
        import gzip

        q, enc = encode16(a)
        raw = q.tobytes()
        gz = "gzip" in (self.headers.get("Accept-Encoding") or "")
        body = gzip.compress(raw, compresslevel=1) if gz else raw
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("X-Shape", ",".join(str(x) for x in np.shape(a)))
        self.send_header("X-Meta", json.dumps(clean(meta or {})))
        self.send_header("X-Enc", json.dumps(enc))
        self.send_header("Access-Control-Expose-Headers", "X-Shape, X-Meta, X-Enc")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # a refused input (ValueError, e.g. a malformed hit key or JSON body): 400 without the trace
    def _err(self, e):
        if isinstance(e, ValueError):
            return self._send(400, {"error": str(e)})
        return self._send(
            500, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
        )

    def _foreign(self) -> bool:
        """A request that does not come from the Workbench page on this computer: with the server bound to a
        loopback address, the Host (DNS rebinding) and, if sent, the Origin (another web page in the same browser)
        must be localhost / 127.0.0.1 / ::1."""
        if not LOCAL_ONLY[0]:
            return False
        local = {"localhost", "127.0.0.1", "::1"}
        h = self.headers.get("Host")  # a browser always sends it
        if h and urlparse("//" + h).hostname not in local:
            return True
        o = self.headers.get("Origin")  # "null" too: a sandboxed frame of another page
        return bool(o) and urlparse(o).hostname not in local

    def do_POST(self):  # noqa: C901
        if self._foreign():
            return self._send(
                403, {"error": "only the Workbench page on this computer may use this server"}
            )
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            u = urlparse(self.path).path
            p = load_project()
            cfg = p["config"]
            if u == "/api/config":  # only the keys sent (the page sends the ones changed), checked
                try:
                    ok = check_config(body)
                except ValueError as e:
                    return self._send(200, {"error": str(e)})
                if ("pattern_weight" in ok or "pattern_prep" in ok) and "grouping" not in ok:
                    from workbench.steps import (
                        grouping as G,
                    )  # the grouping in use follows the weight / preparation of step 7

                    nc = {
                        **cfg,
                        **ok,
                    }  # (an existing grouping of that name is used as it is; else step 7a is to run)
                    ok["grouping"] = G.grouping_name(
                        nc.get("pattern_weight")
                        if nc.get("pattern_weight") not in (None, "")
                        else None,
                        nc.get("pattern_prep"),
                    )
                return self._send(200, update_project(lambda q: q["config"].update(ok)))
            # a new folder from the browser dialog (inside the configured directories)
            if u == "/api/mkdir":
                try:
                    return self._send(200, make_dir(body.get("path"), body.get("name"), cfg))
                except (ValueError, OSError) as e:
                    return self._send(200, {"error": str(e)})
            if u == "/api/run":
                try:
                    return self._send(200, {"job": start_job(body["step"], p, body)})
                except StepBlocked as e:
                    return self._send(
                        409, {"error": str(e), "kind": e.kind, "steps": e.steps, "info": e.info}
                    )
            if u == "/api/chain":  # "Run the needed steps" (optionally up to a step) / stop it
                if body.get("action") == "stop":
                    chain_stop()
                else:
                    try:
                        chain_start(body.get("target"), body.get("vlm"))
                    except StepBlocked as e:  # the VLM question
                        return self._send(
                            409, {"error": str(e), "kind": e.kind, "steps": e.steps, "info": e.info}
                        )
                return self._send(200, status_view(cfg))
            if u == "/api/files/delete":
                ids = list(body.get("ids") or [])
                if CHAIN.get("active") or (
                    running_jobs() and any(not i.startswith("logs:") for i in ids)
                ):
                    raise ValueError(
                        "stop or wait for the running jobs first (they may use these files)"
                    )
                r = W.delete(cfg, H, ids)
                clear_caches()
                return self._send(200, r)
            if u == "/api/stop":
                return self._send(200, {"stopped": stop_job(body["id"])})
            if u == "/api/action":
                eid, k = body.pop("_entry", None), body.pop("_k", None)
                try:
                    r = apply_action(p, body)
                # e.g. the VLM question (the page asks, then applies it again)
                except StepBlocked as e:
                    return self._send(
                        409, {"error": str(e), "kind": e.kind, "steps": e.steps, "info": e.info}
                    )
                if eid is not None:  # shown as applied in the conversation (also after a reload)
                    assist_mark(
                        eid,
                        k,
                        {kk: r[kk] for kk in ("ok", "named", "cases", "job", "chain") if kk in r}
                        | ({"saved": r["saved"]["time"]} if "saved" in r else {}),
                    )
                return self._send(200, r)
            # kept in <cache>/labels_user.csv; the run viewer's in <viewer cache>/labels_viewer.csv
            if (
                u == "/api/run_label"
            ):  # White / Dark background runs (Run viewer's run table); None clears
                lab = body.get("label")
                if lab is not None and lab not in RUN_LABELS:
                    raise ValueError(f"a run label is one of {RUN_LABELS} or none, not {lab!r}")
                with LAB_UPDATE:
                    rl = read_run_labels(cfg)
                    for x in body.get("runs") or []:
                        k = (str(x["series"]).strip(), int(x["run"]))
                        if not k[0] or any(c in k[0] for c in ',\n\r"'):
                            raise ValueError(f"not a series name: {k[0]!r}")
                        if lab is None:
                            rl.pop(k, None)
                        else:
                            rl[k] = lab
                    write_run_labels(cfg, rl)
                return self._send(200, {"ok": True, "n_run_labels": len(rl)})
            if u == "/api/label":
                lf = vlabels_file(cfg) if body.get("source") == "viewer" else None
                keys = [check_key(k) for k in (body.get("keys") or [body.get("key")])]
                with LAB_UPDATE:  # two quick labels do not lose one
                    labels = read_labels(cfg, lf)
                    for k in keys:
                        if body.get("label") is None:
                            labels.pop(k, None)
                        elif int(body["label"]) in LABEL_TEXT:
                            labels[k] = int(body["label"])
                        else:
                            raise ValueError(
                                "label: 1 (single), 0 (multiple), -1 (non-hit) or null"
                            )
                    write_labels(cfg, labels, body.get("source", "hits"), lf)
                return self._send(200, {"ok": True, "n_labels": len(labels)})
            if u == "/api/jobs/clear":
                with LOCK:
                    for jid in [j for j, x in JOBS.items() if x["proc"].poll() is not None]:
                        finalize(JOBS[jid])
                        JOBS.pop(jid)
                return self._send(200, {"ok": True})
            # a task (the page may be reloaded), the subject shown with its numbers
            if u == "/api/chat":
                return self._send(200, {"task": assist_start("assistant_chat", assist_chat, p, body,
                                                             body["message"] + (f"\n[shown: {body['subject_text']}]" if body.get("subject_text") else ""))})  # fmt: skip
            # a delay-tree comment in the assistant (saved on Apply)
            if u == "/api/assistant/comment":
                return self._send(200, {"task": assist_start("assistant_comment", assistant_comment, cfg, body,
                                                             f"Write comment: {body.get('subject_text') or ''}" + (f"\n{body['message']}" if body.get("message") else ""))})  # fmt: skip
            if u == "/api/assistant/clear":  # the conversation cleared (not while a task runs)
                if assist_busy():
                    raise ValueError("the assistant is busy: stop it first")
                with ASSIST_LOCK:
                    if os.path.exists(ASSIST_FILE):  # the last cleared conversation kept (one copy)
                        shutil.copy2(ASSIST_FILE, ASSIST_FILE + ".bak")
                    _assist_write([])
                return self._send(200, {"ok": True})
            if u == "/api/vlm/load":  # the tile's Load: the VLM and its greeting
                vlm_require(cfg)
                if assist_busy() or VLM_STATE["loading"] or VLM_STATE.get("freeing"):
                    raise ValueError(
                        "the assistant is busy (loading, freeing its memory, or working)"
                    )
                VLM_CANCEL.clear()
                ASSIST["task"] = start_task("vlm_load", vlm_load, cfg, progress=True, vlm=True)
                return self._send(200, {"task": ASSIST["task"]})
            if u == "/api/assistant/names":  # the group names in the assistant (saved on Apply)
                what = {"groups": "Name the groups", "case": f"Name the groups of the case {body.get('case_text') or body.get('case')}",
                        "cases": "Name the groups of every case"}.get(body.get("mode") or "groups", "Name the groups")  # fmt: skip
                return self._send(
                    200,
                    {
                        "task": assist_start(
                            "assistant_names",
                            assistant_names,
                            cfg,
                            body,
                            what + (f"\n{body['message']}" if body.get("message") else ""),
                        )
                    },
                )
            if u == "/api/vlm/stop":  # ends the running generation (the task reports "stopped")
                VLM_CANCEL.set()
                return self._send(200, {"ok": True})
            # stops the running generation, drops the model, frees its memory after it
            if u == "/api/unload":
                release_vlm()
                return self._send(200, {"ok": True})
            if u == "/api/refine/queue":
                ks = [k for k in body.get("keys") or [] if k]  # never a null key in the queue
                if not body.get("remove"):
                    ks = [check_key(k) for k in ks]

                def upd(q_):
                    cur = [k for k in q_["selection"].setdefault("refine", []) if k]
                    q_["selection"]["refine"] = (
                        [k for k in cur if k not in ks]
                        if body.get("remove")
                        else list(dict.fromkeys(cur + ks))
                    )

                return self._send(200, {"refine": update_project(upd)["selection"]["refine"]})
            # a trial as the hit's final image (n null: the k2rNN output)
            if u == "/api/refine/final":
                refine_store(cfg).set_final(body["key"], body.get("n"))
                return self._send(200, {"ok": True})
            # the hits of a selection as Hits lists them (group / set, case), with or without refinement trials,
            # added in ascending order (series, run, shot); "dry": only count them
            if u == "/api/refine/queue_select":
                d = need_data(cfg)
                g = str(body.get("group") or "kept")
                if g not in HIT_SETS and not g.lstrip("-").isdigit():
                    raise ValueError(f"not a hit selection: {g!r}")
                idx = hit_selection(cfg, p, d, g, body.get("case"), body.get("mode") or "full")
                ks = ["|".join(d["keys"][i]) for i in idx]
                tr = body.get("trials") or "any"
                if tr in ("with", "without"):
                    wt = set(refine_store(cfg).keys_with_trials())
                    ks = [k for k in ks if (k in wt) == (tr == "with")]
                ks = hit_key_order(ks)
                cur0 = set(p["selection"].get("refine") or [])
                res = {"match": len(ks), "in_queue": sum(k in cur0 for k in ks)}
                if body.get("dry"):
                    return self._send(200, {**res, "new": res["match"] - res["in_queue"]})
                added = []

                def upd(q_):
                    cur = [k for k in q_["selection"].setdefault("refine", []) if k]
                    have = set(cur)
                    added[:] = [k for k in ks if k not in have]
                    q_["selection"]["refine"] = cur + added

                q = update_project(upd)["selection"]["refine"]
                return self._send(200, {**res, "added": len(added), "refine": q})
            # the account's spreadsheets and the document's sheets (a task)
            if u == "/api/runlog/lists":
                return self._send(200, {"task": start_task("runlog", runlog_lists, cfg)})
            if u == "/api/runlog/tracked":
                return self._send(200, {"tracked": runlog_tracked(cfg)})
            # a sheet's table (read_sheet: from Google Sheets now; a task)
            if u == "/api/runlog/table":
                return self._send(
                    200,
                    {
                        "task": start_task(
                            "runlog", runlog_table, cfg, body["sheet"], bool(body.get("read_sheet"))
                        )
                    },
                )
            # write a sheet's CSV (chosen rows, cleared Logs), add it to the run logs
            if u == "/api/runlog/write":
                return self._send(
                    200,
                    runlog_write(
                        cfg, body["sheet"], body.get("write") or {}, body.get("clear") or []
                    ),
                )
            # read the sheets again (nothing written; a new one is tracked; a task)
            if u == "/api/runlog/update":
                return self._send(
                    200,
                    {
                        "task": start_task(
                            "runlog",
                            runlog_update,
                            cfg,
                            body.get("sheets") or as_list(cfg.get("gs_sheets")),
                        )
                    },
                )
            if u == "/api/runlog/untrack":  # stop updating a sheet (its CSV and run-log entry stay)

                def upd(q_):
                    q_["config"]["gs_sheets"] = [
                        x for x in as_list(q_["config"].get("gs_sheets")) if x != body["sheet"]
                    ]

                return self._send(200, {"gs_sheets": update_project(upd)["config"]["gs_sheets"]})
            if u == "/api/refine/save":
                st = refine_store(cfg)
                b = int(body.get("binning") or b0_of(cfg))
                if body.get("support"):
                    st.save_array(body["key"], arr_name("support", b), unb64u(body["support"]))
                if body.get("user_mask"):
                    st.save_array(body["key"], arr_name("mask", b), unb64u(body["user_mask"]))
                return self._send(200, {"ok": True})
            if u == "/api/export":
                if not body.get("keys"):
                    raise ValueError("no hits selected")
                return self._send(200, {"task": start_task("export", export_shots, cfg, body)})
            # the thumbnails of several hits as one sprite (a column of tiles)
            if u == "/img/thumbs":
                d = need_data(cfg)
                sz = max(16, min(256, int(body.get("size", 64))))
                ks = body["keys"][:200]
                ims = [
                    (tree_shown_image if body.get("tree") else shown_image)(
                        cfg, d, tuple(k.split("|"))
                    )
                    for k in ks
                ]  # tree=true: as the tree uses it
                b0 = int(d["binning"])
                return self._send(
                    200,
                    png(
                        ims, ncol=1, size=sz, gap=0, marks=[shown_binning(cfg, k) != b0 for k in ks]
                    ),
                    "image/png",
                )
            # the chosen representative image of a delay-tree node (key null: the default)
            if u == "/api/tree/rep":
                set_tree_rep(cfg, body["sig"], body.get("key"))
                return self._send(200, {"ok": True})
            if u == "/api/refine/binning":  # make the hit at another binning (a task with progress)
                return self._send(
                    200,
                    {
                        "task": start_task(
                            "binning",
                            derive_binning,
                            cfg,
                            body["key"],
                            int(body["binning"]),
                            progress=True,
                        )
                    },
                )
            if u == "/api/refine/run":  # into the Refine queue (one trial at a time, in order)
                return self._send(200, {"task": refine_submit(cfg, body)})
            if u == "/api/refine/cancel":
                try:
                    return self._send(200, refine_cancel(body.get("task")))
                except ValueError as e:
                    return self._send(200, {"error": str(e)})
            if u == "/api/refine/delete":
                try:
                    refine_store(cfg).remove(body["key"], body.get("n"))
                except ValueError as e:  # a trial with descendants is kept
                    return self._send(
                        200, {"error": str(e), "trials": refine_store(cfg).trials(body["key"])}
                    )
                return self._send(200, {"trials": refine_store(cfg).trials(body["key"])})
            if u == "/api/refine/fft":  # with the page's current mask (not the saved one)
                um = unb64u(body["user_mask"]) if body.get("user_mask") else None
                return self._bin(
                    *refine_fft(
                        cfg,
                        body["key"],
                        body.get("src", "model"),
                        body.get("kind", "fft"),
                        um,
                        body.get("binning"),
                    )
                )
            if u == "/api/support/auto":
                src = body.get("from", "model")
                sh = (0, 0)
                if src.startswith("trial:"):
                    x = refine_store(cfg).object(body["key"], int(src.split(":")[1]))
                    sh = trial_shift(refine_store(cfg), body["key"], int(src.split(":")[1]))
                else:  # the k2rNN output at the shown binning
                    x = hit_at(cfg, body["key"], body.get("binning") or b0_of(cfg))["view"]
                if body.get("method") == "threshold":
                    m = x > float(body.get("frac", 0.1)) * float(np.max(x))
                else:
                    m = CM.li_support(x)
                return self._send(
                    200, {"support": b64u(to_model_frame(m, sh))}
                )  # the working support: model's frame
            if u == "/api/contours":
                return self._send(
                    200,
                    {"polygons": CM.contours(unb64u(body["mask"]), float(body.get("tol", 0.6)))},
                )
            if u == "/api/viewer/load":  # one or several runs
                set_detector(cfg)
                v = viewer()
                sat = body.get("saturation", cfg.get("saturation"))
                runs = body.get("runs") or [{"series": body["series"], "run": body["run"]}]
                runs = [(r["series"], int(r["run"])) for r in runs]
                kw = dict(gain=body.get("gain"), cut=body.get("cut"), saturation=None if sat in (None, "") else float(sat),
                          saturation_unit=cfg.get("saturation_unit", "raw"), cache_dir=C(cfg), viewer_dir=V(cfg),
                          source=body.get("source", "auto"), frames=bool(body.get("frames")), save=bool(body.get("save")),
                          save_centre=viewer_centre(cfg, body, run_cache=False), save_binning=int(body.get("binning", 2)))  # fmt: skip
                # "reading" before the reply, so that the page's first poll does not see "idle"
                with v.lock:
                    v.state = {
                        "status": "reading",
                        "runs": [],
                        "progress": 0.0,
                        "n_runs": len(runs),
                    }
                threading.Thread(target=v.load, args=(runs,), kwargs=kw, daemon=True).start()
                return self._send(200, {"ok": True})
            if u == "/api/viewer/frames":  # the raw frames of a cached run, on request
                v = viewer()
                ri = int(body["run"]) if "run" in body else v.items[int(body["i"])][0]
                threading.Thread(target=v.load_frames, args=(ri,), daemon=True).start()
                return self._send(200, {"ok": True})
            # the viewer's labels as one of the reference label files
            if u == "/api/viewer/use_labels":
                f = vlabels_file(cfg)
                refs = as_list(cfg.get("reference_labels"))
                if f not in refs:
                    p = update_project(
                        lambda q_: q_["config"].update(
                            reference_labels=as_list(q_["config"].get("reference_labels")) + [f]
                        )
                    )
                    cfg = p["config"]
                return self._send(
                    200,
                    {
                        "file": f,
                        "reference_labels": cfg["reference_labels"],
                        "exists": os.path.exists(f),
                    },
                )
            if u == "/api/viewer/autocentre":
                i = int(body.get("i", 0))
                return self._send(
                    200,
                    viewer().auto_centre(
                        viewer_centre(cfg, {}, run_cache=False), int(body.get("top", 5)), i
                    ),
                )
            if u == "/api/viewer/recon":
                return self._send(
                    200, {"task": start_task("viewer_recon", viewer_recon, cfg, body)}
                )
            if u == "/api/detector/check":  # the detector-code checker (a CPU subprocess)
                return self._send(200, {"task": start_task("detector_check", detector_check, cfg, body, progress=True)})  # fmt: skip
            return self._send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            return self._err(e)

    def do_GET(self):  # noqa: C901
        if self._foreign():
            return self._send(
                403, {"error": "only the Workbench page on this computer may use this server"}
            )
        try:
            u = urlparse(self.path)
            qs = {k: v[0] for k, v in parse_qs(u.query).items()}
            p = load_project()
            cfg = p["config"]
            if u.path in ("/", "/index.html"):
                return self._send(
                    200, open(f"{STATIC}/index.html", "rb").read(), "text/html; charset=utf-8"
                )
            if u.path.startswith("/static/"):
                f = os.path.join(STATIC, os.path.basename(u.path))
                ctype = {"js": "text/javascript", "css": "text/css"}.get(
                    f.rsplit(".", 1)[-1], "application/octet-stream"
                )
                return self._send(200, open(f, "rb").read(), ctype)
            if u.path == "/api/project":
                return self._send(200, {**p, "app": APP_NAME, "versions": Versions()})
            if u.path == "/api/schema":
                return self._send(200, [{"key": k, "label": lb, "default": v, "kind": kd, "options": o, "section": sc,
                                         "help": h} for k, lb, v, kd, o, sc, h in SCHEMA])  # fmt: skip
            if u.path == "/api/options":
                return self._send(200, options(cfg))
            if u.path == "/api/resources":
                return self._send(200, resources(cfg))
            if u.path == "/api/colormaps":
                return self._send(200, colormaps())
            if u.path == "/api/jobs":
                return self._send(200, job_list())
            if u.path == "/api/log":
                j = JOBS.get(qs.get("id"))
                return self._send(200, {"log": tail_text(j["log"], 30000) if j else ""})
            if u.path == "/api/status":
                return self._send(200, status_view(cfg))
            if u.path == "/api/files":
                return self._send(200, W.inventory(cfg, H))
            if u.path == "/api/steps":
                return self._send(200, [{"step": k, "number": STEP_NUMBERS.get(k, ""), "title": STEP_TITLES.get(k, k),
                                         "help": v[1]} for k, v in STEPS.items()])  # fmt: skip
            if u.path == "/api/task":
                return self._send(200, TASKS.get(qs.get("id")) or {"status": "unknown"})
            if u.path == "/api/cases":
                d = run_data(cfg)
                if d is None:
                    return self._send(200, [])
                cs = sorted(
                    {tuple(x) for x in d["case"].tolist() if all(np.isfinite(x))}
                )  # no "nan,nan" cases
                return self._send(200, [{"case": f"{a:g},{b:g}", "fluence": a, "delay": b,
                                         "hits": int(case_mask(d, f"{a},{b}").sum())} for a, b in cs])  # fmt: skip
            if u.path == "/api/vlm/status":
                return self._send(200, vlm_status(cfg))
            # the conversation and the running task (a reloaded page shows both)
            if u.path == "/api/assistant/log":
                t = TASKS.get(ASSIST.get("task") or "")
                return self._send(200, {"log": assist_log(), "task": {k: t.get(k) for k in ("id", "kind", "status", "msg", "start")} if t else None,
                                        **vlm_status(cfg)})  # fmt: skip
            if u.path == "/api/assistant/subjects":
                return self._send(200, assistant_subjects(cfg))
            if u.path == "/api/case_counts":  # Hits' labelled singles per (fluence, delay)
                return self._send(200, case_counts(cfg))
            if u.path == "/api/groups":
                d = run_data(cfg)
                if d is None:
                    return self._send(200, {"groups": [], "note": "no grouping yet (steps 5–7a)"})
                keep, excl = selection_sets(p, d)
                cm = case_mask(d, qs.get("case"))
                if qs.get("mode") == "cases":
                    if not qs.get("case"):
                        return self._send(200, {"groups": [], "note": "choose a case"})
                    fl, dl = (float(x) for x in qs["case"].split(","))
                    cs = next(
                        (x for x in d["csummary"] if x["fluence"] == fl and x["delay"] == dl), None
                    )
                    if cs is None:
                        return self._send(
                            200,
                            {
                                "groups": [],
                                "note": "no per-case grouping of this case yet: step 7b ('Run per-case grouping')",
                            },
                        )
                    cnf = os.path.join(
                        GD(cfg), "cases_names.json"
                    )  # the per-case groups' names (the assistant)
                    cn = (json.load(open(cnf)) if os.path.exists(cnf) else {}).get(
                        f"{fl:g},{dl:g}", {}
                    )
                    rows = [{**g, "dq_fit_median": None, "kept": not g["default_exclude"], "name": cn.get(str(g["group"]), {}).get("name"),
                             "category": cn.get(str(g["group"]), {}).get("category"), "description": cn.get(str(g["group"]), {}).get("description"),
                             "n_case": g["n"]} for g in cs["groups"]]  # fmt: skip
                    return self._send(200, {"groups": rows, "k": cs["k"], "k_range": cs["k_range"], "hits": cs["hits"],
                                            "hits_case": cs["hits"], "mode": "cases"})  # fmt: skip
                rows = []
                for g in d["summary"]["groups"]:
                    nm = d["names"].get(g["group"], {})
                    rows.append({**{k: g[k] for k in ("group", "n", "median_photons", "rq_fit_median", "dq_fit_median", "empty", "default_exclude")},
                                 "name": nm.get("name"), "category": nm.get("category"), "description": nm.get("description"),
                                 "kept": g["group"] in keep, "check_reference_single": g.get("check_reference_single"),
                                 "n_case": int((cm & (d["group"] == g["group"])).sum())})  # fmt: skip
                return self._send(200, {"groups": rows, "k": d["summary"].get("k"), "k_range": d["summary"].get("k_range"),
                                        "hits": len(d["keys"]), "hits_case": int(cm.sum()), "mode": "full"})  # fmt: skip
            if u.path == "/api/hitlist":
                d = need_data(cfg)
                idx = hit_selection(
                    cfg, p, d, qs.get("group", "kept"), qs.get("case"), qs.get("mode")
                )
                pr = d["p"][idx]
                labels = read_labels(cfg)
                finals = refine_store(cfg).finals()
                lab = [labels.get("|".join(d["keys"][i])) for i in idx]  # None: not labelled
                order = qs.get("order", "group")
                refl = reference_labels(cfg)
                done = np.array(
                    [
                        lab[j] is not None or "|".join(d["keys"][i]) in refl
                        for j, i in enumerate(idx)
                    ],
                    int,
                )  # labelled hits last in the priority orders
                if order == "uncertain":
                    o = np.lexsort((np.nan_to_num(np.abs(pr - 0.5), nan=9.0), done))
                elif order == "single":
                    o = np.lexsort((-np.nan_to_num(pr, nan=-1.0), done))
                elif order == "nonsingle":
                    o = np.lexsort((np.nan_to_num(pr, nan=9.0), done))
                elif order == "rq":
                    o = np.argsort([float(d["q"][i]["rq_fit"]) for i in idx], kind="stable")
                elif order == "unlabelled":
                    o = np.argsort(done, kind="stable")
                elif order == "name":  # ascending: series, run, shot (numbers as numbers)
                    nk = [[natural_key(x) for x in d["keys"][i]] for i in idx]
                    o = np.array(sorted(range(len(idx)), key=nk.__getitem__), int)
                else:
                    o = np.arange(len(idx))
                idx = idx[o]
                rows = [["|".join(d["keys"][i]), int(d["group"][i]), round(float(d["p"][i]), 3) if np.isfinite(d["p"][i]) else None,
                         labels.get("|".join(d["keys"][i])), round(float(d["q"][i]["rq_fit"]), 3),
                         round(float(d["q"][i]["dq_fit"]), 3), float(d["q"][i]["photons_thr0p5"]), *d["case"][i].tolist(),
                         finals.get("|".join(d["keys"][i]))] for i in idx]  # fmt: skip
                b0 = int(d["binning"])
                for r_ in rows:  # the reference label; the final image's binning
                    r_ += [
                        refl.get(r_[0]),
                        b0 if r_[9] is None else trial_binning(cfg, r_[0], r_[9]),
                    ]
                return self._send(200, {"cols": ["key", "group", "p", "label", "rq", "dq", "photons", "fluence", "delay", "final", "ref", "fbin"],
                                        "rows": rows, "n_labels": len(labels), "binning": b0,
                                        "n_ref": int(sum("|".join(k) in refl for k in d["keys"])), "has_p": bool(np.isfinite(d["p"]).any())})  # fmt: skip
            if u.path == "/api/browse":
                return self._send(
                    200, browse(qs.get("path"), qs.get("files") == "1", qs.get("ext", ""))
                )
            if u.path == "/api/hitinfo":
                d = need_data(cfg)
                i = d["pos"][tuple(qs["key"].split("|"))]
                return self._send(
                    200,
                    {
                        "group": int(d["group"][i]),
                        "case": f"{d['case'][i][0]:g},{d['case'][i][1]:g}",
                    },
                )
            if u.path == "/api/groupkeys":
                d = need_data(cfg)
                grp = d["cgroup"] if qs.get("mode") == "cases" else d["group"]
                idx = np.where((grp == int(qs["group"])) & case_mask(d, qs.get("case")))[0]
                # the lowest fitted <RF>q of the shown image first
                if len(idx) > 1 and qs.get("order", "rq") == "rq":
                    st = refine_store(cfg)
                    fin = st.finals()
                    idx = idx[
                        np.argsort(
                            [shown_rq(cfg, d, d["keys"][i], fin, st) for i in idx], kind="stable"
                        )
                    ]
                # the most representative first (nearest to the mean)
                elif len(idx) > 1 and int(qs["group"]) >= 0:
                    if "emb_n" not in d:
                        e = np.load(f"{PD(cfg)}/emb_realspace.npy", mmap_mode="r")
                        e = np.asarray(e, np.float32)
                        d["emb_n"] = e / np.linalg.norm(e, axis=1, keepdims=True).clip(min=1e-12)
                    z = d["emb_n"][idx]
                    mu = z.mean(0)
                    idx = idx[np.argsort(-(z @ (mu / max(np.linalg.norm(mu), 1e-12))))]
                idx = idx[: int(qs.get("n", 100))]
                return self._send(200, {"n": int(((grp == int(qs["group"])) & case_mask(d, qs.get("case"))).sum()),
                                        "keys": ["|".join(d["keys"][i]) for i in idx]})  # fmt: skip
            # binary float32 (gzip), optionally downsampled: the quick previews
            if u.path == "/bin/hit":
                d = need_data(cfg)
                key = tuple(qs["key"].split("|"))
                kind = qs.get("kind", "view")
                if kind == "final":  # the chosen refinement trial, else the min-cut k2rNN output
                    a = shown_image(cfg, d, key)
                elif kind in ("view", "recon"):
                    a = np.asarray(d[kind][d["pos"][key]], np.float32)
                else:  # at the given binning (the final image's), default the processing's
                    h = hit_at(cfg, "|".join(key), qs.get("binning") or d["binning"])
                    raw, t, ok, sub = h["raw"], h["t"], h["ok"], h["sub"]
                    a = {
                        "pattern": np.where(ok, sub, np.nan),
                        "raw": np.where(ok, raw, np.nan),
                        "template": t,
                    }[kind]
                return self._bin(downsample(a, int(qs.get("ds", 1))))
            if u.path == "/bin/viewer":
                v = viewer()
                ds = int(qs.get("ds", 1))
                if qs.get("what") == "frame":
                    R = v.run_of(int(qs["i"]))
                    # a cached run's raw frames: not loaded (button) or loading
                    if R["frames"] is None:
                        return self._bin(np.full((8, 8), np.nan, np.float32), {"pending": True, "loading": R["frames_loading"],
                                                                              "progress": R["frames_progress"]})  # fmt: skip
                    return self._bin(downsample(v.frame(int(qs["i"])), ds))
                c = viewer_centre(cfg, qs)
                img, ok, src = v.crop(
                    int(qs["i"]), c, int(qs.get("binning", cfg["binning"])), with_source=True
                )
                return self._bin(
                    downsample(np.where(ok, img, np.nan), ds), {"centre": list(c), "source": src}
                )
            # what the tab shows depends on (the tab reloads only when it changes)
            if u.path == "/api/tree/stamp":
                rd = os.path.join(PD(cfg), "delay_tree")
                mt = [
                    os.path.getmtime(f) if os.path.exists(f) else 0
                    for f in (f"{rd}/tree.json", f"{rd}/comments.json", f"{STATE}/tree_reps.json")
                ]
                fin = sorted(refine_store(cfg).finals().items())
                return self._send(200, {"stamp": f"{cfg.get('processing')}|{mt}|{fin}"})
            if u.path == "/api/tree/data":
                rd = os.path.join(PD(cfg), "delay_tree")
                if not os.path.exists(f"{rd}/tree.json"):
                    return self._send(200, {"fluences": {}})
                tj = tree_with_reps(cfg, json.load(open(f"{rd}/tree.json")))
                cf = f"{rd}/comments.json"
                tj["comments"] = json.load(open(cf)) if os.path.exists(cf) else {}
                tj["tree_time"] = os.path.getmtime(f"{rd}/tree.json")
                return self._send(200, tj)
            if u.path == "/img/thumb":
                d = need_data(cfg)
                im = (tree_shown_image if qs.get("tree") else shown_image)(
                    cfg, d, tuple(qs["key"].split("|"))
                )  # tree=1: as the tree uses it
                return self._send(200, png([im], ncol=1, size=int(qs.get("size", 64)),
                                           marks=[shown_binning(cfg, qs["key"]) != int(d["binning"])]), "image/png")  # fmt: skip
            if u.path == "/api/refine/queue":
                st = refine_store(cfg)
                q = p["selection"].get("refine", [])
                d = run_data(cfg)
                labels, refl = read_labels(cfg), reference_labels(cfg)

                # trials, final; the hit's condition, group and labels (when in the processing)
                def qinfo(k):
                    i = d["pos"].get(tuple(k.split("|"))) if d is not None else None
                    a, b = d["case"][i].tolist() if i is not None else (None, None)
                    return {"trials": st.n_trials(k), "final": st.final(k),
                            "fluence": a if a is None or np.isfinite(a) else None,
                            "delay": b if b is None or np.isfinite(b) else None,
                            "group": int(d["group"][i]) if i is not None else None,
                            "label": labels.get(k), "ref": refl.get(k)}  # fmt: skip

                return self._send(200, {"refine": q, "info": {k: qinfo(k) for k in q}})
            if u.path == "/api/refine/shot":
                res = refine_shot(cfg, qs["key"], qs.get("binning"))
                q = p["selection"].get("refine", [])
                # the neighbours in the queue read ahead (the next two, the one before)
                if qs["key"] in q:
                    i = q.index(qs["key"])
                    warm_hits(cfg, q[i + 1 : i + 3] + q[max(0, i - 1) : i])
                return self._send(200, res)
            if u.path == "/api/refine/trials":
                return self._send(200, refine_trials(cfg, qs["key"]))
            # the trial's own support (ShrinkWrap), null if not stored
            if u.path == "/api/refine/trial_support":
                sp = refine_store(cfg).support(qs["key"], int(qs["n"]))
                return self._send(200, {"support": None if sp is None else b64u(sp)})
            # the pattern mask and support a trial started from (null: not stored)
            if u.path == "/api/refine/trial_inputs":
                st, n = refine_store(cfg), int(qs["n"])
                mk, isup = (
                    st.trial_array(qs["key"], n, "mask"),
                    st.trial_array(qs["key"], n, "init_support"),
                )
                return self._send(
                    200,
                    {
                        "mask": None if mk is None else b64u(mk),
                        "support": None if isup is None else b64u(isup),
                    },
                )
            # the aligned best N images of a trial (null if not kept)
            if u.path == "/api/refine/trial_best":
                bi = refine_store(cfg).best_images(qs["key"], int(qs["n"]))
                return self._send(200, {"images": None if bi is None else b64f(bi)})
            if u.path == "/api/refine/trial":
                return self._send(200, b64f(refine_store(cfg).object(qs["key"], int(qs["n"]))))
            if u.path == "/api/refine/algorithms":
                return self._send(
                    200,
                    {
                        "algorithms": CM.ALGORITHMS,
                        "params": CM.DEFAULT_PARAMS,
                        **refine_gpu_info(cfg),
                    },
                )
            # the Refine queue (waiting, running, the last finished)
            if u.path == "/api/refine/jobs":
                return self._send(200, {"jobs": refine_jobs()})
            if u.path == "/api/refine/gpus":  # the batch note, fetched at each visit of Refine
                return self._send(200, refine_gpu_info(cfg))
            if u.path == "/api/log_columns":  # the header of the given (unsaved) run logs
                return self._send(
                    200, log_columns({**cfg, "run_log": json.loads(qs.get("paths", "[]"))})
                )
            # the runs of the log(s) and whether they are in the cache
            if u.path == "/api/cache_runs":
                vr = viewer_runs(cfg)
                shots = collections.Counter()
                if os.path.exists(f"{D(cfg)}/index.csv"):
                    for r in csv.DictReader(open(f"{D(cfg)}/index.csv")):
                        shots[(r["series"], int(r["run"]))] += 1
                for r in vr["runs"]:
                    f = os.path.join(C(cfg), f"{r['series']}_{int(r['run']):05d}.h5")
                    r["cached"] = os.path.exists(f)
                    r["cache_time"] = (
                        time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(f)))
                        if r["cached"]
                        else None
                    )
                    r["shots"] = shots.get((r["series"], int(r["run"])))
                    vf = os.path.join(V(cfg), f"{r['series']}_{int(r['run']):05d}.h5")
                    r["vcache_time"] = (
                        time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(vf)))
                        if os.path.exists(vf)
                        else None
                    )
                return self._send(200, vr)
            if u.path == "/api/viewer/runs":
                return self._send(200, viewer_runs(cfg))
            if u.path == "/api/viewer/state":
                st = viewer().status()
                # the shots' labels (viewer, Hits, reference) and the caches
                if st.get("status") == "ready":
                    vlab, lab, ref = (
                        read_labels(cfg, vlabels_file(cfg)),
                        read_labels(cfg),
                        reference_labels(cfg),
                    )
                    keys = [
                        f"{st['runs'][ri]['series']}|{st['runs'][ri]['run']}|{sid}"
                        for ri, sid in zip(st["run_of"], st["shot_ids"])
                    ]
                    st["labels"] = [vlab.get(k) for k in keys]
                    st["user"] = [lab.get(k) for k in keys]
                    st["ref"] = [ref.get(k) for k in keys]
                    cond = log_conditions(cfg)
                    for r in st["runs"]:
                        r["fluence"], r["delay"] = cond.get(
                            (r["series"], int(r["run"])), (None, None)
                        )
                        n = f"{r['series']}_{int(r['run']):05d}.h5"
                        r["cached"], r["vcached"] = (
                            os.path.exists(os.path.join(C(cfg), n)),
                            os.path.exists(os.path.join(V(cfg), n)),
                        )
                    f = vlabels_file(cfg)
                    st["labels_file"], st["labels_in_use"] = (
                        f,
                        f in as_list(cfg.get("reference_labels")),
                    )
                return self._send(200, st)
            if u.path == "/api/detector/check_image":  # layout.png / mean_frame.png of a check
                cid, name = qs.get("id", ""), qs.get("name", "")
                if not re.fullmatch(r"[0-9-]+", cid) or name not in (
                    "layout.png",
                    "mean_frame.png",
                ):
                    raise ValueError("unknown check image")
                f = os.path.join(STATE, "detector_check", cid, name)
                if not os.path.isfile(f):
                    return self._send(
                        404, {"error": "not found (only the last few checks are kept)"}
                    )
                return self._send(200, open(f, "rb").read(), "image/png")
            if u.path == "/img/viewer_thumb":
                c = viewer_centre(cfg, qs)
                try:
                    img, ok = viewer().crop(int(qs["i"]), c, int(qs.get("binning", cfg["binning"])))
                # another centre / binning of a cached run without its raw frames: blank
                except RuntimeError:
                    img = np.zeros((512, 512), np.float32)
                return self._send(
                    200,
                    png([img[128:384, 128:384]], ncol=1, size=int(qs.get("size", 96)), log=True),
                    "image/png",
                )
            return self._send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            return self._err(e)


LOCAL_ONLY = [True]  # main: bound to a loopback address (`Handler._foreign`)


def main():
    ap = argparse.ArgumentParser(
        description=f"{APP_NAME}: a local web GUI for single-shot CDI data"
    )
    ap.add_argument(
        "--state",
        default=STATE,
        help="the GUI's state directory (configuration, refinement trials, "
        "assistant conversation, exports); default $CDI_WORKBENCH_STATE or ./workbench_state",
    )
    ap.add_argument(
        "--logs",
        default=LOGS,
        help="the job log directory; default $CDI_WORKBENCH_LOGS or ./workbench_logs",
    )
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="local only by default (open it through an SSH tunnel); the GUI "
        "has no authentication: do not bind it to a public address",
    )
    a = ap.parse_args()
    LOCAL_ONLY[0] = a.host in (
        "127.0.0.1",
        "localhost",
        "::1",
    )  # then requests from elsewhere are refused
    set_dirs(a.state, a.logs)
    os.makedirs(STATE, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    print(f"{APP_NAME} on http://{a.host}:{a.port} (state {STATE}, logs {LOGS})", flush=True)
    threading.Thread(target=watcher, daemon=True).start()
    threading.Thread(target=dispatch_waiting, daemon=True).start()
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
