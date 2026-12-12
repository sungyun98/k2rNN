"""The state of the processing steps for the GUI: which steps are done, which must run and why, which can update
only the new data, the order to run them in, and the files the GUI and its steps make (the Files dialog).

How a step's state is found (no step is assumed done because it ran once):
- its outputs: missing -> "run" (never run, or removed);
- its inputs: when a step finishes, the GUI records the signature of the inputs it ran with (the configuration it used,
  the hashes or modification stamps of the upstream outputs) in <data directory>/workbench_steps.json; a different
  signature now -> "outdated", with the reasons (e.g. "the beam centre changed"); an output made before this record
  existed is adopted unless an upstream output is newer;
- its data: the per-run stamps the steps keep in their own outputs (the cache files' stamps in photon.json, step 4's
  stamp of every run in hits_summary.json, step 5's in recon_summary.json) -> new, changed or removed runs: "update",
  done with ``--add`` (only those runs; the global parameters of the last full call kept) unless more than half of the
  runs changed (then in full); the steps over the whole data pool (7a grouping, + recommendations and tree)
  always run on all data.
Steps whose upstream will run first are "after" it. Steps 3b (chosen runs) and 7b (per-case grouping) are optional.
"""

import csv
import glob
import hashlib
import json
import os
import shutil
import threading
import time

from workbench.steps.grouping import grouping_name

ORDER = ["s1_index", "s2a_calibrate", "s2b_centre", "s3a_cache", "s4_photons", "s5_hits", "s6_reconstruct", "s7a_group",
         "s7b_group_cases", "recommend", "delay_tree"]  # fmt: skip
DEPS = {"s1_index": [], "s2a_calibrate": ["s1_index"], "s2b_centre": ["s1_index", "s2a_calibrate"],
        "s3a_cache": ["s1_index", "s2a_calibrate", "s2b_centre"], "s3b_cache_runs": ["s2a_calibrate", "s2b_centre"],
        "s4_photons": ["s3a_cache"], "s5_hits": ["s4_photons"], "s6_reconstruct": ["s5_hits"],
        "s7a_group": ["s6_reconstruct"], "s7b_group_cases": ["s7a_group"],
        "recommend": ["s6_reconstruct", "s7a_group"], "delay_tree": ["s6_reconstruct"]}  # fmt: skip
ADD_STEPS = {"s4_photons", "s5_hits", "s6_reconstruct"}  # with an --add mode
# an output made before the record is adopted unless the output of one of these is newer (the inputs that change its
# result; e.g. a new index does not outdate the calibration, and the cache is checked run by run)
ADOPT_DEPS = {"s2b_centre": ["s2a_calibrate"], "s5_hits": ["s4_photons"], "s6_reconstruct": ["s5_hits"],
              "s7a_group": ["s6_reconstruct"], "s7b_group_cases": ["s7a_group"],
              "recommend": ["s6_reconstruct", "s7a_group"], "delay_tree": ["s6_reconstruct"]}  # fmt: skip
# what a step reads and writes (a step does not start while a running job writes what it reads or writes, or reads
# what it writes); "gpu:all": steps 5 and 6 use every GPU
IO = {"s1_index": ({"logs"}, {"index"}), "s2a_calibrate": ({"index"}, {"calib"}),
      "s2b_centre": ({"index", "calib"}, {"centre"}), "s3a_cache": ({"index", "calib", "centre"}, {"cache"}),
      "s3b_cache_runs": ({"index", "calib", "centre"}, {"cache"}), "s4_photons": ({"cache", "calib"}, {"photons"}),
      "s5_hits": ({"cache", "photons", "index"}, {"P:hits", "gpu:all"}),
      "s6_reconstruct": ({"cache", "photons", "P:hits"}, {"P:recon", "gpu:all"}),
      "s7a_group": ({"P:recon", "index", "gpu"}, {"P:group:G"}), "s7b_group_cases": ({"P:recon", "index", "gpu"}, {"P:group:G"}),
      "recommend": ({"P:recon", "P:group:G", "labels", "gpu"}, {"P:recommend", "export"}),
      "delay_tree": ({"P:recon", "index", "labels", "gpu"}, {"P:tree", "export"})}  # fmt: skip
WHY = {  # signature parts -> the reason shown
    "run_logs": "the run logs changed",
    "log_cols": "the run-log columns changed",
    "filter": "the prefixes to include changed",
    "raw": "the raw data directories changed",
    "detector": "the detector code changed",
    "calibration": "the detector calibration (step 2a) changed",
    "centre": "the beam centre changed",
    "binnings": "the binning changed",
    "saturation": "the saturation threshold changed",
    "cache": "the photon-cache settings changed (step 3a caches every run again)",
    "cache_dir": "the cache directory changed",
    "gain": "the gain of step 4 changed (step 4 ran in full)",
    "binning": "the binning changed",
    "model": "the k2rNN checkpoint changed",
    "labels5": "the labels that step 5 uses changed (Non-hit labels, Single / Multiple labels on its non-hits, or White / Dark run "
    "labels)",
    "encoder": "the vision encoder changed",
    "recon": "the reconstructions changed (step 6)",
    "index": "the index changed (step 1)",
    "shots": "the indexed shots changed (step 1)",
    "grouping": "the grouping settings changed",
    "groups": "the groups changed (step 7a)",
    "labels": "the labels changed (yours or the reference files)",
    "features": "the recommendation settings changed",
    "singles": "the labelled singles changed",
    "finals": "the chosen final (refined) images changed",
    "tree": "the delay-tree settings changed",
    "excess_sigma": "the no-excess threshold changed",
    "method5": "the step-5 method changed",
    "keep": "the kept / excluded groups changed (Groups tab)",
}
# the upstream steps whose new result can change a step's result (for "after"): a new index (step 1) changes the cache's
# runs, the conditions (7a, the tree), not the calibration or the centre
CONTENT_DEPS = {"s2b_centre": ["s2a_calibrate"], "s3a_cache": ["s1_index", "s2a_calibrate", "s2b_centre"],
                "s4_photons": ["s3a_cache"], "s5_hits": ["s4_photons"], "s6_reconstruct": ["s5_hits"],
                "s7a_group": ["s6_reconstruct", "s1_index"], "s7b_group_cases": ["s7a_group"],
                "recommend": ["s6_reconstruct", "s7a_group"], "delay_tree": ["s6_reconstruct", "s1_index"]}  # fmt: skip
LOCK = threading.Lock()
_HASH: dict = {}
_SCAN: dict = {}
_ROWS: dict = {}


# ---------- small helpers ----------------------------------------------------------------------------------------------
def stamp(f):
    try:
        st = os.stat(f)
        return [st.st_mtime_ns, st.st_size]
    except OSError:
        return None


def fhash(f):
    """The content hash of a (small) file, kept until it changes; None if missing."""
    s = stamp(f)
    if s is None:
        return None
    if f not in _HASH or _HASH[f][0] != s:
        h = hashlib.sha1()
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        _HASH[f] = (s, h.hexdigest()[:16])
    return _HASH[f][1]


def jhash(o) -> str:
    return hashlib.sha1(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()[:16]


def jload(f, default=None):
    """A JSON file, kept until it changes."""
    s = stamp(f)
    if s is None:
        return default
    k = ("json", f)
    if k not in _ROWS or _ROWS[k][0] != s:
        try:
            _ROWS[k] = (s, json.load(open(f)))
        except (OSError, ValueError):
            return default
    return _ROWS[k][1]


def index_runs(D) -> dict:
    """{"series_run05d": shots} of the index, kept until it changes."""
    f = os.path.join(D, "index.csv")
    s = stamp(f)
    if s is None:
        return {}
    k = ("index", f)
    if k not in _ROWS or _ROWS[k][0] != s:
        n = {}
        for r in csv.DictReader(open(f)):
            n[f"{r['series']}_{int(r['run']):05d}"] = (
                n.get(f"{r['series']}_{int(r['run']):05d}", 0) + 1
            )
        _ROWS[k] = (s, n)
    return _ROWS[k][1]


def scan(d, suffix=".h5") -> dict:
    """{name without suffix: [mtime_ns, size]} of a directory's files, kept until the directory changes (a new,
    renamed or removed file changes the directory's own modification time)."""
    s = stamp(d)
    if s is None:
        return {}
    k = (d, suffix)
    if k not in _SCAN or _SCAN[k][0] != s:
        out = {}
        for e in os.scandir(d):
            if e.name.endswith(suffix) and not e.name.endswith(".tmp" + suffix):
                try:
                    st = e.stat()
                    out[e.name[: -len(suffix)]] = [st.st_mtime_ns, st.st_size]
                except OSError:
                    pass
        _SCAN[k] = (s, out)
    return _SCAN[k][1]


def mtime(f):
    s = stamp(f)
    return s[0] / 1e9 if s else None


def pattern_features(w) -> tuple[str, float]:
    """A pattern-embedding weight (0-1; empty = 0) -> the steps' (--features, --w2): real / pattern / both."""
    w = min(max(float(w or 0.0), 0.0), 1.0)
    return ("real" if w <= 0 else "pattern" if w >= 1 else "both"), w


def feature_inputs(w, prep, w_before, tree=False) -> list:
    """What the features of the recommendations / the tree depend on: the feature name and, for the recommendations,
    the pattern scaling; the weight only when it differs from the default (``w_before``: 0.5 / 0.25), the tree's
    pattern scaling only when it is not "z"."""
    f, w = pattern_features(w)
    out = [f] if tree else [f, prep]
    if f == "both" and w != w_before:
        out.append(w)
    if tree and f != "real" and (prep or "z") != "z":
        out.append(prep)
    return out


def proc_name(cfg):
    return cfg.get("processing") or "main"


def step_key(step, cfg, H) -> str:
    """The record key of a step: the data steps once per data directory, steps 5, 6 and + per processing, 7 per
    grouping."""
    P = proc_name(cfg)
    if step in ("s3a_cache", "s3b_cache_runs"):
        return f"s3a_cache@{os.path.abspath(H.C(cfg))}"
    if step in ("s5_hits", "s6_reconstruct", "recommend", "delay_tree"):
        return f"{step}@{P}"
    if step in ("s7a_group", "s7b_group_cases"):
        return f"{step}@{P}/{grouping_name(cfg.get('pattern_weight'), cfg.get('pattern_prep'))}"
    return step


def pattern_weight_sig(cfg):
    """Step 7's pattern-embedding weight as recorded: empty and 0 alike (no pattern embedding; )."""
    w = cfg.get("pattern_weight")
    return float(w) if w not in (None, "") and float(w) > 0 else None


def tags(step, cfg, H):
    """IO tags of a step with the processing and grouping filled in."""
    r, w = IO.get(step, (set(), set()))
    P = proc_name(cfg)
    G = (
        grouping_name(cfg.get("pattern_weight"), cfg.get("pattern_prep"))
        if step.startswith("s7")
        else os.path.basename(H.GD(cfg))
    )
    f = lambda s: {t.replace("P:", f"proc:{P}:").replace(":G", f":{G}") for t in s}  # noqa: E731
    return f(r), f(w)


def overlaps(a: set, b: set) -> bool:
    for x in a:
        for y in b:
            if x == y or x.startswith(y + ":") or y.startswith(x + ":"):
                return True
            if "gpu:all" in (x, y) and "gpu" in (x.split(":")[0], y.split(":")[0]):
                return True
    return False


def conflict(step, cfg, H, running) -> str | None:
    """A running job this step must wait for (its title), or None."""
    r, w = tags(step, cfg, H)
    for j in running:
        rr, ww = j["tags"]
        if overlaps(w, rr | ww) or overlaps(r, ww):
            return j["title"]
    return None


# ---------- the record of the finished steps ---------------------------------------------------------------------------
def manifest_file(cfg, H):
    return os.path.join(H.D(cfg), "workbench_steps.json")


def records(cfg, H) -> dict:
    return jload(manifest_file(cfg, H), {}) or {}


def record(cfg, H, key, sig, mode=None, note=None):
    # e.g. a test server on shared data: never write the steps' records
    if os.environ.get("CDI_WORKBENCH_NO_RECORDS"):
        return
    with LOCK:
        f = manifest_file(cfg, H)
        m = dict(records(cfg, H))
        m[key] = {
            "sig": sig,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            **({"note": note} if note else {}),
        }
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f + ".tmp", "w") as fh:
            json.dump(m, fh, indent=1)
        os.replace(f + ".tmp", f)


# ---------- the signatures (inputs) of the steps -----------------------------------------------------------------------
def centre_values(cfg, H):
    c = jload(H.centre_path(cfg))
    try:
        return [
            round(float(c["summary"]["global_row"]), 3),
            round(float(c["summary"]["global_col"]), 3),
        ]
    except (TypeError, KeyError, ValueError):
        return None


def binnings(cfg):
    return "2" if str(cfg.get("binning")) == "2" else f"2,{cfg.get('binning')}"


_SHOTS: dict = {}


def index_shots(D):
    """The hash of the indexed shots (series, run, shot) only, kept until the index changes: a corrected fluence or
    delay in the run log changes the index but not the shots (7a does not use the conditions; 7b and + do)."""
    f = os.path.join(D, "index.csv")
    s = stamp(f)
    if s is None:
        return None
    if f not in _SHOTS or _SHOTS[f][0] != s:
        h = hashlib.sha1()
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                h.update(f"{r['series']}|{r['run']}|{r['shot']};".encode())
        _SHOTS[f] = (s, h.hexdigest())
    return _SHOTS[f][1]


def recon_stamp(cfg, H):
    return stamp(os.path.join(H.PD(cfg), "quality.csv"))


def signature(step, cfg, H) -> dict:
    D, PD = H.D(cfg), H.PD(cfg)
    if step == "s1_index":
        return {"run_logs": [fhash(p) for p in H.as_list(cfg.get("run_log"))],
                "log_cols": [cfg.get(k) for k in ("log_col_series", "log_col_run", "log_col_fluence", "log_col_delay")],
                "filter": H.as_list(cfg.get("sample_filter")), "raw": H.as_list(cfg.get("raw_dir")),
                "detector": fhash(cfg.get("detector_code") or "")}  # fmt: skip
    if step == "s2a_calibrate":
        return {"detector": fhash(cfg.get("detector_code") or "")}
    if step == "s2b_centre":
        return {"calibration": fhash(os.path.join(D, "calibration.json"))}
    if step in ("s3a_cache", "s3b_cache_runs"):
        sat = cfg.get("saturation")
        return {"calibration": fhash(os.path.join(D, "calibration.json")), "centre": centre_values(cfg, H),
                "binnings": binnings(cfg), "saturation": None if sat in (None, "") else [float(sat), cfg.get("saturation_unit")]}  # fmt: skip
    if step == "s4_photons":
        return {
            "cache": jhash(signature("s3a_cache", cfg, H)),
            "cache_dir": os.path.abspath(H.C(cfg)),
        }
    if step == "s5_hits":
        ph = jload(os.path.join(D, "photon_stats", "photon.json"), {}) or {}
        return {
            "gain": ph.get("gain_raw_per_ph"),
            "binning": int(cfg.get("binning") or 2),
            "labels5": H.LABELS5(cfg),
            # None for the all-shot method, as the records made before the method could be chosen
            "method5": None if H.METHOD5(cfg) == "dq_all" else H.METHOD5(cfg),
        }
    if step == "s6_reconstruct":
        hs = jload(os.path.join(PD, "hits_summary.json"), {}) or {}
        return {"cache_dir": os.path.abspath(H.C(cfg)), "binning": (hs.get("summary") or {}).get("binning"),
                "model": H.MODEL(cfg), "excess_sigma": float(cfg.get("excess_sigma") or 0.0),
                "encoder": H.ENCODER(cfg) or None}  # fmt: skip
    if step in ("s7a_group", "s7b_group_cases"):
        g = {"recon": recon_stamp(cfg, H), "index": fhash(os.path.join(D, "index.csv")),
             "grouping": [cfg.get("kmin_share"), cfg.get("kmax"), pattern_weight_sig(cfg), cfg.get("pattern_prep")]}  # fmt: skip
        # the full-data grouping does not use the conditions: only the shots count
        if step == "s7a_group":
            g["shots"] = index_shots(D)
            del g["index"]
        if step == "s7b_group_cases":
            gd = os.path.join(
                PD, "grouping", grouping_name(cfg.get("pattern_weight"), cfg.get("pattern_prep"))
            )
            g["groups"] = stamp(os.path.join(gd, "groups.csv"))
        return g
    if step == "recommend":
        return {"labels": H.labels_hash(cfg), "groups": stamp(os.path.join(H.GD(cfg), "groups.csv")),
                "recon": recon_stamp(cfg, H), "features": feature_inputs(cfg.get("recommend_pattern_weight"), cfg.get("pattern_prep"), 0.5),
                "keep": H.keep_hash(cfg)}  # fmt: skip
    if step == "delay_tree":
        return {"singles": H.singles_hash(cfg), "finals": H.finals_hash(cfg), "recon": recon_stamp(cfg, H),
                "index": fhash(os.path.join(D, "index.csv")),
                "tree": [*feature_inputs(cfg.get("tree_pattern_weight"), cfg.get("pattern_prep"), 0.25, tree=True), cfg.get("tree_round_aspect"), cfg.get("tree_sectors"),
                         cfg.get("tree_min_cell"), cfg.get("tree_baseline"), cfg.get("tree_aspect_cuts"),
                         *([cfg["tree_polygon"]] if (cfg.get("tree_polygon") or "auto") != "auto" else [])]}  # fmt: skip
    return {}


def outputs(step, cfg, H) -> list:
    """The files whose existence makes a step done (one per step is enough for most)."""
    D, PD = H.D(cfg), H.PD(cfg)
    g = os.path.join(
        PD, "grouping", grouping_name(cfg.get("pattern_weight"), cfg.get("pattern_prep"))
    )
    return {"s1_index": [f"{D}/index.csv"], "s2a_calibrate": [f"{D}/calibration.json"], "s2b_centre": [H.centre_path(cfg)],
            "s4_photons": [f"{D}/photon_stats/photon.json", f"{D}/photon_stats/shots.csv"],
            "s5_hits": [f"{PD}/hits_summary.json", f"{PD}/shots.csv", f"{PD}/templates.h5"],
            "s6_reconstruct": [f"{PD}/{n}" for n in ("recon_summary.json", "quality.csv", "recon.npy", "view.npy",
                                                     "emb_realspace.npy", "emb_pattern.npy")],
            "s7a_group": [f"{g}/summary.json", f"{g}/groups.csv"], "s7b_group_cases": [f"{g}/cases_summary.json"],
            "recommend": [f"{PD}/recommend/scores.csv"],
            "delay_tree": [f"{PD}/delay_tree/tree.json"]}.get(step, [])  # fmt: skip


# ---------- per-run changes (the steps with --add) ------------------------------------------------------------------
def run_changes(step, cfg, H):
    """(added, changed, removed, recorded) runs of a step against its upstream, or None if not applicable."""
    D, PD = H.D(cfg), H.PD(cfg)
    if step == "s4_photons":
        ph = jload(f"{D}/photon_stats/photon.json")
        if not ph:
            return None
        files = scan(H.C(cfg))
        tab = {
            f"{t['series']}_{int(t['run']):05d}": t.get("cache_stamp")
            for t in ph.get("runs_table", [])
        }
        fail = ph.get("failed", {})
        add = [k for k in files if k not in tab and fail.get(k) != files[k]]
        chg = [k for k in files if k in tab and tab[k] is not None and tab[k] != files[k]]
        rem = [k for k in tab if k not in files]
        return add, chg, rem, len(tab)
    if step == "s5_hits":
        ph, hs = jload(f"{D}/photon_stats/photon.json"), jload(f"{PD}/hits_summary.json")
        if not ph or not hs:
            return None
        cur = {f"{t['series']}:{t['run']}": t.get("updated", "") for t in ph.get("runs_table", [])}
        pin = hs.get("inputs") or {k: "" for k in hs.get("runs", {})}
        add = [k for k in cur if k not in pin]
        # a record without "inputs" holds only the runs with a template: a run of step 4 without one (all shots dark)
        # is not counted, a run added by step 4 since (it has a stamp) is
        if not hs.get("inputs"):
            add = [k for k in add if cur[k]]
        chg = [k for k in cur if k in pin and pin[k] != cur[k]]
        rem = [k for k in pin if k not in cur]
        return add, chg, rem, len(pin)
    if step == "s6_reconstruct":
        hs, rs = jload(f"{PD}/hits_summary.json"), jload(f"{PD}/recon_summary.json")
        if not hs or not rs:
            return None
        cur = {k: m.get("updated", "") for k, m in hs.get("runs", {}).items()}
        pin = rs.get("run_stamps") or {k: "" for k in cur}  # no stamps recorded: taken as current
        add = [k for k in cur if k not in pin]
        chg = [k for k in cur if k in pin and pin[k] != cur[k]]
        rem = [k for k in pin if k not in cur]
        return add, chg, rem, len(pin)
    return None


def cache_check(cfg, H):
    """Step 3a: (index runs not cached, of them failed in the last call, cached runs not in the index)."""
    idx = index_runs(H.D(cfg))
    files = scan(H.C(cfg))
    miss = [k for k in idx if k not in files]
    prob = set()
    pf = os.path.join(H.C(cfg), "problems.txt")
    if os.path.exists(pf):
        for line in open(pf):
            p = line.split(":")[0].split()
            if len(p) >= 2 and p[-1].isdigit():
                prob.add(f"{' '.join(p[:-1])}_{int(p[-1]):05d}")
    return miss, [k for k in miss if k in prob], [k for k in files if k not in idx]


def cache_config_ok(cfg, H) -> str | None:
    """Without a record: does the newest cache file have this calibration, centre, binning and saturation? None if
    yes, else the reason."""
    import h5py

    files = scan(H.C(cfg))
    if not files:
        return None
    newest = max(files, key=lambda k: files[k][0])
    try:
        with h5py.File(os.path.join(H.C(cfg), newest + ".h5"), "r") as f:
            c = json.loads(f.attrs["config"])
    except Exception as e:  # noqa: BLE001
        return f"the cache cannot be checked ({type(e).__name__})"
    cal = jload(os.path.join(H.D(cfg), "calibration.json"), {}) or {}
    if any(
        c.get(k) != cal.get(k)
        for k in ("hist_lo", "hist_bw", "hist_nb", "gain_provisional", "sigma_cut")
    ):
        return WHY["calibration"]
    cv = centre_values(cfg, H)
    if cv is None or [round(float(x), 3) for x in c.get("beam_centre", [0, 0])] != cv:
        return WHY["centre"]
    if any(f"crop{b}" not in c for b in binnings(cfg).split(",") if b != "2"):
        return WHY["binnings"]
    sat = cfg.get("saturation")
    if (sat in (None, "")) != (c.get("saturation_raw") is None):
        return WHY["saturation"]
    return None


# ---------- the state of every step ------------------------------------------------------------------------------------
def status(cfg, H, running=()) -> dict:
    """{"steps": [{step, key, state, reasons, mode, after, ...}], "plan": [(step, mode)], "summary"}.
    state: done / run (never run or output missing) / outdated / update (new data: --add) / running / blocked (cannot
    run yet: e.g. no labels) / skip (not used) / optional."""
    recs = records(cfg, H)
    run_keys = {j["key"]: j for j in running}
    st = {}
    for step in ORDER:
        key = step_key(step, cfg, H)
        s = {"step": step, "key": key, "state": "done", "reasons": [], "mode": None, "notes": []}
        st[step] = s
        outs = outputs(step, cfg, H)
        have = bool(outs) and all(os.path.exists(f) for f in outs)
        rec = recs.get(key)
        if key in run_keys or (
            step == "s3a_cache" and any(j["step"] == "s3b_cache_runs" for j in running)
        ):
            s["state"] = "running"
            continue
        if step == "s2b_centre" and cfg.get("centre_file") and os.path.abspath(cfg["centre_file"]) != os.path.abspath(
                os.path.join(H.D(cfg), "beam_centre.json")):  # fmt: skip
            s["state"] = "skip"
            s["notes"].append("a beam centre file is set (Advanced): step 2b is not used")
            if not os.path.exists(cfg["centre_file"]):
                s["state"], s["reasons"] = (
                    "blocked",
                    [f"the beam centre file {cfg['centre_file']} does not exist"],
                )
            continue
        if step == "s3a_cache":
            need = [w for f, w in ((os.path.join(H.D(cfg), "index.csv"), "the index (step 1)"),
                                   (os.path.join(H.D(cfg), "calibration.json"), "the calibration (step 2a)"),
                                   (H.centre_path(cfg), f"the beam centre file {cfg['centre_file']} (Advanced)" if cfg.get("centre_file")
                                    else "the beam centre (step 2b)")) if not os.path.exists(f)]  # fmt: skip
            if need:
                s["state"], s["reasons"] = "run", ["needs " + ", ".join(need)]
                continue
            sig = signature(step, cfg, H)
            miss, failed, extra = cache_check(cfg, H)
            n_idx = len(index_runs(H.D(cfg)))
            s["counts"] = {
                "runs": n_idx,
                "cached": n_idx - len(miss),
                "failed": len(failed),
                "extra": len(extra),
            }
            if rec is None and n_idx - len(miss) > 0:
                why = cache_config_ok(cfg, H)
                if why:
                    s["state"], s["reasons"] = "outdated", [why + ": every run is cached again"]
                    continue
                record(cfg, H, key, sig, note="adopted (made before the status record)")
                rec = {"sig": sig}
            if rec is not None and rec["sig"] != sig:
                s["state"] = "outdated"
                s["reasons"] = [
                    WHY.get(k, k)
                    for k in set(sig) | set(rec["sig"])
                    if rec["sig"].get(k) != sig.get(k)
                ] or ["the photon-cache settings changed"]
                s["reasons"][-1] += ": every run is cached again"
            elif n_idx - len(miss) == 0:
                s["state"], s["reasons"] = "run", ["not run yet"]
            elif len(miss) > len(failed):
                s["state"], s["mode"] = "update", "add"
                s["reasons"] = [
                    f"{len(miss) - len(failed)} of {n_idx} runs not cached (new runs or removed files)"
                ]
            if failed:
                s["notes"].append(
                    f"{len(failed)} runs could not be cached in the last call (problems.txt); 3a tries them again"
                )
            if extra:
                s["notes"].append(
                    f"{len(extra)} cached runs are not in the index (step 3b, or the index changed)"
                )
            continue
        if not have:
            s["state"] = "run"
            s["reasons"] = ["its output is missing (removed?)" if rec else "not run yet"]
            if step in ("s7b_group_cases",):
                s["state"] = "optional"
            if step in ("recommend", "delay_tree") and not rec:
                s["state"] = "optional"
            continue
        sig = signature(step, cfg, H)
        if rec is None:  # made before the record: adopted unless an upstream output is newer
            t_out = min(mtime(f) or 0 for f in outputs(step, cfg, H))
            newer = [d for d in ADOPT_DEPS.get(step, []) if st[d]["state"] != "skip"
                     and any((mtime(f) or 0) > t_out + 1 for f in outputs(d, cfg, H))]  # fmt: skip
            if newer:
                s["state"] = "outdated"
                s["reasons"] = [f"step {H.NUM[d]} ran after it" for d in newer]
            elif not any(st[d]["state"] == "running" for d in DEPS.get(step, [])):
                record(cfg, H, key, sig, note="adopted (made before the status record)")
                s["notes"].append("made before the status record: taken as current")
            continue
        diff = [k for k in set(sig) | set(rec["sig"]) if rec["sig"].get(k) != sig.get(k)]
        if step == "s6_reconstruct" and diff == [
            "excess_sigma"
        ]:  # applied to the kept rows by --add
            s["state"], s["mode"], s["reasons"] = "update", "add", [WHY["excess_sigma"]]
            q = os.path.join(H.PD(cfg), "quality.csv")
            if "template_photons" not in open(q).readline():
                s["mode"] = "full"  # an older quality.csv without the template photons
        elif diff:
            s["state"], s["reasons"] = "outdated", [WHY.get(k, k) for k in diff]
        if step in ADD_STEPS and s["state"] in ("done", "update"):
            ch = run_changes(step, cfg, H)
            if ch:
                add, chg, rem, n = ch
                if add or chg or rem:
                    s["state"] = "update"
                    s["reasons"].append({"s4_photons": "runs in the cache: ", "s5_hits": "runs of step 4: ",
                                         "s6_reconstruct": "runs of step 5: "}[step]
                                        + ", ".join(x for x in (f"{len(add)} new" if add else "", f"{len(chg)} changed"
                                                                if chg else "", f"{len(rem)} removed" if rem else "") if x))  # fmt: skip
                    s["mode"] = (
                        "full"
                        if len(add) + len(chg) + len(rem) > 0.5 * max(n, 1)
                        else (s["mode"] or "add")
                    )
                    s["counts"] = {
                        "added": len(add),
                        "changed": len(chg),
                        "removed": len(rem),
                        "recorded": n,
                    }
        if step == "recommend" and s["state"] != "done":
            s["optional"] = True
        if step == "delay_tree" and s["state"] != "done":
            s["optional"] = True
        if step == "s7b_group_cases" and s["state"] != "done":
            s["optional"] = True
    # cannot run: no labels / singles
    if st["recommend"]["state"] in ("run", "outdated", "update", "optional") and not H.labels_both(
        cfg
    ):
        st["recommend"]["blocked_by"] = (
            "label hits of both kinds first (Single and Multiple; yours or in the reference label files)"
        )
    if st["delay_tree"]["state"] in (
        "run",
        "outdated",
        "update",
        "optional",
    ) and not H.singles_hash(cfg):
        st["delay_tree"]["blocked_by"] = "label some singles first"
    # the steps after a pending upstream step
    pend = {
        k
        for k, v in st.items()
        if v["state"] in ("run", "outdated", "update", "running", "blocked")
    }
    for step in ORDER:
        up = [d for d in CONTENT_DEPS.get(step, []) if d in pend or st[d].get("after")]
        if up:
            st[step]["after"] = [H.NUM[d] for d in up]
    plan = plan_of(st)
    steps = [st[k] for k in ORDER]
    return {"steps": steps, "plan": plan, "likely": [k for k in ORDER if st[k].get("after") and k not in [p for p, _ in plan]
                                                     and st[k]["state"] != "optional"]}  # fmt: skip


def plan_of(st) -> list:
    """The steps to run now, in order: (step, mode); the optional steps only once made before (to keep them current),
    none that cannot run."""
    out = []
    for k in ORDER:
        s = st[k]
        if s["state"] not in ("run", "outdated", "update") or s.get("blocked_by"):
            continue
        if k in ("s7b_group_cases",) and s["state"] == "run":
            continue
        out.append((k, s["mode"] or "full"))
    return out


# ---------- the files of the GUI and its steps -------------------------------------------------------------------------
def _size(p):
    """(bytes, files, newest mtime) of a file or directory tree (symbolic links counted, not followed)."""
    if os.path.islink(p) or os.path.isfile(p):
        try:
            st = os.lstat(p)
            return st.st_size, 1, st.st_mtime
        except OSError:
            return 0, 0, 0
    n = c = 0
    t = 0.0
    for root, _, fs in os.walk(p):
        for f in fs:
            try:
                st = os.lstat(os.path.join(root, f))
                n, c, t = n + st.st_size, c + 1, max(t, st.st_mtime)
            except OSError:
                pass
    return n, c, t


def inventory(cfg, H) -> list:
    """[{category, items: [{id, label, paths, size, files, mtime, step, kind, note}]}]; kind: regen (made again by its
    step), user (your work: not made again), temp (made again when needed), input (yours, not deletable here)."""
    D, C, V = H.D(cfg), H.C(cfg), H.V(cfg)
    cats = []

    def item(id_, label, paths, step="", kind="regen", note=""):
        paths = [p for p in paths if os.path.lexists(p)]
        if not paths:
            return None
        sz = [_size(p) for p in paths]
        return {"id": id_, "label": label, "paths": paths, "size": sum(x[0] for x in sz), "files": sum(x[1] for x in sz),
                "mtime": max(x[2] for x in sz), "step": step, "kind": kind, "note": note}  # fmt: skip

    def cat(name, items, note=""):
        items = [x for x in items if x]
        # the total without counting nested items twice (e.g. a whole processing and its parts)
        if items:
            tops = [x for x in items if not any(y is not x and any(p.startswith(q + os.sep) for p in x["paths"] for q in y["paths"])
                                                for y in items)]  # fmt: skip
            cats.append(
                {
                    "category": name,
                    "items": items,
                    "note": note,
                    "size": sum(x["size"] for x in tops),
                }
            )

    cat("Index, calibration and beam centre (steps 1–2)", [
        item("data:index", "index.csv: the shots of every run", [f"{D}/index.csv"], "1"),
        item("data:calibration", "calibration.json: the detector calibration", [f"{D}/calibration.json"], "2a",
             note="a new calibration makes step 3a cache every run again"),
        item("data:centre", "beam_centre.json: the beam centre", [f"{D}/beam_centre.json"], "2b",
             note="a different centre makes step 3a cache every run again"),
        item("data:record", "workbench_steps.json: the GUI's record of the finished steps", [manifest_file(cfg, H)], "",
             "temp", "removing it makes the GUI take the present outputs as current again"),
    ])  # fmt: skip
    idx = index_runs(D)
    runs = []
    if os.path.isdir(C):
        for e in sorted(os.scandir(C), key=lambda e: e.name):
            if e.name.endswith(".h5") and not e.name.endswith(".tmp.h5"):
                k = e.name[:-3]
                runs.append(item(f"cache:run:{e.name}", e.name, [e.path], "3a",
                                 note="" if k in idx else "not in the index"))  # fmt: skip
        left = glob.glob(f"{C}/*.tmp") + glob.glob(f"{C}/*.err.json")
        runs.append(
            item(
                "cache:leftovers",
                "unfinished (.tmp) and error (.err.json) files",
                left,
                "3a",
                "temp",
            )
        )
        runs.append(
            item(
                "cache:problems",
                "problems.txt: the runs that failed in the last call",
                [f"{C}/problems.txt"],
                "3a",
                "temp",
            )
        )
    cat(f"Photon cache (steps 3a / 3b): {C}", runs, "one file per run")
    cat("Photon statistics (step 4)", [item("photons", "photon_stats/: the gain and the photons per shot",
                                            [f"{D}/photon_stats"], "4")])  # fmt: skip
    base = os.path.join(D, "processing")
    for P in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        pd = os.path.join(base, P)
        if not os.path.isdir(pd):
            continue
        it = [item(f"proc:{P}:all", f"the whole processing '{P}' (steps 5–7, +)", [pd], "5–7"),
              item(f"proc:{P}:hits", "templates and hits (templates.h5, shots.csv, hits_summary.json)",
                   [f"{pd}/{n}" for n in ("templates.h5", "shots.csv", "hits_summary.json")], "5"),
              item(f"proc:{P}:recon", "reconstructions, quality and embeddings (recon.npy, view.npy, quality.csv, "
                   "emb_*.npy, recon_summary.json)", [f"{pd}/{n}" for n in ("recon.npy", "view.npy", "quality.csv",
                   "emb_realspace.npy", "emb_pattern.npy", "recon_summary.json")], "6")]  # fmt: skip
        gdir = os.path.join(pd, "grouping")
        for g in sorted(os.listdir(gdir)) if os.path.isdir(gdir) else []:
            gd = os.path.join(gdir, g)
            it += [item(f"proc:{P}:group:{g}", f"grouping '{g}' (with its names and per-case groups)", [gd], "7a"),
                   item(f"proc:{P}:names:{g}", f"grouping '{g}': the group names from the assistant (names.json, cases_names.json, panels/)",
                        [f"{gd}/names.json", f"{gd}/cases_names.json", f"{gd}/panels"], "assistant",
                        note="made again only when you ask the assistant (Name groups)"),
                   item(f"proc:{P}:cases:{g}", f"grouping '{g}': the per-case groups (cases_*, cases/)",
                        [f"{gd}/cases_groups.csv", f"{gd}/cases_summary.json", f"{gd}/cases"], "7b")]  # fmt: skip
        it += [item(f"proc:{P}:recommend", "recommendations (recommend/)", [f"{pd}/recommend"], "+"),
               item(f"proc:{P}:tree", "delay tree and the assistant's comments (delay_tree/)", [f"{pd}/delay_tree"], "+",
                    note="the assistant's comments are made again only on request"),
               item(f"proc:{P}:leftovers", "unfinished files (.tmp, .recon_part_*)",
                    glob.glob(f"{pd}/*.tmp*") + glob.glob(f"{pd}/.recon_part*"), "", "temp"),
               item(f"proc:{P}:refine", "refinement trials and chosen final images (Refine tab)",
                    [os.path.join(H.STATE, "refine", P)], "", "user", "your refinement work: not made again")]  # fmt: skip
        cat(f"Processing '{P}'" + (" (in use)" if P == proc_name(cfg) else ""), it)
    refs = [os.path.abspath(f) for f in H.as_list(cfg.get("reference_labels"))]
    lab = [item("labels:user", "labels_user.csv: your hit labels (Hits tab)", [H.labels_file(cfg)], "", "user",
                "your labels: not made again"),
           item("labels:viewer", "labels_viewer.csv: your run viewer labels", [H.vlabels_file(cfg)], "",
                "input" if os.path.abspath(H.vlabels_file(cfg)) in refs else "user",
                "a reference label file now (Configuration)" if os.path.abspath(H.vlabels_file(cfg)) in refs
                else "your labels: not made again")]  # fmt: skip
    lab += [item(f"labels:ref:{i}", f"reference: {os.path.basename(f)}", [f], "", "input",
                 "a reference label file of the configuration (remove it there first)") for i, f in enumerate(refs)]  # fmt: skip
    cat("Labels", lab)
    vr = []
    if os.path.isdir(V):
        for e in sorted(os.scandir(V), key=lambda e: e.name):
            if e.name.endswith(".h5"):
                vr.append(item(f"viewer:run:{e.name}", e.name, [e.path], "run viewer", "temp",
                               "written again when the run is loaded from the raw files"))  # fmt: skip
    cat(
        f"Run viewer cache: {V}",
        vr,
        "the run viewer's own caches (the pipeline does not read them)",
    )
    S = H.STATE
    cat(f"GUI state: {S}", [
        item("gui:exports", "exports/: the exported hits (Refine tab)", [f"{S}/exports"], "", "user", "your exported files"),
        item("gui:tree_reps", "tree_reps.json: your chosen delay-tree node images", [f"{S}/tree_reps.json"], "", "user"),
        item("gui:tmp", "keep.json, singles.csv, finals.npz, labels_recommend.csv: inputs of the + steps",
             [f"{S}/{n}" for n in ("keep.json", "singles.csv", "finals.npz", "labels_recommend.csv")], "+", "temp",
             "written again when a + step starts"),
        item("gui:project", "project.json: the configuration, your group selection and the Refine queue", [H.PROJECT], "", "input",
             "the configuration (not deletable here)"),
    ])  # fmt: skip
    logs = sorted(glob.glob(os.path.join(H.LOGS, "*.log")))
    cat(f"Job logs: {H.LOGS}", [item("logs:finished", "the logs of the finished jobs",
                                     [f for f in logs if f not in H.running_logs()], "", "temp")])  # fmt: skip
    known = {"index.csv", "index_problems.json", "calibration.json", "beam_centre.json", "workbench_steps.json", "photon_stats", "processing",
             os.path.basename(C) if os.path.dirname(os.path.abspath(C)) == os.path.abspath(D) else "",
             os.path.basename(V) if os.path.dirname(os.path.abspath(V)) == os.path.abspath(D) else ""}  # fmt: skip
    other = [item(f"other:{n}", n, [os.path.join(D, n)], "", "input", "not made by the steps")
             for n in sorted(os.listdir(D)) if n not in known and not n.endswith(".tmp")] if os.path.isdir(D) else []  # fmt: skip
    cat("Other files in the data directory", other, "not made by the steps: listed only")
    return cats


def delete(cfg, H, ids: list) -> dict:
    """Remove the items of these ids (resolved here, never from paths sent by the page); inputs refused; every path
    must lie inside the data, cache, run viewer cache, GUI state or log directory."""
    inv = {it["id"]: it for c in inventory(cfg, H) for it in c["items"]}
    roots = [os.path.realpath(x) for x in (H.D(cfg), H.C(cfg), H.V(cfg), H.STATE, H.LOGS)]
    done, refused, freed = [], [], 0
    for i in ids:
        it = inv.get(i)
        if it is None:
            continue
        if it["kind"] == "input":
            refused.append(f"{it['label']}: not deletable here")
            continue
        for p in it["paths"]:
            parent = os.path.realpath(os.path.dirname(os.path.abspath(p)))
            if not any(
                parent == r or parent.startswith(r + os.sep) for r in roots
            ) or not os.path.lexists(p):
                if os.path.lexists(p):
                    refused.append(f"{p}: outside the GUI's directories")
                continue
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
        # freed only when every path of the item is gone
        if all(not os.path.lexists(p) for p in it["paths"]):
            freed += it["size"]
            done.append(it["label"])
    return {"deleted": done, "refused": refused, "freed": freed}
