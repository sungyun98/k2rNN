"""Data locations, run logs and the detector code of the processing steps.

Every location comes from an environment variable (the GUI sets them for each step it starts;
from a shell, export them before calling a step). Nothing has a machine-specific default: an
unset location is empty, and a step that needs it stops with a message naming the variable.

Environment variables
---------------------
CDI_DATA
    The data directory: every step writes its outputs under it (file layout below). Required by
    all steps.
CDI_CACHE
    The photon-cache directory (default ``<CDI_DATA>/cache``); the GUI also keeps the hit labels
    there (``labels_user.csv``).
CDI_RAW
    The raw-data directories holding the run directories, separated by ``os.pathsep`` (``:``).
    Needed by steps 1-3 (and the run viewer).
CDI_LOG
    The run logs (CSV, one row per run; e.g. a spreadsheet exported as CSV), separated by
    ``os.pathsep``. Needed by step 1.
CDI_LOG_COLS
    JSON ``{"series", "run", "fluence", "delay"}`` -> the log's column names (default:
    ``Prefix`` (the series, the prefix of the run's raw file names), ``Run #``, ``Fluence``
    (any unit; 0 = no pump) and ``Delay`` (in ps)).
CDI_FILTER
    Only the log rows whose series contains one of these texts: a JSON list or one text (default
    empty: all rows).
CDI_REFLABELS
    Optional reference label files, separated by ``os.pathsep``: CSV files with the columns
    series, run, shot and label (Single / Multiple; older files: Non-single); the source of a file is its name without
    the ``labels_`` prefix.
CDI_DETECTOR
    The detector code: the path of a Python file with the geometry and the raw-file layout, or the
    name of a bundled one (``jf4m_palxfel_v1``, ``jf4m_palxfel_v2``, ``jf4m_palxfel_v3`` in
    ``workbench/detectors``). Default: ``jf4m_palxfel_v3`` (JUNGFRAU 4M at PAL-XFEL, from 2025A).

File layout of the data directory (step numbers as in the GUI)
-------------------------------------------------------------
::

    index.csv                              1   the shots of the runs (series, run, position, counter,
                                               shot, key, pulse_id, fluence, delay)
    calibration.json                       2a  the detector calibration (histogram bins, provisional
                                               gain, bad-value cut)
    beam_centre.json                       2b  the beam centre (Friedel symmetry of sampled shots)
    <cache directory>/<series>_<run>.h5    3a / 3b  the photon cache (one file per run)
    photon_stats/{photon.json, shots.csv}  4   the gain and the photons per shot
    processing/<name>/                     5-7 one processing (the GUI's "processing name"):
        templates.h5, shots.csv, hits_summary.json          5  background templates and hits
        recon.npy, view.npy, quality.csv, emb_realspace.npy,
        emb_pattern.npy, recon_summary.json                 6  reconstructions, metrics, embeddings
        grouping/<grouping>/groups.csv, summary.json,
        groups.png, cases_*                                 7a / 7b  k-means groups
        grouping/<grouping>/names.json, panels/                 the VLM's group names (optional)
        recommend/, delay_tree/                                 recommendations and delay tree
"""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import json
import os

DETECTORS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "detectors")
DEFAULT_DETECTOR = "jf4m_palxfel_v3"  # the latest bundled detector code
DEFAULT_LOG_COLS = {"series": "Prefix", "run": "Run #", "fluence": "Fluence", "delay": "Delay"}


@contextlib.contextmanager
def atomic_open(path: str, mode: str = "w", **kw):
    """A file written whole or not at all: written to ``<path>.tmp`` and renamed when the block ends without an
    error, so a step killed while writing leaves its earlier output (the steps' state takes an existing output as
    done)."""
    tmp = f"{path}.tmp"
    try:
        with open(tmp, mode, **kw) as fh:
            yield fh
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _split(value: str | None) -> list[str]:
    """Split an ``os.pathsep``-separated list, dropping empty entries."""
    return [x for x in (value or "").split(os.pathsep) if x]


def _filters(value: str | None) -> list[str]:
    """``CDI_FILTER`` as a list of texts (a JSON list or one text; empty: no filter)."""
    v = (value or "").strip()
    if not v:
        return []
    return [x for x in (json.loads(v) if v.startswith("[") else [v]) if x]


def _detector_file(value: str | None) -> str:
    """The detector code's file from ``CDI_DETECTOR`` (a path or a bundled module name)."""
    v = (value or "").strip() or DEFAULT_DETECTOR
    if os.sep not in v and not v.endswith(".py"):
        return os.path.join(DETECTORS, v + ".py")
    return v


DATA = os.environ.get("CDI_DATA") or ""
CACHE = os.environ.get("CDI_CACHE") or (os.path.join(DATA, "cache") if DATA else "")
RAW = os.environ.get("CDI_RAW") or ""
LOG = os.environ.get("CDI_LOG") or ""
REFLABELS = _split(os.environ.get("CDI_REFLABELS"))
LOG_COLS = {**DEFAULT_LOG_COLS, **json.loads(os.environ.get("CDI_LOG_COLS") or "{}")}
DETECTOR = _detector_file(os.environ.get("CDI_DETECTOR"))
FILTERS = _filters(os.environ.get("CDI_FILTER"))


class ConfigurationError(SystemExit):
    """A required location is not configured (stops a step with a message)."""


def Require(name: str, value: str) -> str:
    """Return ``value``, or stop with a message naming the environment variable if it is empty.

    Parameters
    ----------
    name : str
        The environment variable, e.g. ``"CDI_DATA"``.
    value : str
        Its value as read at import.

    Returns
    -------
    str
        ``value``.
    """
    if not value:
        raise ConfigurationError(f"{name} is not set (see workbench/lib/paths.py)")
    return value


def data_dir() -> str:
    """The data directory (``CDI_DATA``; required)."""
    return Require("CDI_DATA", DATA)


def cache_dir() -> str:
    """The photon-cache directory (``CDI_CACHE``, default ``<CDI_DATA>/cache``)."""
    return Require("CDI_CACHE (or CDI_DATA)", CACHE)


def raw_dirs() -> str:
    """The raw-data directories (``CDI_RAW``; required by steps 1-3)."""
    return Require("CDI_RAW", RAW)


# ---- the files of the steps ------------------------------------------------------------------
def index_file() -> str:
    return os.path.join(data_dir(), "index.csv")


def calibration_file() -> str:
    return os.path.join(data_dir(), "calibration.json")


def centre_file() -> str:
    return os.path.join(data_dir(), "beam_centre.json")


def photon_dir() -> str:
    return os.path.join(data_dir(), "photon_stats")


def cache_file(series: str, run, cache: str | None = None) -> str:
    """The photon-cache file of a run, ``<cache>/<series>_<run:05d>.h5``."""
    return os.path.join(cache or cache_dir(), f"{series}_{int(run):05d}.h5")


def processing_dir(name: str) -> str:
    return os.path.join(data_dir(), "processing", name)


def grouping_dir(name: str, grouping: str) -> str:
    return os.path.join(processing_dir(name), "grouping", grouping)


def gain() -> float:
    """The gain of step 4 in raw units per photon."""
    with open(os.path.join(photon_dir(), "photon.json")) as f:
        return float(json.load(f)["gain_raw_per_ph"])


def keep_series(series: str) -> bool:
    """True if a series contains one of the filters (no filter: every series)."""
    return not FILTERS or any(f in series for f in FILTERS)


def reference_rows():
    """The reference labels as rows ``{series, run, shot, source, label}``.

    Yields
    ------
    dict
        One row per labelled shot; ``label`` is Single or Multiple (older files: Non-single), ``source`` the file name
        without the ``labels_`` prefix.
    """
    for f in REFLABELS:
        if not os.path.exists(f):
            continue
        src = os.path.splitext(os.path.basename(f))[0]
        src = src[len("labels_") :] if src.startswith("labels_") else src
        with open(f, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                yield {
                    "series": r["series"],
                    "run": r["run"],
                    "shot": r["shot"],
                    "source": src,
                    "label": r["label"],
                }


def run_conditions() -> dict:
    """``{(series, run, shot): (fluence, delay)}`` from the index (in the log's units)."""
    with open(index_file()) as f:
        return {
            (r["series"], r["run"], r["shot"]): (float(r["fluence"]), float(r["delay"]))
            for r in csv.DictReader(f)
        }


_DET = None


def detector():
    """The detector module, loaded once from ``DETECTOR`` (``CDI_DETECTOR``)."""
    global _DET
    if _DET is None:
        if not os.path.exists(DETECTOR):
            raise ConfigurationError(f"detector code not found: {DETECTOR} (CDI_DETECTOR)")
        spec = importlib.util.spec_from_file_location("cdi_detector", DETECTOR)
        det = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(det)
        _DET = det
    return _DET


def read_log(path: str | None = None) -> list[dict]:
    """Read the run log(s).

    Parameters
    ----------
    path : str or None
        Log files separated by ``os.pathsep`` (default ``CDI_LOG``), read in turn; UTF-8 with or
        without a byte-order mark; the columns from ``CDI_LOG_COLS``.

    Returns
    -------
    list of dict
        Rows ``{series, run, fluence, delay, raw}``; rows without a run number are skipped.

    Raises
    ------
    SystemExit
        If a configured column is missing from a log (the message names it and lists the
        log's columns).
    """
    path = Require("CDI_LOG", LOG) if path is None else path
    rows = []
    for p in _split(path):
        with open(p, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            header = [h for h in (reader.fieldnames or []) if h]
            missing = [f"{k}: {v!r}" for k, v in LOG_COLS.items() if v not in header]
            if missing:
                raise SystemExit(
                    f"run log {p}: no column(s) {', '.join(missing)} (set the log columns, "
                    f"CDI_LOG_COLS; the log has the columns {header})"
                )
            for r in reader:
                try:
                    run = int(float(r[LOG_COLS["run"]]))
                except (TypeError, ValueError, KeyError):
                    continue
                rows.append(
                    {
                        "series": r[LOG_COLS["series"]].strip(),
                        "run": run,
                        "fluence": r[LOG_COLS["fluence"]],
                        "delay": r[LOG_COLS["delay"]],
                        "raw": r,
                    }
                )
    return rows
