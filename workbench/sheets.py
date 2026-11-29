"""The run log from a Google spreadsheet, read with the official gspread / google-auth packages (the optional
``sheets`` extra).

- The spreadsheet is read with a Google service account: its JSON key file (yours; never stored in the repository),
  and the document shared with the account's e-mail (``client_email`` in the key file). Only reading: nothing is
  written to Google.
- The four run-log columns are named by the configuration (``log_col_series``, ``log_col_run``, ``log_col_fluence``,
  ``log_col_delay``; default `DEFAULT_COLS`: Prefix, Run #, Fluence, Delay). Only these columns are kept (other
  columns and columns without a header are dropped); empty cells are missing values; the series (file-name prefix) is
  carried down (written once above its runs); rows with a missing value are skipped; the run number -> int, the
  fluence -> the first number in the cell (0 if none: not pumped), the delay -> float (in ps).
- The CSV: the four columns (same names), Cached, Log. Cached: the run's photon cache exists. Log keeps, newest first,
  what to check before the run is used:
  - ";P=<old>,D=<old>": the sheet changed the run's fluence or delay (the old values: a wrong entry corrected);
  - ";DIR_NOT_EXIST": the run's raw directory is missing (checked before any reading);
  - ";RAW_CORRUPTED": the raw files could not be read (steps 1 / 3);
  - ";DUPLICATE": the sheet lists the run more than once (the first row is used; the others are shown, not written);
  - ";NOT_IN_SHEET": the run is in the CSV but no longer in the sheet, without being marked for removal (kept, so that a
    sheet emptied or trimmed by mistake does not remove runs; untick it to remove it).
  A row's Log is cleared once it is verified; a row can be marked for removal: it is left out of the CSV and shown
  struck through until it is removed from the sheet itself (remembered in <csv>.excluded.json until then).
- Several sheets of one document (one CSV per sheet, <csv dir>/<sheet>.csv): `list_documents`, `list_sheets`.
- The table of a sheet and the CSV (`table`): per run the values, Cached, Log, the status (new / changed / same /
  not in the sheet / to remove / duplicate) and whether it is written; `write_csv` writes the chosen rows atomically.
"""

import csv
import json
import math
import os
import re

FIELDS = (
    "series",
    "run",
    "fluence",
    "delay",
)  # the keys of a row; the column names come from the configuration
DEFAULT_COLS = {"series": "Prefix", "run": "Run #", "fluence": "Fluence", "delay": "Delay"}


def _cols(cols: dict | None) -> dict:
    """The column name of each field (missing or empty entries: the defaults)."""
    return {f: (cols or {}).get(f) or DEFAULT_COLS[f] for f in FIELDS}


def account_email(key_file: str) -> str:
    """The service account's e-mail (share the spreadsheet with it)."""
    return json.load(open(key_file)).get("client_email", "?")


def _client(key_file: str):
    try:
        import gspread
    except ImportError:
        raise RuntimeError(
            "Google Sheets needs the optional packages: pip install -e .[sheets]"
        ) from None

    return gspread.service_account(filename=key_file, scopes=["https://www.googleapis.com/auth/spreadsheets.readonly",
                                                              "https://www.googleapis.com/auth/drive.readonly"])  # fmt: skip


def list_documents(key_file: str) -> list[dict]:
    """The spreadsheets shared with the service account: [{name, modified}], newest first."""
    fs = _client(key_file).list_spreadsheet_files()
    return sorted(({"name": f["name"], "modified": f.get("modifiedTime")} for f in fs), key=lambda x: x["modified"] or "",
                  reverse=True)  # fmt: skip


def list_sheets(key_file: str, document: str) -> dict:
    """The sheets (tabs) of a document: {"sheets": [{title, rows}], "last_update"} (the document's last edit)."""
    doc = _client(key_file).open(document)
    return {"sheets": [{"title": w.title, "rows": w.row_count} for w in doc.worksheets()],
            "last_update": getattr(doc, "lastUpdateTime", None)}  # fmt: skip


def read_sheet(
    key_file: str, document: str, sheet: str, cols: dict | None = None
) -> tuple[list[dict], dict]:
    """The rows of the sheet (typed; keys `FIELDS`) and some information (title, last update, skipped rows)."""
    cols = _cols(cols)
    names = [cols[f] for f in FIELDS]
    doc = _client(key_file).open(document)
    values = doc.worksheet(sheet).get_all_values()
    if not values:
        raise ValueError(f"the sheet {sheet!r} is empty")
    header = [h.strip() for h in values[0]]
    missing = [c for c in names if c not in header]
    if missing:
        raise ValueError(
            f"the sheet {sheet!r} has no column(s) {missing} (header: {[h for h in header if h]})"
        )
    idx = {f: header.index(cols[f]) for f in FIELDS}
    rows, dropped, last_name, bad = [], 0, None, []
    for r in values[1:]:
        cell = {f: (r[idx[f]].strip() if idx[f] < len(r) else "") for f in FIELDS}
        if cell["series"]:
            last_name = cell["series"]
        else:
            cell["series"] = last_name or ""  # carried down (ffill)
        if any(cell[f] == "" for f in FIELDS):
            dropped += 1
            continue
        try:
            m = re.search(r"\d+\.\d+|\d+", cell["fluence"])
            rows.append({"series": cell["series"], "run": int(float(cell["run"])),
                         "fluence": float(m.group(0)) if m else 0.0, "delay": float(cell["delay"])})  # fmt: skip
        except ValueError:
            bad.append(f"{cell['series']} run {cell['run']}")
    info = {"document": doc.title, "sheet": sheet, "last_update": getattr(doc, "lastUpdateTime", None),
            "rows": len(rows), "dropped_incomplete": dropped, "invalid": bad}  # fmt: skip
    return rows, info


def _same(a, b) -> bool:
    """Equal values, NaN included (an empty cell is not a change on every read)."""
    return a == b or (math.isnan(a) and math.isnan(b))


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def key_of(fn: str, run) -> str:
    return f"{fn}|{int(float(run))}"


def read_csv(path: str, cols: dict | None = None) -> dict:
    """{key: row} of an existing run-log CSV, rows with the keys `FIELDS`, Cached and Log (other columns ignored:
    Cached is found again)."""
    cols, out = _cols(cols), {}
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for o in csv.DictReader(fh):
                row = {f: o.get(cols[f], "") for f in FIELDS}
                row.update(Cached=o.get("Cached"), Log=o.get("Log"))
                try:
                    out.setdefault(key_of(row["series"], row["run"] or "nan"), row)
                except ValueError:
                    continue
    return out


def excluded(path: str) -> set:
    f = path + ".excluded.json"
    return set(json.load(open(f))) if os.path.isfile(f) else set()


def add_flags(log: str, flags) -> str:
    """Prepend the flags not yet in the Log (newest first)."""
    for fl in flags:
        if f";{fl}" not in log:
            log = f";{fl}" + log
    return log


def _typed(o: dict) -> dict:
    return {"series": o["series"], "run": int(float(o["run"])), "fluence": _f(o.get("fluence")),
            "delay": _f(o.get("delay"))}  # fmt: skip


def table(
    sheet_rows: list[dict] | None, csv_path: str, flags: dict, cached, cols: dict | None = None
) -> list[dict]:
    """The runs of the sheet (None: of the CSV only) merged with the CSV: per run the series, run, fluence and delay
    (keys `FIELDS`), Cached (``cached(series, run)``), Log (the CSV's, + ";P=<old>,D=<old>" for a changed value, + the
    run's ``flags[key]``), status and write (the default choice; not for an excluded run; one no longer in the sheet is
    kept and flagged NOT_IN_SHEET)."""
    old, exc = read_csv(csv_path, cols), excluded(csv_path)
    rows, seen, dup = [], set(), []
    src = sheet_rows if sheet_rows is not None else [_typed(o) for o in old.values()]
    for r in src:
        k = key_of(r["series"], r["run"])
        if k in seen:  # a run listed twice: the first is used, the others shown (not written)
            dup.append(r)
            continue
        seen.add(k)
        o = old.get(k)
        log, status, prev = ";", "new", None
        if o is not None:
            log = o.get("Log") or ";"
            op, od = _f(o.get("fluence")), _f(o.get("delay"))
            if _same(op, r["fluence"]) and _same(od, r["delay"]):
                status = "same"
            else:
                status, prev = "changed", f"P={o.get('fluence')},D={o.get('delay')}"
                log = f";{prev}" + log
        log = add_flags(log, flags.get(k, ()))
        if k in exc:
            status = "to remove"
        rows.append({"key": k, **r, "Cached": bool(cached(r["series"], r["run"])), "Log": log, "status": status,
                     "previous": prev, "flags": list(flags.get(k, ())), "write": k not in exc})  # fmt: skip
    first = {r["key"]: r for r in rows}
    for j, r in enumerate(dup, 2):
        k = key_of(r["series"], r["run"])
        f = first[k]
        if "DUPLICATE" not in f["flags"]:
            f["flags"].append("DUPLICATE")
            f["Log"] = add_flags(f["Log"], ["DUPLICATE"])
        rows.append({"key": f"{k}#{j}", **r, "Cached": f["Cached"], "Log": ";", "status": "duplicate", "previous": None,
                     "flags": [], "write": False})  # fmt: skip
    if sheet_rows is not None:
        for k, o in old.items():
            # kept and flagged, unless marked for removal (then it is gone for good)
            if k not in seen:
                fl = list(flags.get(k, ())) + ([] if k in exc else ["NOT_IN_SHEET"])
                rows.append({"key": k, **_typed(o),
                             "Cached": bool(cached(o["series"], o["run"])), "Log": add_flags(o.get("Log") or ";", fl),
                             "status": "not in the sheet", "previous": None, "flags": fl, "write": k not in exc})  # fmt: skip
    return rows


def pending(rows: list[dict], csv_path: str, cols: dict | None = None) -> dict:
    """What saving the table with its current choices would change in the CSV: per row "add" (a run not in the CSV yet),
    "remove" (a run in the CSV left out), "correct" (other values), "log" (another Log), "cached" (another Cached, or a
    CSV without the column); the counts by kind and per row."""
    old = read_csv(csv_path, cols)
    kinds = {}
    for r in rows:
        if r["status"] == "duplicate":
            continue
        o, k = old.get(r["key"]), None
        if r["write"] and o is None:
            k = "add"
        elif not r["write"] and o is not None:
            k = "remove"
        elif r["write"] and o is not None:
            if not _same(_f(o.get("fluence")), r["fluence"]) or not _same(
                _f(o.get("delay")), r["delay"]
            ):
                k = "correct"
            elif (o.get("Log") or ";") != (r["Log"] or ";"):
                k = "log"
            elif str(o.get("Cached")) != str(bool(r["Cached"])):
                k = "cached"
        if k:
            kinds[r["key"]] = k
    cnt = {}
    for k in kinds.values():
        cnt[k] = cnt.get(k, 0) + 1
    return {
        "total": len(kinds),
        "by_kind": cnt,
        "rows": kinds,
        "csv_exists": os.path.isfile(csv_path),
    }


def write_csv(
    rows: list[dict],
    csv_path: str,
    write: dict | None = None,
    clear: set | None = None,
    from_sheet: bool = False,
    cols: dict | None = None,
) -> dict:
    """Write the rows chosen (``write``: {key: bool}, else each row's own choice) with their Log (cleared for the keys
    in ``clear``) atomically. The runs left out that are still in the sheet are remembered in <csv>.excluded.json (shown
    "to remove" until they are removed from the sheet); with ``from_sheet`` the others are forgotten (removed there)."""
    write, clear = write or {}, clear or set()
    out, exc = [], set(excluded(csv_path))
    in_sheet = {r["key"] for r in rows if r["status"] not in ("not in the sheet", "duplicate")}
    for r in rows:
        w = write.get(r["key"], r["write"])
        if w:
            out.append(r)
            exc.discard(r["key"])
        elif r["key"] in in_sheet:
            exc.add(r["key"])
    if from_sheet:
        exc &= in_sheet  # removed from the sheet: nothing more to remember
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")  # as pandas writes CSV files
        c = _cols(cols)
        wr.writerow([c[f] for f in FIELDS] + ["Cached", "Log"])
        for r in out:
            wr.writerow([r["series"], r["run"], repr(float(r["fluence"])), repr(float(r["delay"])),
                         bool(r["Cached"]), ";" if r["key"] in clear else (r["Log"] or ";")])  # fmt: skip
    os.replace(tmp, csv_path)
    ef = csv_path + ".excluded.json"
    with open(ef + ".tmp", "w") as fh:
        json.dump(sorted(exc), fh, indent=1)
    os.replace(ef + ".tmp", ef)
    return {"path": csv_path, "written": len(out), "left_out": len(exc), "cleared": len(clear & {r["key"] for r in out}),
            "with_log": sum(1 for r in out if r["key"] not in clear and (r["Log"] or ";") != ";")}  # fmt: skip
