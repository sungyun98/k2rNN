"""Run-log CSV handling of CDI Workbench with configurable column names (no Google access)."""

import csv
import math

import pytest

from workbench import sheets as GS

ROWS = [
    {"series": "sampleA", "run": 3, "fluence": 0.0, "delay": 0.0},
    {"series": "sampleA", "run": 4, "fluence": 1.5, "delay": 20.0},
]


@pytest.mark.parametrize(
    "cols",
    [
        None,
        {"series": "Filename", "run": "Run", "fluence": "Fluence (mJ/cm2)", "delay": "Delay (ps)"},
    ],
)
def test_csv_round_trip(tmp_path, cols):
    path = str(tmp_path / "log.csv")
    rows = GS.table(ROWS, path, {}, lambda s, r: False, cols)
    assert [r["status"] for r in rows] == ["new", "new"]
    GS.write_csv(rows, path, from_sheet=True, cols=cols)
    names = GS._cols(cols)
    with open(path) as fh:
        header = next(csv.reader(fh))
    assert header == [names[f] for f in GS.FIELDS] + ["Cached", "Log"]
    again = GS.table(ROWS, path, {}, lambda s, r: False, cols)
    assert [r["status"] for r in again] == ["same", "same"]
    changed = [dict(ROWS[0]), dict(ROWS[1], delay=50.0)]
    st = GS.table(changed, path, {}, lambda s, r: False, cols)
    assert st[1]["status"] == "changed" and st[1]["previous"].endswith("D=20.0")
    assert GS.pending(st, path, cols)["by_kind"] == {"correct": 1}
    csv_only = GS.table(None, path, {}, lambda s, r: False, cols)
    assert csv_only[1]["delay"] == 20.0 and not math.isnan(csv_only[0]["fluence"])
