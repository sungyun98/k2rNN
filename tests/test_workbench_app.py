"""Smoke test of the CDI Workbench server.

Starts the server on a free port with a temporary state directory and checks a few endpoints (no
GPU, data or VLM needed).
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

pytest.importorskip("numpy")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(base, path):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return r.status, r.read()


def _post(base, path, body):
    rq = urllib.request.Request(
        base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(rq, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("workbench")
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("CDI_")}
    env.update(
        PYTHONPATH=REPO + os.pathsep + env.get("PYTHONPATH", ""),
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
    )
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "workbench.app",
        "--state",
        str(tmp / "state"),
        "--logs",
        str(tmp / "logs"),
    ]
    proc = subprocess.Popen(
        [*cmd, "--port", str(port), "--host", "127.0.0.1"],
        cwd=str(tmp),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            _get(base, "/api/project")
            break
        except OSError:
            if proc.poll() is not None:
                pytest.fail(proc.stdout.read().decode())
            time.sleep(0.2)
    yield base, tmp
    proc.terminate()
    proc.wait(timeout=30)


def test_page_and_static(server):
    base, _ = server
    code, html = _get(base, "/")
    assert code == 200 and b"<html" in html.lower()
    for f in ("app.js", "imgview.js", "style.css"):
        assert _get(base, f"/static/{f}")[0] == 200


def test_default_configuration_has_no_private_paths(server):
    base, _ = server
    project = json.loads(_get(base, "/api/project")[1])
    cfg = project["config"]
    assert set(project["versions"]) == {"workbench", "k2rnn"}
    assert cfg["encoder_path"] == ""
    assert (
        cfg["data_dir"] == "~/cdi_workbench"
    )  # in the home directory, made when the first step runs
    for k in (
        "cache_dir",
        "viewer_cache_dir",
        "model_path",
        "vlm_path",
    ):
        assert cfg[k] == "", k
    for k in ("vllm_python", "gs_key", "gs_document", "gs_csv_dir"):
        assert cfg[k] == "", k
    assert cfg["detector_code"] == "jf4m_palxfel_v3"  # the latest bundled detector code
    assert [cfg[f"log_col_{f}"] for f in ("series", "run", "fluence", "delay")] == [
        "Prefix",
        "Run #",
        "Fluence",
        "Delay",
    ]
    for k in ("raw_dir", "run_log", "reference_labels", "sample_filter", "gs_sheets"):
        assert cfg[k] == [], k
    schema = json.loads(_get(base, "/api/schema")[1])
    assert {x["key"] for x in schema} >= set(cfg) - {"gpus"}


def test_config_roundtrip_and_checks(server):
    base, tmp = server
    data = str(tmp / "data")
    code, p = _post(base, "/api/config", {"data_dir": data, "kmax": "12"})
    assert code == 200 and p["config"]["data_dir"] == data and p["config"]["kmax"] == 12
    code, p = _post(base, "/api/config", {"kmin_share": 3})
    assert "between 0 and 1" in p["error"]


def test_vlm_off(server):
    base, _ = server
    st = json.loads(_get(base, "/api/vlm/status")[1])
    assert st["available"] is False and "VLM not configured" in st["reason"]
    for path in ("/api/vlm/load", "/api/chat", "/api/assistant/names"):
        code, r = _post(base, path, {"message": "hello"})
        assert code == 400 and "VLM not configured" in r["error"], path


def test_steps_and_status(server):
    base, _ = server
    steps = json.loads(_get(base, "/api/steps")[1])
    assert [s["number"] for s in steps][:3] == ["1", "2a", "2b"]
    st = json.loads(_get(base, "/api/status")[1])
    assert st["steps"][0]["state"] == "run"
    code, _ = _post(base, "/api/config", {"detector_code": ""})
    assert code == 200
    code, r = _post(base, "/api/run", {"step": "s1_index"})
    assert code == 400 and "Detector code" in r["error"]
    code, _ = _post(base, "/api/config", {"detector_code": "jf4m_palxfel_v3"})
    assert code == 200
    groups = json.loads(_get(base, "/api/groups")[1])
    assert groups["groups"] == []


def test_writes_stay_inside_configured_directories(server):
    base, tmp = server
    code, r = _post(base, "/api/mkdir", {"path": str(tmp / "state"), "name": "sub"})
    assert code == 200 and os.path.isdir(r["path"])
    code, r = _post(base, "/api/mkdir", {"path": "/", "name": "workbench_test_should_fail"})
    assert "error" in r


def test_natural_order_and_label_sets(tmp_path, monkeypatch):
    """Hits' name order (numbers as numbers); the labelled singles / multiples (yours first)."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    sys.path.insert(0, REPO)
    app = pytest.importorskip("workbench.app")
    keys = ["Au_10|2|1", "Au_2|10|0", "Au_2|9|11", "Au_2|9|2", "au_1|1|0"]
    want = ["au_1|1|0", "Au_2|9|2", "Au_2|9|11", "Au_2|10|0", "Au_10|2|1"]
    assert app.hit_key_order(keys) == want
    names = ["261212_AuSph1", "261212_AuSph10", "261212_AuSph2", "261212_AuSph", "261212_AuSph_1"]
    want = ["261212_AuSph", "261212_AuSph1", "261212_AuSph2", "261212_AuSph10", "261212_AuSph_1"]
    assert sorted(names, key=app.natural_key) == want  # the GUI lists too (app.js NAT)
    assert app.natural_key("Au²_1") == ["au²_", 1, ""]  # only ASCII digits are numbers
    user, ref = tmp_path / "labels_user.csv", tmp_path / "labels_ref.csv"
    user.write_text("series,run,shot,label\na,1,1,Single\na,1,2,Multiple\na,1,3,Non-hit\n")
    ref.write_text(
        "series,run,shot,label\na,1,2,Single\na,1,3,Multiple\na,1,4,Non-single\na,1,5,Multiple\n"
        "a,1,6,Single\na,1,7,Non-hit\n"
    )
    monkeypatch.setenv("CDI_WORKBENCH_LABELS", str(user))
    cfg = {"reference_labels": [str(ref)], "cache_dir": str(tmp_path), "data_dir": str(tmp_path)}
    assert app.singles(cfg) == ["a|1|1", "a|1|6"]
    assert app.multiples(cfg) == ["a|1|2", "a|1|4", "a|1|5"]
