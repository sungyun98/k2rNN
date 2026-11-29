"""The assistant's VLM on vLLM: Qwen3.5-9B in a process of its own, started by the GUI's Load (with the Python of
the configured vLLM environment) and ended by its Unload. Local only: bound to 127.0.0.1, the weights read from the
local folder (offline), no usage statistics; the GUI sets every cache directory to <state>/vllm_cache. The GUI sends
its prompts as it makes them for the transformers engine (its chat template's text, the image placeholders included;
the images as PNG) with the sampling, so both engines read the same text and images.

    <vllm python> workbench/vlm_server.py --model <dir> --port <p> [--tp 1] [--mem 0.6] [--max-len 32768]

POST /generate {"id", "requests": [{"prompt", "images": [base64 PNG], "max_tokens", "temperature" (0: greedy),
"top_p", "top_k", "stop": [...]}]} -> {"outputs": [{"text", "n_tokens", "finish_reason", "stop_reason"}]} (the
requests of one call run together); POST /abort {"id"} ends a call's requests; GET /health -> {"ok", "tp"}.
"""

import os

# no data to external services: forced before vLLM is imported
os.environ.update(VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", VLLM_DO_NOT_TRACK="1", HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")  # fmt: skip

import argparse  # noqa: E402
import base64  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import queue  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

CMDS: queue.Queue = (
    queue.Queue()
)  # ("add", call) / ("abort", call id): the engine is used by its loop thread only
CALLS: dict = {}  # call id -> {"n", "outs", "rids", "done" (Event), "error"}
LOCK = threading.Lock()


def stop_ids(model: str) -> list[int]:
    """The ends of an answer: the model's end of text (what the transformers engine's generate stops at) and the
    chat template's end of a turn (the tokenizer's end token)."""
    from transformers import AutoTokenizer

    cfg = json.load(open(os.path.join(model, "config.json")))
    eos = cfg.get("eos_token_id", cfg.get("text_config", {}).get("eos_token_id"))
    ids = set(eos if isinstance(eos, list) else [eos]) - {None}
    ids.add(AutoTokenizer.from_pretrained(model).eos_token_id)
    return sorted(ids)


def engine_loop(eng, ends):
    from PIL import Image
    from vllm import SamplingParams

    rid_call = {}  # request id -> (call id, index)
    while True:
        cmds = []
        try:
            cmds.append(CMDS.get(timeout=None if not eng.has_unfinished_requests() else 0))
        except queue.Empty:
            pass
        while not CMDS.empty():
            cmds.append(CMDS.get_nowait())
        for kind, x in cmds:
            if kind == "abort":
                c = CALLS.get(x)
                if c:
                    live = [r for r in c["rids"] if r in rid_call]
                    if live:
                        eng.abort_request(live)
                    for r in live:
                        rid_call.pop(r, None)
                    c["error"] = "aborted"
                    c["done"].set()
                continue
            c = x
            try:
                for i, r in enumerate(c["requests"]):
                    imgs = [
                        Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")
                        for b in r.get("images") or []
                    ]
                    prompt = {"prompt": r["prompt"]}
                    if imgs:
                        prompt["multi_modal_data"] = {"image": imgs if len(imgs) > 1 else imgs[0]}
                    t = float(r.get("temperature") or 0.0)
                    sp = SamplingParams(max_tokens=int(r.get("max_tokens") or 512), temperature=t,
                                        top_p=float(r.get("top_p") or 1.0) if t > 0 else 1.0,
                                        top_k=int(r.get("top_k") or 0) if t > 0 else 0,
                                        stop=list(r.get("stop") or []), include_stop_str_in_output=True,
                                        stop_token_ids=ends, skip_special_tokens=True,
                                        spaces_between_special_tokens=False)  # fmt: skip
                    rid = f"{c['id']}:{i}"
                    eng.add_request(rid, prompt, sp)
                    c["rids"].append(rid)
                    rid_call[rid] = (c["id"], i)
            except Exception as e:  # noqa: BLE001  (e.g. a prompt longer than the context)
                traceback.print_exc()
                live = [r for r in c["rids"] if r in rid_call]
                if live:
                    eng.abort_request(live)
                for r in live:
                    rid_call.pop(r, None)
                c["error"] = f"{type(e).__name__}: {e}"
                c["done"].set()
        if not eng.has_unfinished_requests():
            continue
        for out in eng.step():
            if not out.finished or out.request_id not in rid_call:
                continue
            cid, i = rid_call.pop(out.request_id)
            c = CALLS.get(cid)
            if c is None or c["done"].is_set():
                continue
            o = out.outputs[0]
            c["outs"][i] = {"text": o.text, "n_tokens": len(o.token_ids), "finish_reason": o.finish_reason,
                            "stop_reason": o.stop_reason if isinstance(o.stop_reason, (str, int, type(None))) else str(o.stop_reason)}  # fmt: skip
            if all(x is not None for x in c["outs"]):
                c["done"].set()


class Handler(BaseHTTPRequestHandler):
    tp = 1

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True, "tp": self.tp})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/abort":
            CMDS.put(("abort", str(body.get("id"))))
            return self._send(200, {"ok": True})
        if self.path != "/generate":
            return self._send(404, {"error": "not found"})
        reqs = body.get("requests") or []
        c = {"id": str(body.get("id")), "requests": reqs, "n": len(reqs), "outs": [None] * len(reqs), "rids": [],
             "done": threading.Event(), "error": None}  # fmt: skip
        with LOCK:
            if c["id"] in CALLS:
                return self._send(400, {"error": f"call {c['id']} exists"})
            CALLS[c["id"]] = c
        try:
            if reqs:
                CMDS.put(("add", c))
                c["done"].wait()
            if c["error"]:
                return self._send(200, {"error": c["error"]})
            return self._send(200, {"outputs": c["outs"]})
        finally:
            with LOCK:
                CALLS.pop(c["id"], None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument(
        "--tp",
        type=int,
        default=1,
        help="tensor-parallel GPUs (2: only when one GPU lacks the memory)",
    )
    ap.add_argument(
        "--mem",
        type=float,
        default=0.6,
        help="vLLM's gpu_memory_utilization (share of each GPU's memory)",
    )
    ap.add_argument(
        "--max-len", type=int, default=32768, help="the context in tokens (prompt + answer)"
    )
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()

    from vllm import LLM

    llm = LLM(model=a.model, tokenizer=a.model, dtype=a.dtype, tensor_parallel_size=a.tp, gpu_memory_utilization=a.mem,
              max_model_len=a.max_len, max_num_seqs=8, limit_mm_per_prompt={"image": 1, "video": 0},
              generation_config="vllm", seed=0)  # fmt: skip
    ends = stop_ids(a.model)
    threading.Thread(target=engine_loop, args=(llm.llm_engine, ends), daemon=True).start()
    Handler.tp = a.tp
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(
        f"[vlm_server] ready on 127.0.0.1:{a.port} (tp {a.tp}, mem {a.mem}, max_len {a.max_len}, ends {ends})",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
