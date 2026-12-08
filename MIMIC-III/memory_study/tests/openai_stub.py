"""A tiny OpenAI-compatible stub for end-to-end tests of memory products (synthetic data only).

Serves ``/v1/models``, ``/v1/chat/completions`` and ``/v1/embeddings`` on localhost.
The chat endpoint is copy-through: it puts the start of the latest user message into a memory
tool call, so day markers in synthetic text survive into whatever the product stores.

    python tests/openai_stub.py --port 8000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "stub-8b"
EMBED_DIM = 384
COUNTS = {"chat": 0, "embeddings": 0, "models": 0, "requests_with_duplicate_tool_names": 0}
LOCK = threading.Lock()


def embed(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Deterministic bag-of-words hash embedding (similar texts get similar vectors)."""
    v = [0.0] * dim
    for w in text.lower().split():
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 20) % 2 else -1.0
    n = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / n for x in v]


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def chat_reply(body: dict) -> dict:
    msgs = body.get("messages", [])
    names = [t["function"]["name"] for t in body.get("tools", []) if t.get("type") == "function"]
    if len(names) != len(set(names)):
        with LOCK:
            COUNTS["requests_with_duplicate_tool_names"] += 1
    tools = {t["function"]["name"] for t in body.get("tools", []) if t.get("type") == "function"}
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    user_text = _text(msgs[last_user].get("content")) if last_user >= 0 else ""
    done = [tc["function"]["name"] for m in msgs[last_user + 1:] if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])]
    day_line = next((ln for ln in user_text.splitlines() if "Hospital day" in ln), "day")
    plan = []
    if "archival_memory_insert" in tools:
        plan.append(("archival_memory_insert", {"content": user_text[:1500]}))
    if "core_memory_append" in tools:
        plan.append(("core_memory_append", {"label": "patient_state", "content": day_line.strip("= ")}))
    elif "memory_insert" in tools:
        plan.append(("memory_insert", {"label": "patient_state", "new_string": day_line.strip("= ")}))
    todo = [p for p in plan if p[0] not in done]
    msg: dict = {"role": "assistant", "content": None}
    finish = "stop"
    if todo and tools:
        name, args = todo[0]
        msg["tool_calls"] = [{"id": f"call_{int(time.time() * 1e6) % 10**9}", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args)}}]
        finish = "tool_calls"
    else:
        msg["content"] = "Memory updated."
    return {"id": "chatcmpl-stub", "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model", MODEL),
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": sum(len(_text(m.get("content")).split()) for m in msgs),
                      "completion_tokens": 12, "total_tokens": 0}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            with LOCK:
                COUNTS["models"] += 1
            self._send({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "stub",
                                                    "max_model_len": 32768}]})
        elif self.path.rstrip("/").endswith("/health") or self.path == "/counts":
            self._send(dict(COUNTS))
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
        if self.path.rstrip("/").endswith("/chat/completions"):
            with LOCK:
                COUNTS["chat"] += 1
            if body.get("stream"):
                self._send({"error": "streaming not supported by the stub"}, 400)
                return
            self._send(chat_reply(body))
        elif self.path.rstrip("/").endswith("/embeddings"):
            with LOCK:
                COUNTS["embeddings"] += 1
            inp = body.get("input", [])
            inp = [inp] if isinstance(inp, str) else inp
            self._send({"object": "list", "model": body.get("model", "stub-embed"),
                        "data": [{"object": "embedding", "index": i, "embedding": embed(str(t))}
                                 for i, t in enumerate(inp)],
                        "usage": {"prompt_tokens": 0, "total_tokens": 0}})
        else:
            self._send({"error": "not found"}, 404)


def serve(port: int) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    serve(a.port)
    print(f"stub listening on 127.0.0.1:{a.port}", flush=True)
    while True:
        time.sleep(3600)
