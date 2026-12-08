"""OpenAI-compatible embeddings endpoint for a local sentence-transformers model.

Letta's vLLM provider has no embeddings, so its archival memory needs a separate local
endpoint. This serves the same model Mem0 and cognee use in-process, on loopback only.

    python -m memstudy.embed_server --model sentence-transformers/all-MiniLM-L6-v2 --port 8001
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(model, model_name: str, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):   # never log request bodies (they are patient text)
            pass

        def _send(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/health"):
                self._send({"status": "ok"})
            elif self.path.rstrip("/").endswith("/models"):
                self._send({"object": "list", "data": [{"id": model_name, "object": "model"}]})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/embeddings"):
                self._send({"error": "not found"}, 404)
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            inp = body.get("input", [])
            texts = [inp] if isinstance(inp, str) else [str(t) for t in inp]
            with lock:
                vecs = model.encode(texts, normalize_embeddings=True).tolist() if texts else []
            self._send({"object": "list", "model": model_name,
                        "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)],
                        "usage": {"prompt_tokens": 0, "total_tokens": 0}})

    return Handler


def serve(model_name: str, port: int, device: str = "cpu") -> ThreadingHTTPServer:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(model, model_name, threading.Lock()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main(argv=None) -> None:
    import time

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    serve(a.model, a.port, a.device)
    print(f"embeddings on 127.0.0.1:{a.port}", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
