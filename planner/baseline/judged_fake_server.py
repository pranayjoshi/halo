"""A stand-in for a vLLM server, for testing the judged command's plumbing without a GPU (standard library only).

    python baseline/judged_fake_server.py --port 8000 --model fake-qwen

Answers /health, /version, /v1/models and /v1/chat/completions like vLLM's OpenAI server does, with no model behind it:
a request that offers tools and has no tool result yet gets a call to the first tool with `{}` arguments, every other
request gets the text "ok". The answers are wrong on purpose; the point is that every part of the judged command can run
end to end (installs, items, requests, grading, summary). The numbers it produces mean nothing.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(model: str, key: str | None, root: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:  # quiet
            pass

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorised(self) -> bool:
            return key is None or self.headers.get("Authorization") == f"Bearer {key}"

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                return self._send(200, {})
            if self.path == "/version":
                return self._send(200, {"version": "fake"})
            if self.path.rstrip("/") == "/v1/models":
                if not self._authorised():
                    return self._send(401, {"error": "unauthorised"})
                return self._send(200, {"object": "list", "data": [{"id": model, "object": "model", "root": root, "parent": None}]})
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": "not found"})
            if not self._authorised():
                return self._send(401, {"error": "unauthorised"})
            tools = body.get("tools") or []
            seen_result = any(m.get("role") == "tool" for m in body.get("messages", []))
            message: dict = {"role": "assistant", "content": "ok"}
            finish = "stop"
            if tools and not seen_result:
                message = {"role": "assistant", "content": None,
                           "tool_calls": [{"id": "call_0", "type": "function",
                                           "function": {"name": tools[0]["function"]["name"], "arguments": "{}"}}]}  # fmt: skip
                finish = "tool_calls"
            words = sum(len(str(m.get("content") or "").split()) for m in body.get("messages", []))
            self._send(200, {"id": "fake", "object": "chat.completion", "created": int(time.time()), "model": body.get("model", model),
                             "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                             "usage": {"prompt_tokens": words, "completion_tokens": 2, "total_tokens": words + 2}})  # fmt: skip

    return Handler


def serve(port: int, model: str, key: str | None = None, root: str = "fake/root", host: str = "127.0.0.1") -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(model, key, root))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default="fake-model")
    ap.add_argument("--root", default="fake/root")
    ap.add_argument("--api-key", default=None)
    a = ap.parse_args()
    srv = serve(a.port, a.model, a.api_key, a.root, a.host)
    print(f"fake server on {a.host}:{a.port} serving {a.model}", flush=True)
    threading.Event().wait()
