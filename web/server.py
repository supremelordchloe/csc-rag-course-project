#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CSC-RAG 轻量演示服务（仅用 Python 标准库，无需 GPU/依赖）。

运行：
  python web/server.py
然后浏览器打开：
  http://127.0.0.1:7860
"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.demo_engine import pipeline, retrieve  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
HOST = "127.0.0.1"
PORT = 7860


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/status":
            payload = {"ok": True, "mode": "demo", "kb_size": 7}
            self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            return
        if path == "/" or path == "/index.html":
            file = STATIC / "index.html"
            if not file.exists():
                self._send(404, b"frontend missing", "text/plain; charset=utf-8")
                return
            self._send(200, file.read_bytes(), "text/html; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path.split("?")[0] != "/api/answer":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            question = str(data.get("question", "")).strip()
            if not question:
                self._send(400, json.dumps({"error": "question is required"}, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
                return
            result = pipeline(question)
            self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as exc:  # 便于演示时看到错误
            self._send(500, json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"CSC-RAG 演示服务已启动: http://{HOST}:{PORT}")
    print("按 Ctrl+C 停止")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
