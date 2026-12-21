#!/usr/bin/env python3
"""Gemini HTTP timing and failure phases, against LOCAL fake servers only (no network, no key, no cost).

    .venv/bin/python tests/test_gemini_timing.py

A self-signed TLS server on 127.0.0.1 stands in for generativelanguage.googleapis.com ("localhost" also resolves to
::1, where nothing listens, so the connect fallback is exercised). Cases: success (200), HTTP 503, server that never
answers after the request (wait timeout), server that never does the TLS handshake (tls timeout, a network fault),
nothing listening (connect refused). Each must report the failing phase, its time and the earlier phases.
"""
import json
import os
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import agent_gemini  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


class FakeServer(threading.Thread):
    def __init__(self, mode, cert, key):
        super().__init__(daemon=True)
        self.mode = mode
        self.ls = socket.socket()
        self.ls.bind(("127.0.0.1", 0))
        self.ls.listen(4)
        self.port = self.ls.getsockname()[1]
        self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.ctx.load_cert_chain(cert, key)
        self.headers_seen = b""

    def run(self):
        c, _ = self.ls.accept()
        if self.mode == "no_tls":
            time.sleep(5)
            return
        s = self.ctx.wrap_socket(c, server_side=True)
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += s.recv(65536)
        head, rest = buf.split(b"\r\n\r\n", 1)
        self.headers_seen = head
        n = int([h for h in head.split(b"\r\n") if h.lower().startswith(b"content-length")][0].split(b":")[1])
        while len(rest) < n:
            rest += s.recv(65536)
        if self.mode == "silent":
            time.sleep(5)
            return
        if self.mode == "503":
            body = json.dumps({"error": {"code": 503, "message": "This model is currently experiencing high demand."}}).encode()
            status = b"503 Service Unavailable"
        else:
            time.sleep(0.3)
            text = json.dumps({"action": "observe"})
            body = json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}],
                               "usageMetadata": {"promptTokenCount": 10}}).encode()
            status = b"200 OK"
        s.sendall(b"HTTP/1.1 " + status + b"\r\nContent-Type: application/json\r\nserver-timing: gfet4t7; dur=1234\r\n"
                  b"Content-Length: " + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)
        s.close()


def main():
    tmp = Path(tempfile.mkdtemp(prefix="gemt_"))
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(tmp / "k.pem"), "-out",
                    str(tmp / "c.pem"), "-days", "1", "-subj", "/CN=localhost"], check=True, capture_output=True)
    os.environ["GEMINI_API_KEY"] = "test-dummy-key"
    orig_ctx = ssl.create_default_context
    ssl.create_default_context = lambda *a, **k: orig_ctx(cafile=str(tmp / "c.pem"))      # trust the test cert only
    client = agent_gemini.GeminiClient("test-model", timeout_s=2.0)
    body = agent_gemini.build_body("prompt", None, {"type": "object"})
    cancel = threading.Event()

    def run(mode):
        srv = FakeServer(mode, tmp / "c.pem", tmp / "k.pem")
        srv.start()
        agent_gemini.ENDPOINT = f"https://localhost:{srv.port}/v1beta/models/{{model}}:generateContent"
        t = time.perf_counter()
        try:
            out = client.decide("prompt", None, {"type": "object"}, cancel, max_attempts=1)
            return out, None, time.perf_counter() - t, srv
        except agent_gemini.GeminiError as exc:
            return None, exc, time.perf_counter() - t, srv

    print("Gemini HTTP timing (local fake servers)")
    out, exc, dt, srv = run("ok")
    tm = out[1]["http_timing"] if out else {}
    check("200: reply parsed; phases dns/connect/tls/send/wait/read timed; server-timing header kept; IPv6 ::1 refused "
          "then IPv4 used", out and out[0] == {"action": "observe"} and list(tm["phases_s"]) == ["dns", "connect", "tls", "send",
                                                                                                  "wait", "read"]
          and tm["server_timing"] == "gfet4t7; dur=1234" and tm["http_status"] == 200 and tm["phases_s"]["wait"] >= 0.25,
          json.dumps(tm)[:260])
    check("the key is sent in the header only, never in the timing record", b"x-goog-api-key: test-dummy-key" in
          srv.headers_seen.lower().replace(b"X-Goog-Api-Key".lower(), b"x-goog-api-key") and "test-dummy-key" not in json.dumps(tm))
    out, exc, dt, srv = run("503")
    check("HTTP 503: model_unavailable, timing shows the server answered (status, wait time)", exc and exc.kind ==
          "model_unavailable" and exc.timing["http_status"] == 503 and "wait" in exc.timing["phases_s"], f"{exc} · {exc and exc.timing['phases_s']}")
    out, exc, dt, srv = run("silent")
    check("request sent, no answer: timeout in phase 'wait' at the 2 s overall deadline, earlier phases listed",
          exc and exc.kind == "timeout" and exc.timing["failed_phase"] == "wait" and 1.9 < dt < 2.6
          and "waiting for the response after the whole request was sent" in str(exc) and "send" in exc.timing["phases_s"],
          f"{exc} ({dt:.2f} s)")
    out, exc, dt, srv = run("no_tls")
    check("TCP accepted, TLS never completes: 'network' fault in phase 'tls' (not a model timeout)",
          exc and exc.kind == "network" and exc.timing["failed_phase"] == "tls" and dt < 2.6, f"{exc} ({dt:.2f} s)")
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    agent_gemini.ENDPOINT = f"https://localhost:{port}/v1beta/models/{{model}}:generateContent"
    try:
        client.decide("prompt", None, {"type": "object"}, cancel, max_attempts=1)
        exc = None
    except agent_gemini.GeminiError as e:
        exc = e
    check("nothing listening: 'network' fault in phase 'connect', each refused address listed",
          exc and exc.kind == "network" and exc.timing["failed_phase"] == "connect" and exc.timing.get("connect_failures"),
          f"{exc} · {exc and exc.timing.get('connect_failures')}")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} Gemini timing checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
