"""Relay only chat completions to a fixed HTTPS endpoint from an offline container.

The sandbox has only loopback. A docker exec pipe transports framed bodies
without exposing host sockets, API keys, configurable URLs or request headers.
"""

import base64
import contextlib
import hashlib
import http.client
import json
import os
import subprocess
import threading
import uuid
from urllib.parse import urlsplit

class RelayError(RuntimeError):
    """An infrastructure failure independent of the submitted answer."""


LOCAL = "http://127.0.0.1:18765/v1"
SERVER = r"""
import base64, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 32 * 1024 * 1024:
            self.send_error(413)
            return
        print(base64.b64encode(self.rfile.read(size)).decode("ascii"), flush=True)
        status, body = sys.stdin.buffer.readline().split(b" ", 1)
        data = base64.b64decode(body)
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

with HTTPServer(("127.0.0.1", 18765), Handler) as server:
    print("ready", flush=True)
    server.serve_forever()
"""


def endpoint(base):
    url = urlsplit(base)
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.query or url.fragment or not (url.port is None or url.port > 0)):
        raise ValueError("LLM_BASE_URL must be an HTTPS base URL without credentials, query or fragment")
    return url


def forward(url, model, body, logs):
    """Do not honor client-supplied paths, hosts, headers, proxies or redirects."""
    request = json.loads(body)
    if request.get("model") != model.removeprefix("openai/") or request.get("stream"):
        raise ValueError("Expected the configured OpenAI-compatible model without streaming")
    path = logs / "request.json"
    if not path.exists():
        if not request.get("tools"):
            raise ValueError("Expected native tools on the first request")
        receipt = dict(id=str(uuid.uuid4()), model=model, native_tool_calling=True,
                       request_sha256=hashlib.sha256(body).hexdigest())
        path.write_text(json.dumps(receipt), encoding="utf-8")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["LLM_API_KEY"]}
    with contextlib.closing(http.client.HTTPSConnection(url.hostname, url.port, timeout=900)) as conn:
        conn.request("POST", url.path.rstrip("/") + "/chat/completions", body, headers)
        response = conn.getresponse()
        data = response.read()
        status = response.status
    # Authentication, rate limits and server outages are infrastructure.
    # A malformed request or a model/configuration change needs inspection.
    if status in (401, 408, 429) or 500 <= status <= 599:
        raise RelayError(f"Inference service returned HTTP {status}")
    payload = json.loads(data)
    error = payload.get("error") or {}
    if status in (400, 413, 422) and error.get("code") in (
        "context_length_exceeded", "context_window_exceeded", "max_tokens_exceeded",
    ):
        (logs / "context_limit").touch()
    elif status in (400, 403, 422) and error.get("code") in ("content_filter", "content_policy_violation"):
        # An explicit provider refusal is a valid model attempt.
        (logs / "refusal").touch()
    elif status != 200 or error:
        raise ValueError(f"Check inference endpoint, HTTP {status}")
    else:
        served = payload.get("model")
        if not isinstance(served, str) or not served.strip():
            raise ValueError("Missing gateway model ID")
        gateway = logs / "served_model.txt"
        if gateway.exists() and gateway.read_text(encoding="utf-8") != served:
            raise ValueError("Gateway changed the served model within one attempt")
        gateway.write_text(served, encoding="utf-8")
    return status, data


@contextlib.contextmanager
def relay(name, logs):
    url = endpoint(os.environ["LLM_BASE_URL"])
    model = os.environ["LLM_MODEL"]
    errors = []
    closed = threading.Event()
    with subprocess.Popen(["docker", "exec", "-i", name, "python", "-I", "-u", "-c", SERVER],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def pump():
            for line in proc.stdout:
                try:
                    status, data = forward(url, model, base64.b64decode(line.strip(), validate=True), logs)
                except Exception as exc:
                    # Never expose response bodies, request headers or credentials.
                    errors.append(isinstance(exc, (RelayError, OSError, http.client.HTTPException)))
                    status, data = 400, b'{"error":{"message":"Inference relay failed"}}'
                if closed.is_set():
                    return
                proc.stdin.write(str(status).encode() + b" " + base64.b64encode(data) + b"\n")
                proc.stdin.flush()

        try:
            if proc.stdout.readline().strip() != b"ready":
                raise RelayError("Inference relay did not start")
            worker = threading.Thread(target=pump, daemon=True)
            worker.start()
            yield
            if errors:
                if all(errors):
                    raise RelayError("Inference endpoint unavailable")
                raise ValueError("Inference configuration or response failed validation")
            if not worker.is_alive():
                raise RelayError("Inference relay stopped unexpectedly")
        finally:
            closed.set()
            proc.kill()
