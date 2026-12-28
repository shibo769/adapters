"""Docker smoke test. Requires only the local runner image and a synthetic HTTPS response."""

import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

import inference

PROBE = """
import http.client
import json
import socket

assert {name for _, name in socket.if_nameindex()} == {"lo"}
body = json.dumps({"model": "fixture", "tools": ["finish"]})
for path, status in [("/v1/models", 404), ("/v1/chat/completions", 200)]:
    conn = http.client.HTTPConnection("127.0.0.1", 18765, timeout=10)
    conn.request("POST", path, body)
    response = conn.getresponse()
    assert response.status == status, response.status
    if status == 200:
        assert json.loads(response.read()) == {"model": "fixture-2026-01-01"}
    conn.close()
"""


def main():
    name = "bbeh-probe-" + uuid.uuid4().hex
    subprocess.run(["docker", "run", "--network=none", "-d", "--name", name,
                    "bbeh-openhands:0.56.0", "sleep", "60"], check=True)
    try:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, LLM_MODEL="openai/fixture", LLM_BASE_URL="https://gateway.invalid/v1",
            LLM_API_KEY="dummy",
        ), patch("http.client.HTTPSConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"model":"fixture-2026-01-01"}'
            with inference.relay(name, Path(tmp)):
                subprocess.run(["docker", "exec", name, "python", "-I", "-c", PROBE], check=True, timeout=30)
            connection.assert_called_once_with("gateway.invalid", None, timeout=900)
            args = connection.return_value.request.call_args.args
            assert args[:2] == ("POST", "/v1/chat/completions")
            assert args[3]["Authorization"] == "Bearer dummy"
            assert (Path(tmp) / "served_model.txt").read_text() == "fixture-2026-01-01"
            print("Offline container reached only the mock inference endpoint.")
    finally:
        subprocess.run(["docker", "rm", "-f", name], check=True)


if __name__ == "__main__":
    main()
