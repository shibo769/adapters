"""Exercise the real OpenHands CLI in a disposable, network-disabled container.

Only a fixed synthetic prompt and a local HTTP stub are used. No BBEH rows,
credentials or performance scores are involved.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import run_mini

PROMPT = "Finish this offline check. Preserve apostrophes like ' and UTF-8 π.\n"
MODEL = "openai/gpt-4o-mini"


class Fixture(BaseHTTPRequestHandler):
    requests = 0

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if (self.path != "/v1/chat/completions" or req["model"] != "gpt-4o-mini"
                or not any(t["function"]["name"] == "finish" for t in req.get("tools", []))):
            self.send_error(400, "Expected a native finish tool")
            return
        Fixture.requests += 1
        call = {"id": "call_fixture", "type": "function", "function": {
            "name": "finish", "arguments": json.dumps({"message": "Fixture completed."})}}
        reply = {"role": "assistant", "content": None, "tool_calls": [call]}
        body = json.dumps({
            "id": "chatcmpl-fixture", "object": "chat.completion", "created": 1,
            "model": req["model"],
            "choices": [{"index": 0, "message": reply, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    assert os.environ["LLM_NATIVE_TOOL_CALLING"] == "true"
    with HTTPServer(("127.0.0.1", 0), Fixture) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = dict(os.environ, LLM_MODEL=MODEL, LLM_API_KEY="offline-fixture",
                   LLM_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                   MAX_ITERATIONS="3", LLM_NUM_RETRIES="1")
        subprocess.run([sys.executable, "-m", "openhands.core.main", f"--task={PROMPT}"],
                       env=env, stdin=subprocess.DEVNULL, timeout=150, check=True)
        server.shutdown()
    assert Fixture.requests == 1, Fixture.requests
    logs = Path("/logs/agent")
    assert run_mini.check_events(logs / "sessions", PROMPT) == "finished"
    run_mini.check_native_call(logs / "completions", MODEL)
    print("Offline CLI fixture passed: one native finish, exact prompt, terminal state verified.")


if __name__ == "__main__":
    # Docker appends each launcher's keep-alive command to the entrypoint.
    if sys.argv[1:2] == ["--serve"]:
        HTTPServer(("127.0.0.1", 18765), Fixture).serve_forever()
    else:
        main()
