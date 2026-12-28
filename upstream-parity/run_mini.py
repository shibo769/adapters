"""Run a pinned OpenHands agent on raw BBEH Mini rows without importing Harbor.

The default mode only inspects the upstream inputs. Use --run with a separate
output directory for each approved repetition. It requires the companion image
and LLM_MODEL, LLM_BASE_URL and LLM_API_KEY in the parent environment.
Live runs use an OpenAI-compatible HTTPS endpoint with non-streaming chat
completions. Only the host relay can reach it. The sandbox has no network.
The model never receives the dataset, reference answers or scorer as mounts.
After a classified infrastructure failure, repeat the same --run command
with --resume to archive its logs and retry only the failed task, then continue.
Keep raw session logs private. Audit both sides with audit_pairs.py before scoring.
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

from event_status import ProviderFailure, event_status

DATA_SHA256 = "14e77b3d6be68faa008d268abf53b1f8d2420ffdd762504a304dafc3f8d43026"
EVAL_SHA256 = "4b4f06e5babb015de2ba639bae995a5526182ffb5b5890af54dfcf038580eb34"
VERSION = "0.56.0"
SUFFIX = (
    '\n\n'
    'Think step by step, and when you provide the final answer, please use the prefix "The answer is:" without any modification, and provide the answer directly, with no formatting, no bolding, and no markup. For instance: "The answer is: 42" or "The answer is: yes". If the question is multiple choice with a single correct answer, the final answer must only be the letter corresponding to the correct answer. For example, "The answer is: (a)".'
    '\n\nWrite your final answer to `/workspace/answer.txt` as UTF-8 text.\n'
)
READ_OUTPUT = """
import json
from pathlib import Path
path = Path('/workspace/answer.txt')
try:
    value = path.read_text(encoding='utf-8') if path.is_file() and not path.is_symlink() else None
except (OSError, UnicodeDecodeError):
    value = None
print(json.dumps(value))
"""


def pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong upstream revision or line endings at {path}")
    return data


def source(root):
    examples = json.loads(pinned(root / "bbeh/mini/data.json", DATA_SHA256))["examples"]
    code = pinned(root / "bbeh/evaluate.py", EVAL_SHA256)
    evaluator = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, "evaluate.py", "exec"), evaluator)
    return examples, evaluator["evaluate_correctness"]


def selected():
    groups = json.loads(Path(__file__).with_name("strata.json").read_bytes())
    if len(groups) != 23 or any(len(rows) != 20 for rows in groups.values()):
        raise ValueError("Invalid family sizes")
    if sorted(i for group in groups.values() for i in group) != list(range(1, 461)):
        raise ValueError("Invalid Mini row mapping")
    def rank(i):
        return hashlib.sha256(f"bbeh-mini-v1:{i}".encode()).digest()
    return sorted(i for group in groups.values() for i in sorted(group, key=rank)[:2])


def prompt(row):
    # Harbor 0.29 removes initial blank lines when loading instruction.md.
    # This affects row 164 in the fixed subset. No other text is stripped.
    return row["input"].lstrip("\n") + SUFFIX


def check_events(sessions, instruction):
    """The OpenHands CLI can exit successfully even on a controller error."""
    session_dirs = [d for d in sessions.iterdir() if d.is_dir()]
    if len(session_dirs) != 1:
        raise ValueError(f"Expected one OpenHands session in {sessions}")
    events = (session_dirs[0] / "events").glob("*.json")
    first_message = state = version = None
    reason = ""
    for path in sorted(events, key=lambda p: int(p.stem)):
        event = json.loads(path.read_bytes())
        if event.get("source") == "user" and event.get("action") == "message":
            if first_message is None:
                first_message = event["args"]["content"]
        if event.get("source") == "environment" and event.get("observation") == "agent_state_changed":
            state = event["extras"]["agent_state"]
            reason = event["extras"].get("reason", "")
        if event.get("action") == "system":
            version = event["args"]["openhands_version"]
    if version != VERSION:
        raise ValueError(f"Missing or incorrect OpenHands version in {sessions}")
    if first_message != instruction:
        raise ValueError(f"Missing or mismatched initial prompt in {sessions}")
    # A controller can stop, pause or error after making a valid attempt.
    # Validate evidence of model use separately, including for a timeout.
    if not isinstance(state, str) or not state:
        raise ValueError(f"Missing OpenHands state in {sessions}")
    return event_status(state, reason)


def outcome(state, exit_code, logs):
    if exit_code == 124:
        return "timeout"
    if state == "context_limit" or (logs / "context_limit").exists():
        return "context_limit"
    if exit_code or (logs / "refusal").exists() or state not in ("finished", "rejected"):
        return "agent_error"
    return "completed"


def request_fingerprint(logs, model, result):
    if any((logs / "completions").glob("*.json")) or result == "completed":
        return check_native_call(logs / "completions", model)
    # A first call can hit the context limit or timeout before a response
    # exists. The host relay records the actual request before dispatch.
    raw = (logs / "request.json").read_bytes()
    request = json.loads(raw)
    if request["model"] != model or request["native_tool_calling"] is not True:
        raise ValueError(f"Invalid inference request in {logs}")
    return hashlib.sha256(raw).digest()


def check_native_call(completions, model):
    """Inspect the first real request, never print or export raw request data."""
    files = sorted(completions.glob("*.json"), key=lambda p: float(p.stem.rsplit("-", 1)[1]))
    if not files or files[0].stem.rsplit("-", 1)[0] != model.replace("/", "__"):
        raise ValueError(f"Missing or mismatched model completion in {completions}")
    raw = files[0].read_bytes()
    first = json.loads(raw)
    if (not first["kwargs"].get("tools") or "fncall_messages" in first
            or "fncall_response" in first):
        raise ValueError(f"Expected native tool calling in {completions}")
    # Includes the request timestamp, so identical answers are still valid.
    return hashlib.sha256(raw).digest()


class InfrastructureError(RuntimeError):
    """An identified infrastructure failure that permits an explicit retry."""


def check_environment(offline):
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if not os.getenv(key):
            raise ValueError(f"Missing {key}")
    if not offline:
        import inference
        if not re.fullmatch(r"openai/[^/\s]+(?:/[^/\s]+)*", os.environ["LLM_MODEL"]):
            raise ValueError("Expected LLM_MODEL=openai/<gateway-id>")
        inference.endpoint(os.environ["LLM_BASE_URL"])


def run_agent(instruction, image, logs, *, offline=False):
    check_environment(offline)
    name = "bbeh-mini-" + uuid.uuid4().hex
    logs.mkdir(parents=True)
    if offline:
        # Only the synthetic loopback fixture uses this branch.
        env = ["--env", "LLM_API_KEY", "--env", "LLM_BASE_URL"]
        connection = contextlib.nullcontext()
    else:
        import inference
        env = ["--env", "LLM_API_KEY=loopback", "--env", "LLM_BASE_URL=" + inference.LOCAL]
        connection = inference.relay(name, logs)
    docker = ["docker", "run", "-d", "--name", name, "--cpus=1", "--memory=2048m",
              "--network=none", *env, "--env", "LLM_MODEL", "--env", "LLM_NATIVE_TOOL_CALLING=true",
              image, "sleep", "1200"]
    try:
        subprocess.run(docker, check=True, stdout=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise InfrastructureError("Docker failed to start the task container") from exc
    try:
        # Enforce the agent's deadline inside Docker. Timing out the docker
        # client alone would leave the agent running while we read its answer.
        with connection, (logs / "openhands.txt").open("wb") as log:
            agent = subprocess.run(
                ["docker", "exec", name, "timeout", "--kill-after=5", "900",
                 "/opt/openhands-venv/bin/python", "-m", "openhands.core.main", f"--task={instruction}"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=935,
            )
            # Save these before the relay reports a failed request on exit.
            (logs / "exit_code.txt").write_text(str(agent.returncode), encoding="ascii")
            for folder in ("sessions", "completions"):
                subprocess.run(["docker", "cp", f"{name}:/logs/agent/{folder}",
                                str(logs / folder)], check=True, timeout=30)
        try:
            state = check_events(logs / "sessions", instruction)
        except ProviderFailure as exc:
            raise InfrastructureError("OpenHands reported a provider failure") from exc
        result = outcome(state, agent.returncode, logs)
        request_fingerprint(logs, os.environ["LLM_MODEL"], result)
        answer = json.loads(subprocess.check_output(
            ["docker", "exec", name, "python", "-I", "-c", READ_OUTPUT], timeout=30,
        ))
        if answer is not None and not isinstance(answer, str):
            raise ValueError("Unexpected answer format")
        # A killed process need not have flushed its final trajectory.
        subprocess.run(["docker", "cp", f"{name}:/logs/agent/openhands.trajectory.json",
                        str(logs / "trajectory.json")], check=False, timeout=30)
        return answer, state
    finally:
        subprocess.run(["docker", "rm", "-f", name], check=True, stdout=subprocess.DEVNULL)


def prepare_run(root, image, indices, resume):
    check_environment(False)
    config = dict(image=image, indices=indices, model=os.environ["LLM_MODEL"], agent_version=VERSION,
                  endpoint_sha256=hashlib.sha256(os.environ["LLM_BASE_URL"].encode()).hexdigest(),
                  prompt_suffix_sha256=hashlib.sha256(SUFFIX.encode()).hexdigest(),
                  dataset_sha256=DATA_SHA256, evaluator_sha256=EVAL_SHA256)
    metadata = root / "logs" / "run.json"
    if resume:
        manifest = json.loads(metadata.read_bytes())
        run_id = manifest.pop("run_id")
        parsed = uuid.UUID(run_id)
        if parsed.version != 4 or str(parsed) != run_id or manifest != config:
            raise ValueError("Resume requires the same original run configuration")
        return run_id
    root.mkdir(parents=True, exist_ok=False)
    metadata.parent.mkdir()
    run_id = str(uuid.uuid4())
    metadata.write_text(json.dumps(dict(run_id=run_id, **config)), encoding="utf-8")
    return run_id


def check_failure(logs, key, run_id):
    marker = logs / "infrastructure.json"
    if not marker.is_file():
        raise ValueError(f"No verified infrastructure failure for {key}, refusing to retry")
    failure = json.loads(marker.read_bytes())
    if (failure.get("task_id") != key or failure.get("run_id") != run_id
            or failure.get("reason") not in ("InfrastructureError", "RelayError")):
        raise ValueError(f"Invalid infrastructure record for {key}")


def rerun_count(root, key, run_id):
    archive = root / "incomplete" / key
    count = len(list(archive.iterdir())) if archive.exists() else 0
    for number in range(1, count + 1):
        check_failure(archive / str(number), key, run_id)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, default=Path.cwd())
    parser.add_argument("--run", action="store_true", help="Use the configured model endpoint (billable)")
    parser.add_argument("--output-dir", type=Path, help="Output directory for one run")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted --run after infrastructure failure")
    parser.add_argument("--image", default="bbeh-openhands:0.56.0")
    parser.add_argument("--smoke", action="store_true", help="First five IDs of the proposed parity subset")
    args = parser.parse_args()
    if args.run and not args.output_dir:
        parser.error("--run requires --output-dir")
    if args.resume and not args.run:
        parser.error("--resume requires --run")
    rows, evaluate = source(args.source_dir)
    indices = selected()[:5] if args.smoke else selected()
    if args.run:
        import inference
        run_id = prepare_run(args.output_dir, args.image, indices, args.resume)
    for index in indices:
        key = f"bbeh-mini-{index:04d}"
        row = rows[index - 1]
        instruction = prompt(row)
        digest = hashlib.sha256(instruction.encode()).hexdigest()
        if not args.run:
            print(key, digest)
            continue
        logs = args.output_dir / "logs" / key
        record = args.output_dir / f"{key}.json"
        reruns = rerun_count(args.output_dir, key, run_id)
        if record.exists():
            previous = json.loads(record.read_bytes())
            if (previous.get("run_id") != run_id or previous.get("task_id") != key
                    or previous.get("completed") is not True or previous.get("prompt_sha256") != digest
                    or previous.get("reruns") != reruns or previous.get("model") != os.environ["LLM_MODEL"]):
                raise ValueError(f"Invalid existing receipt for {key}, refusing to retry")
            continue
        if logs.exists():
            if not args.resume:
                raise ValueError(f"Existing attempt for {key}")
            check_failure(logs, key, run_id)
            reruns += 1
            archive = args.output_dir / "incomplete" / key / str(reruns)
            archive.parent.mkdir(parents=True, exist_ok=True)
            logs.rename(archive)
        try:
            answer, state = run_agent(instruction, args.image, logs)
        except (InfrastructureError, inference.RelayError) as exc:
            failure = dict(run_id=run_id, task_id=key, reason=type(exc).__name__)
            (logs / "infrastructure.json").write_text(json.dumps(failure), encoding="utf-8")
            raise
        exit_code = int((logs / "exit_code.txt").read_text(encoding="ascii"))
        served = logs / "served_model.txt"
        result = dict(completed=True, task_id=key, answer=answer, prompt_sha256=digest,
                      run_id=run_id, reruns=reruns, outcome=outcome(state, exit_code, logs),
                      served_model=served.read_text(encoding="utf-8") if served.exists() else None,
                      agent_state=state, native_tool_calling=True,
                      score=int(answer is not None and evaluate(answer, row["target"])),
                      model=os.environ["LLM_MODEL"], agent="openhands", version=VERSION, timeout_sec=900)
        with record.open("x", encoding="utf-8") as destination:
            json.dump(result, destination, indent=2)
            destination.write("\n")
        print(key, "recorded", file=sys.stderr)


if __name__ == "__main__":
    main()
