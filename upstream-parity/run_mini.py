"""Run a pinned OpenHands agent on raw BBEH Mini rows without importing Harbor.

The default mode only inspects the upstream inputs. Use --run with a separate
output directory for each approved repetition. It requires the companion image
and LLM_MODEL, LLM_BASE_URL and LLM_API_KEY in the parent environment.
The model never receives the dataset, reference answers or scorer as mounts.
Keep raw session logs private. Audit both sides with audit_pairs.py before scoring.
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

DATA_SHA256 = "14e77b3d6be68faa008d268abf53b1f8d2420ffdd762504a304dafc3f8d43026"
EVAL_SHA256 = "4b4f06e5babb015de2ba639bae995a5526182ffb5b5890af54dfcf038580eb34"
VERSION = "0.56.0"
SUFFIX = "\n\nWrite your final answer to `/workspace/answer.txt` as UTF-8 text.\n"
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
    # Harbor 0.28.0 removes initial blank lines when loading instruction.md.
    # This affects row 164 in the fixed subset. No other text is stripped.
    return row["input"].lstrip("\n") + SUFFIX


def check_events(sessions, instruction):
    """The OpenHands CLI can exit successfully even on a controller error."""
    session_dirs = [d for d in sessions.iterdir() if d.is_dir()]
    if len(session_dirs) != 1:
        raise ValueError(f"Expected one OpenHands session in {sessions}")
    events = (session_dirs[0] / "events").glob("*.json")
    first_message = state = version = None
    for path in sorted(events, key=lambda p: int(p.stem)):
        event = json.loads(path.read_bytes())
        if event.get("source") == "user" and event.get("action") == "message":
            if first_message is None:
                first_message = event["args"]["content"]
        if event.get("source") == "environment" and event.get("observation") == "agent_state_changed":
            state = event["extras"]["agent_state"]
        if event.get("action") == "system":
            version = event["args"]["openhands_version"]
    if version != VERSION:
        raise ValueError(f"Missing or incorrect OpenHands version in {sessions}")
    if first_message != instruction:
        raise ValueError(f"Missing or mismatched initial prompt in {sessions}")
    # An explicit model refusal is a valid attempt. Preserve missing answers
    # as null so the ordinary evaluator records a zero. Never retry here.
    if state not in ("finished", "rejected"):
        raise ValueError(f"Unresolved OpenHands state {state!r} in {sessions}")
    return state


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


def run_agent(instruction, image, logs, *, offline=False):
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if not os.getenv(key):
            raise ValueError(f"Missing {key}")
    name = "bbeh-mini-" + uuid.uuid4().hex
    logs.mkdir(parents=True)
    docker = ["docker", "run", "-d", "--name", name, "--cpus=1", "--memory=2048m",
              *(["--network=none"] if offline else []),
              "--env", "LLM_API_KEY", "--env", "LLM_BASE_URL", "--env", "LLM_MODEL",
              "--env", "LLM_NATIVE_TOOL_CALLING=true",
              image, "sleep", "1200"]
    subprocess.run(docker, check=True, stdout=subprocess.DEVNULL)
    try:
        with (logs / "openhands.txt").open("wb") as log:
            subprocess.run(
                ["docker", "exec", name, "/opt/openhands-venv/bin/python", "-m",
                 "openhands.core.main", f"--task={instruction}"],
                check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=900,
            )
        for folder in ("sessions", "completions"):
            subprocess.run(["docker", "cp", f"{name}:/logs/agent/{folder}",
                            str(logs / folder)], check=True, timeout=30)
        state = check_events(logs / "sessions", instruction)
        check_native_call(logs / "completions", os.environ["LLM_MODEL"])
        answer = json.loads(subprocess.check_output(
            ["docker", "exec", name, "python", "-I", "-c", READ_OUTPUT], timeout=30,
        ))
        if answer is not None and not isinstance(answer, str):
            raise ValueError("Unexpected answer format")
        subprocess.run(["docker", "cp", f"{name}:/logs/agent/openhands.trajectory.json",
                        str(logs / "trajectory.json")], check=True, timeout=30)
        return answer, state
    finally:
        subprocess.run(["docker", "rm", "-f", name], check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, default=Path.cwd())
    parser.add_argument("--run", action="store_true", help="Use the configured model endpoint (billable)")
    parser.add_argument("--output-dir", type=Path, help="Fresh output directory for one run")
    parser.add_argument("--image", default="bbeh-openhands:0.56.0")
    parser.add_argument("--smoke", action="store_true", help="First five IDs of the proposed parity subset")
    args = parser.parse_args()
    if args.run and not args.output_dir:
        parser.error("--run requires --output-dir")
    rows, evaluate = source(args.source_dir)
    indices = selected()[:5] if args.smoke else selected()
    if args.run:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    for index in indices:
        key = f"bbeh-mini-{index:04d}"
        row = rows[index - 1]
        instruction = prompt(row)
        digest = hashlib.sha256(instruction.encode()).hexdigest()
        if not args.run:
            print(key, digest)
            continue
        answer, state = run_agent(instruction, args.image, args.output_dir / "logs" / key)
        result = dict(completed=True, task_id=key, answer=answer, prompt_sha256=digest,
                      agent_state=state, native_tool_calling=True,
                      score=int(answer is not None and evaluate(answer, row["target"])),
                      model=os.environ["LLM_MODEL"], agent="openhands", version=VERSION, timeout_sec=900)
        (args.output_dir / f"{key}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(key, "recorded", file=sys.stderr)


if __name__ == "__main__":
    main()
