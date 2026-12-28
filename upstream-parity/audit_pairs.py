"""Check raw paired OpenHands receipts before generating aggregate scores.

Use --source-dir BBEH --model openai/ID --pair raw/1 jobs/1 --pair raw/2 jobs/2
--pair raw/3 jobs/3. For a five-task smoke check, pass --smoke and one pair.
Use --first-pair for a preliminary check of one full pair before the last two runs.
This reads private logs in place, does not contact an endpoint and never retries.
"""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import UUID

import run_mini as mini


# Harbor 0.29 agent errors with a valid, non-retryable reward.
GRADED_AGENT_ERRORS = {
    "AgentTimeoutError", "ContextWindowExceededError", "ContextLengthExceededError",
    "OutputTokenExceededError", "OutputLengthExceededError", "NonZeroAgentExitCodeError",
    "AgentSafetyRefusalError", "ContentPolicyViolationError",
}


def execution_id(value):
    parsed = UUID(value)
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError("Expected a canonical execution UUID4")
    return value


def audit_original(root, key, instruction, target, evaluate, model):
    record = json.loads((root / f"{key}.json").read_bytes())
    logs = root / "logs" / key
    state = mini.check_events(logs / "sessions", instruction)
    exit_code = int((logs / "exit_code.txt").read_text(encoding="ascii"))
    result = mini.outcome(state, exit_code, logs)
    fingerprint = mini.request_fingerprint(logs, model, result)
    served = logs / "served_model.txt"
    served_model = served.read_text(encoding="utf-8") if served.exists() else None
    if result == "completed" and not served_model:
        raise ValueError(f"Missing served model for {key}")
    answer = record["answer"]
    if answer is not None and not isinstance(answer, str):
        raise ValueError(f"Invalid answer type for {key}")
    retries = mini.rerun_count(root, key, record["run_id"])
    expected = dict(outcome=result, served_model=served_model, reruns=retries, task_id=key,
                    agent="openhands", version=mini.VERSION, model=model,
                    prompt_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
                    timeout_sec=900, completed=True, native_tool_calling=True, agent_state=state,
                    score=int(answer is not None and evaluate(answer, target)))
    for field, value in expected.items():
        if type(record[field]) is not type(value) or record[field] != value:
            raise ValueError(f"Original {field} mismatch for {key}")
    return fingerprint, execution_id(record['run_id']), served_model


def audit_harbor(path, trial, instruction, model):
    info = trial["agent_info"]
    config = trial["config"]
    agent = config["agent"]
    options = agent.get("kwargs", {})
    # Docker may combine dependency warnings with CLI --version output.
    # Also verify the package version written inside the actual session below.
    lines = info["version"].strip().splitlines()
    if not lines or lines[-1].strip() not in (mini.VERSION, f"OpenHands version: {mini.VERSION}"):
        raise ValueError(f"Harbor agent version mismatch in {path}")
    if info["name"] != "openhands" or options.get("disable_tool_calls", False):
        raise ValueError(f"Harbor agent configuration mismatch in {path}")
    if agent["model_name"] != model:
        raise ValueError(f"Harbor model mismatch in {path}")
    # The baseline uses OpenHands defaults. Custom sampling/iteration overrides
    # require explicitly matching changes on both sides before running.
    if any(options.get(k) is not None for k in (
        "temperature", "top_p", "max_iterations", "reasoning_effort", "max_budget_per_task",
        "model_info", "git_version",
    )):
        raise ValueError(f"Unexpected Harbor agent overrides in {path}")
    multiplier = config.get("agent_timeout_multiplier")
    if multiplier is None:
        multiplier = config.get("timeout_multiplier", 1)
    if (multiplier != 1 or agent.get("override_timeout_sec") not in (None, 900)
            or (agent.get("max_timeout_sec") is not None and agent["max_timeout_sec"] < 900)):
        raise ValueError(f"Harbor timeout mismatch in {path}")
    error = trial.get("exception_info")
    if error is not None and (not isinstance(error, dict) or error.get("exception_type") not in GRADED_AGENT_ERRORS):
        raise ValueError(f"Unexpected Harbor failure in {path}")
    if (not trial.get("finished_at") or config.get("source_trial") is not None
            or trial.get("reward_valid") is not True
            or trial.get("verifier_environment_mode") != "separate"):
        raise ValueError(f"Incomplete Harbor trial in {path}")
    reward = trial["verifier_result"]["rewards"]["reward"]
    if type(reward) not in (int, float) or reward not in (0, 1):
        raise ValueError(f"Invalid Harbor reward in {path}")
    logs = path.parent / "agent"
    state = mini.check_events(logs / "sessions", instruction)
    if ((error is not None or state in ("context_limit", "refusal"))
            and not any((logs / "completions").glob("*.json"))):
        # An interrupted first request has no completion. Keep the graded
        # attempt and check for copied session events instead.
        events = sorted((logs / "sessions").glob("*/events/*.json"))
        return hashlib.sha256(b"".join(p.read_bytes() for p in events)).digest()
    return mini.check_native_call(logs / "completions", model)


def audit(pairs, source, model, smoke, first_pair=False):
    if smoke and first_pair:
        raise ValueError("Smoke and first-pair checks are separate stages")
    if len(pairs) != (1 if smoke or first_pair else 3):
        raise ValueError("Expected a smoke pair, a first full pair or three complete parity pairs")
    if len({root.resolve() for pair in pairs for root in pair}) != len(pairs) * 2:
        raise ValueError("Run directories must be distinct")
    rows, evaluate = mini.source(source)
    ids = mini.selected()[:5] if smoke else mini.selected()
    tasks = {f"bbeh-mini-{i:04d}": rows[i - 1] for i in ids}
    trial_ids = set()
    fingerprints = set()
    run_ids = set()
    served_models = set()
    for original, job in pairs:
        if {p.stem for p in original.glob("*.json")} != tasks.keys():
            raise ValueError(f"Wrong original task set in {original}")
        seen = set()
        original_id = None
        job_id = execution_id(json.loads((job / "result.json").read_bytes())["id"])
        for path in job.glob("*/result.json"):
            trial = json.loads(path.read_bytes())
            name = trial["task_name"]
            key = name.removeprefix("google-deepmind/")
            if key == name or key not in tasks or key in seen or trial["id"] in trial_ids:
                raise ValueError(f"Unexpected or duplicate Harbor trial in {path}")
            if trial["config"]["job_id"] != job_id:
                raise ValueError(f"Mixed Harbor runs in {job}")
            seen.add(key)
            trial_ids.add(trial["id"])
            row = tasks[key]
            instruction = mini.prompt(row)
            left, run_id, served = audit_original(original, key, instruction, row["target"], evaluate, model)
            if original_id is not None and run_id != original_id:
                raise ValueError(f"Mixed original runs in {original}")
            original_id = run_id
            if served:
                served_models.add(served)
            right = audit_harbor(path, trial, instruction, model)
            for log in (path.parent / "agent" / "completions").glob("*.json"):
                served = json.loads(log.read_bytes())["response"]["model"]
                if not isinstance(served, str) or not served.strip():
                    raise ValueError("Missing served model in a Harbor response")
                served_models.add(served)
            if len(served_models) > 1:
                raise ValueError("Gateway changed served model within or between pairs")
            if left == right or left in fingerprints or right in fingerprints:
                raise ValueError(f"Reused completion receipt for {key}")
            fingerprints.update((left, right))
        if seen != tasks.keys():
            raise ValueError(f"Missing Harbor trials in {job}")
        if original_id == job_id or original_id in run_ids or job_id in run_ids:
            raise ValueError("Reused run ID")
        run_ids.update((original_id, job_id))
    return len(trial_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Exact LiteLLM model ID, including provider")
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True,
                        metavar=("ORIGINAL", "HARBOR"))
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--smoke", action="store_true")
    stage.add_argument("--first-pair", action="store_true", help="Preliminary audit of the first full pair only")
    args = parser.parse_args()
    try:
        count = audit(args.pair, args.source_dir, args.model, args.smoke, args.first_pair)
    except (KeyError, OSError, ValueError, TypeError, AttributeError, IndexError) as exc:
        parser.error(str(exc))
    label = "smoke" if args.smoke else "preliminary" if args.first_pair else "final"
    print(f"Checked {count} matched pairs of trial receipts ({label}).")
