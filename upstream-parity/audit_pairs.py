"""Check raw paired OpenHands receipts before generating aggregate scores.

Use --source-dir BBEH --model openai/ID --pair raw/1 jobs/1 --pair raw/2 jobs/2
--pair raw/3 jobs/3. For a five-task smoke check, pass --smoke and one pair.
This reads private logs in place, does not contact an endpoint and never retries.
"""

import argparse
import hashlib
import json
from pathlib import Path

import run_mini as mini


def audit_original(root, key, instruction, target, evaluate, model):
    record = json.loads((root / f"{key}.json").read_bytes())
    logs = root / "logs" / key
    state = mini.check_events(logs / "sessions", instruction)
    fingerprint = mini.check_native_call(logs / "completions", model)
    answer = record["answer"]
    if answer is not None and not isinstance(answer, str):
        raise ValueError(f"Invalid answer type for {key}")
    expected = dict(task_id=key, agent="openhands", version=mini.VERSION, model=model,
                    prompt_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
                    timeout_sec=900, completed=True, native_tool_calling=True, agent_state=state,
                    score=int(answer is not None and evaluate(answer, target)))
    for field, value in expected.items():
        if type(record[field]) is not type(value) or record[field] != value:
            raise ValueError(f"Original {field} mismatch for {key}")
    return fingerprint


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
    if (not trial.get("finished_at") or trial.get("exception_info") is not None
            or trial.get("reward_valid") is not True
            or trial.get("verifier_environment_mode") != "separate"):
        raise ValueError(f"Incomplete Harbor trial in {path}")
    reward = trial["verifier_result"]["rewards"]["reward"]
    if type(reward) not in (int, float) or reward not in (0, 1):
        raise ValueError(f"Invalid Harbor reward in {path}")
    logs = path.parent / "agent"
    mini.check_events(logs / "sessions", instruction)
    return mini.check_native_call(logs / "completions", model)


def audit(pairs, source, model, smoke):
    if len(pairs) != (1 if smoke else 3):
        raise ValueError("Expected one smoke pair or three complete parity pairs")
    if len({root.resolve() for pair in pairs for root in pair}) != len(pairs) * 2:
        raise ValueError("Run directories must be distinct")
    rows, evaluate = mini.source(source)
    ids = mini.selected()[:5] if smoke else mini.selected()
    tasks = {f"bbeh-mini-{i:04d}": rows[i - 1] for i in ids}
    trial_ids = set()
    fingerprints = set()
    for original, job in pairs:
        if {p.stem for p in original.glob("*.json")} != tasks.keys():
            raise ValueError(f"Wrong original task set in {original}")
        seen = set()
        for path in job.glob("*/result.json"):
            trial = json.loads(path.read_bytes())
            name = trial["task_name"]
            key = name.removeprefix("google-deepmind/")
            if key == name or key not in tasks or key in seen or trial["id"] in trial_ids:
                raise ValueError(f"Unexpected or duplicate Harbor trial in {path}")
            seen.add(key)
            trial_ids.add(trial["id"])
            row = tasks[key]
            instruction = mini.prompt(row)
            left = audit_original(original, key, instruction, row["target"], evaluate, model)
            right = audit_harbor(path, trial, instruction, model)
            if left == right or left in fingerprints or right in fingerprints:
                raise ValueError(f"Reused completion receipt for {key}")
            fingerprints.update((left, right))
        if seen != tasks.keys():
            raise ValueError(f"Missing Harbor trials in {job}")
    return len(trial_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Exact LiteLLM model ID, including provider")
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True,
                        metavar=("ORIGINAL", "HARBOR"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        count = audit(args.pair, args.source_dir, args.model, args.smoke)
    except (KeyError, OSError, ValueError, TypeError, AttributeError, IndexError) as exc:
        parser.error(str(exc))
    print(f"Checked {count} matched pairs of trial receipts.")
