"""Score one completed BBEH Mini run and carry its identity into compare.py.

Run from src/bbeh. Keep profiles outside the raw and normalized score directories.

uv run python scripts/score_run.py harbor jobs/1 --profile profiles/harbor-1.json > harbor/1.json
uv run python scripts/score_run.py original raw/1 --profile profiles/original-1.json --source-dir ../bbeh-repo > original/1.json

See scripts/parity.md for the profile schema and which fields require a launcher log.
"""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

from bbeh.adapter import fetch, instruction, select
from bbeh.parity import (
    check_harbor, execution_id, package, read_json, require_match, rerun_count, validate_profile,
)


# Harbor 0.29's graded, non-retryable agent outcomes. Never treat an unknown
# error or an infrastructure error as a scored failure via a policy override.
GRADED_AGENT_ERRORS = {
    "AgentTimeoutError", "ContextWindowExceededError", "ContextLengthExceededError",
    "OutputTokenExceededError", "OutputLengthExceededError", "NonZeroAgentExitCodeError",
    "AgentSafetyRefusalError", "ContentPolicyViolationError",
}


def original_scores(directory: Path, source: Path, profile: dict) -> dict:
    validate_profile(profile, "original")
    selection = select("parity")
    if {path.stem for path in directory.glob("*.json")} != set(selection):
        raise ValueError("Expected exactly one original record per parity example")
    examples = json.loads(fetch("bbeh/mini/data.json", source))["examples"]
    # Execute only the original file whose bytes match the pinned SHA-256.
    evaluator = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(fetch("bbeh/evaluate.py", source), "evaluate.py", "exec"), evaluator)
    scores = {}
    run_id = None
    reruns = 0
    for key, (row, _) in selection.items():
        record = read_json(directory / f"{key}.json")
        if not isinstance(record, dict):
            raise ValueError(f"Malformed upstream record for {key}")
        receipt_id = execution_id(record.get("run_id"))
        if run_id is None:
            run_id = receipt_id
        require_match(receipt_id, run_id, f"{key} run_id")
        reruns += rerun_count(record.get("reruns"))
        prompt = instruction(examples[row - 1]["input"]).lstrip("\n")
        expected = {
            "task_id": key, "model": profile["model"], "agent": profile["agent"],
            "version": profile["agent_version"], "timeout_sec": profile["settings"]["timeout_sec"],
            "native_tool_calling": profile["settings"]["native_tool_calling"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        }
        for field, value in expected.items():
            require_match(record.get(field), value, f"{key} {field}")
        if "driver_revision" in record:
            require_match(record["driver_revision"], profile["driver_revision"], "driver revision")
        for field, value in profile["settings"].items():
            if field in record:
                require_match(record[field], value, field)
        if (record.get("completed") is not True or "answer" not in record
                or record.get("outcome") not in ("completed", "timeout", "context_limit", "agent_error")):
            raise ValueError(f"Incomplete upstream record for {key}")
        # A first-request timeout or context error may have no response.
        if record["outcome"] == "completed" or record.get("served_model") is not None:
            require_match(record.get("served_model"), profile["served_model"], f"{key} served_model")
        answer = record["answer"]
        if answer is not None and not isinstance(answer, str):
            raise ValueError(f"Malformed answer for {key}")
        reference = examples[row - 1]["target"]
        scores[key] = int(answer is not None and evaluator["evaluate_correctness"](answer, reference))
    return package(profile, scores, run_id, reruns)


def harbor_scores(job: Path, profile: dict) -> dict:
    validate_profile(profile, "harbor")
    selection = select("parity")
    scores = {}
    result = read_json(job / "result.json")
    if (not isinstance(result, dict) or not result.get("finished_at")
            or result.get("n_total_trials") != len(selection) or not isinstance(result.get("stats"), dict)):
        raise ValueError("Expected a completed Harbor parity job")
    run_id = execution_id(result.get("id"))
    reruns = rerun_count(result["stats"].get("n_retries"))
    trial_ids = set()
    for path in sorted(job.glob("*/result.json")):
        trial = read_json(path)
        if not isinstance(trial, dict) or not isinstance(trial.get("task_name"), str):
            raise ValueError(f"Missing Harbor task name in {path}")
        name = trial["task_name"]
        key = name.removeprefix("google-deepmind/")
        if name == key or key not in selection or key in scores:
            raise ValueError(f"Unexpected or duplicate trial for {name}")
        trial_id = execution_id(trial.get("id"))
        if trial_id in trial_ids:
            raise ValueError(f"Duplicate Harbor trial ID for {name}")
        trial_ids.add(trial_id)
        if not isinstance(trial.get("config"), dict):
            raise ValueError(f"Missing Harbor configuration for {name}")
        require_match(trial["config"].get("job_id"), run_id, f"{key} job_id")
        error = trial.get("exception_info")
        if error is not None and (
            not isinstance(error, dict) or not isinstance(error.get("exception_type"), str)
            or error["exception_type"] not in GRADED_AGENT_ERRORS
        ):
            raise ValueError(f"Unexpected Harbor failure for {name}")
        if (not trial.get("finished_at")
                or trial.get("reward_valid") is not True or trial.get("verifier_environment_mode") != "separate"):
            raise ValueError(f"Invalid trial for {name}")
        check_harbor(trial, profile)
        # OpenHands 0.56 records the gateway's model in each local completion.
        # A graded agent failure may precede the first completion.
        for log in (path.parent / "agent" / "completions").glob("*.json"):
            completion = read_json(log)
            response = completion.get("response") if isinstance(completion, dict) else None
            if not isinstance(response, dict):
                raise ValueError(f"Malformed Harbor completion for {name}")
            require_match(response.get("model"), profile["served_model"], f"{key} served_model")
        score = trial["verifier_result"]["rewards"]["reward"]
        if type(score) not in (int, float) or score not in (0, 1):
            raise ValueError(f"Invalid score for {name}")
        scores[key] = int(score)
    return package(profile, scores, run_id, reruns)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("side", choices=["original", "harbor"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", type=Path, required=True, help="Effective settings recorded for this run")
    parser.add_argument("--source-dir", type=Path, help="Pinned upstream repository (original side only)")
    args = parser.parse_args()
    if (args.source_dir is not None) != (args.side == "original"):
        parser.error("Provide --source-dir only and always for original runs")
    try:
        profile = read_json(args.profile)
        if args.side == "original":
            run = original_scores(args.directory, args.source_dir, profile)
        else:
            run = harbor_scores(args.directory, profile)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(run, sort_keys=True))


if __name__ == "__main__":
    main()
