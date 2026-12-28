"""Summarize paired BBEH-Mini run files. No agents or network calls.

uv run python scripts/compare.py original/ harbor/ --ids bbeh-mini-0001 bbeh-mini-0002 ...
Alternatively, use --manifest ids.json with a JSON array of task IDs.
Use the same three filenames in both directories, one JSON object per run.
Use score_run.py to generate each {manifest, scores} file. Units are fractions.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from bbeh.adapter import select
from bbeh.parity import check_manifest, read_json, require_match


def load_runs(directory, ids, side):
    paths = sorted(directory.glob("*.json"))
    if len(paths) != 3:
        raise ValueError(f"{directory} must contain exactly three JSON files")
    runs = {}
    identity = None
    executions = {}
    seen = set()
    for path in paths:
        try:
            run = read_json(path)
            if not isinstance(run, dict) or run.keys() != {"manifest", "scores"}:
                raise ValueError("expected {manifest, scores} from score_run.py")
            profile, run_id, reruns = check_manifest(run["manifest"], side, ids)
            if run_id in seen:
                raise ValueError(f"Duplicate {side} run_id {run_id}")
            seen.add(run_id)
            if identity is None:
                identity = profile
            else:
                for field in identity:
                    require_match(profile[field], identity[field], field)
            data = run["scores"]
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if not isinstance(data, dict) or set(data) != set(ids):
            raise ValueError(f"{path} must have exactly the expected task IDs")
        for task, score in data.items():
            if type(score) not in (int, float) or score not in (0, 1):
                raise ValueError(f"{path}: nonbinary grade for {task}")
        runs[path.name] = data
        executions[path.name] = {
            "run_id": run_id, "attempted": len(data) + reruns, "scored": len(data), "reruns": reruns,
        }
    return runs, identity, executions


def summarize(original, harbor, ids):
    if (not isinstance(ids, list) or not all(isinstance(key, str) for key in ids)
            or sorted(ids) != sorted(select("parity"))):
        raise ValueError("expected exactly the pinned 46 BBEH Mini parity IDs")
    left, original_profile, original_executions = load_runs(original, ids, "original")
    right, harbor_profile, harbor_executions = load_runs(harbor, ids, "harbor")
    original_ids = {row["run_id"] for row in original_executions.values()}
    if any(row["run_id"] in original_ids for row in harbor_executions.values()):
        raise ValueError("Duplicate run_id across evaluation sides")
    # Each side has one pinned driver. Only the driver and the side can differ.
    common = {k: v for k, v in original_profile.items() if k not in ("driver_revision", "side")}
    for field, value in common.items():
        require_match(harbor_profile[field], value, field)
    if left.keys() != right.keys():
        raise ValueError("pair runs by identical filenames in original and harbor")
    names = sorted(left)
    a, b = ([mean(side[n].values()) for n in names] for side in (left, right))
    discordance = {t: [n for n in names if left[n][t] != right[n][t]] for t in ids}
    return {
        "metric": "micro_accuracy",
        "experiment": common,
        "driver_revisions": {"original": original_profile["driver_revision"],
                             "harbor": harbor_profile["driver_revision"]},
        "tasks_per_run": len(ids),
        "run_order": names,
        "executions": {"original": original_executions, "harbor": harbor_executions},
        "original_runs": a,
        "harbor_runs": b,
        "original": {"mean": mean(a), "sample_sem": stdev(a) / math.sqrt(len(a))},
        "harbor": {"mean": mean(b), "sample_sem": stdev(b) / math.sqrt(len(b))},
        "ranges_overlap": max(min(a), min(b)) <= min(max(a), max(b)),
        "paired_run_mse": mean((x - y) ** 2 for x, y in zip(a, b)),
        "discordant_runs_by_task": discordance,
        "discordance_rate": sum(map(len, discordance.values())) / (len(ids) * len(names)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("original", type=Path)
    parser.add_argument("harbor", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+")
    group.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    try:
        if args.original.samefile(args.harbor):
            parser.error("provide separate original and harbor directories")
        ids = args.ids if args.ids else read_json(args.manifest)
        print(json.dumps(summarize(args.original, args.harbor, ids), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
