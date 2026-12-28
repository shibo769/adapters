"""Shared receipt and cohort checks for the two OpenHands launchers."""

import json
import math
import re
from pathlib import Path
from uuid import UUID

from bbeh.adapter import REVISION, select


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def read_json(path: Path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _label(value):
    return isinstance(value, str) and value.strip() == value and value.lower() not in (
        "", "unknown", "default", "latest", "main", "null",
    )


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_profile(profile, side):
    """Only allow public experiment settings. Do not forward environment or API keys."""
    fields = {"side", "driver_revision", "model", "served_model", "agent", "agent_version", "settings"}
    if not isinstance(profile, dict) or profile.keys() != fields or profile["side"] != side:
        raise ValueError(f"Expected a complete {side} run profile")
    if not all(_label(profile[k]) for k in ("model", "agent_version", "driver_revision")):
        raise ValueError("Missing model or unpinned agent/driver revision")
    if not _label(profile["served_model"]) or not re.fullmatch(r"\S+", profile["served_model"]):
        raise ValueError("Missing resolved gateway model")
    if not re.fullmatch(r"[^/\s]+/\S+", profile["model"]) or profile["agent"] != "openhands":
        raise ValueError("Expected a provider-qualified model and the OpenHands agent")
    cfg = profile["settings"]
    required = {
        "endpoint", "temperature", "top_p", "max_output_tokens", "max_iterations",
        "timeout_sec", "native_tool_calling", "system_prompt_sha256", "tools_sha256",
        "working_dir", "reasoning_effort",
    }
    if not isinstance(cfg, dict) or cfg.keys() != required:
        raise ValueError("Missing or unexpected run settings")
    if (not _label(cfg["endpoint"]) or not re.fullmatch(r"[A-Za-z0-9._-]+", cfg["endpoint"])
            or any(not isinstance(cfg[k], str) or not re.fullmatch("[0-9a-f]{64}", cfg[k])
                   for k in ("system_prompt_sha256", "tools_sha256"))
            or (cfg["reasoning_effort"] is not None and not _label(cfg["reasoning_effort"]))
            or any(type(cfg[k]) is not int or cfg[k] <= 0 for k in ("max_output_tokens", "max_iterations"))
            or not _number(cfg["temperature"]) or cfg["temperature"] < 0
            or not _number(cfg["top_p"]) or not 0 < cfg["top_p"] <= 1
            or cfg["timeout_sec"] != 900 or cfg["working_dir"] != "/workspace"
            or cfg["native_tool_calling"] is not True):
        raise ValueError("Invalid settings for the BBEH Mini protocol")


def execution_id(value):
    """Require the canonical UUID4 emitted by the original launcher or Harbor."""
    if not isinstance(value, str) or not value:
        raise ValueError("Missing execution UUID")
    parsed = UUID(value)
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError("Expected a canonical execution UUID4")
    return value


def rerun_count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer rerun count")
    return value


def package(profile, scores, run_id, reruns=0):
    ids = sorted(select("parity"))
    if set(scores) != set(ids):
        raise ValueError("Expected all 46 BBEH Mini parity tasks")
    manifest = {
        **profile, "dataset_revision": REVISION, "task_ids": ids,
        "run_id": execution_id(run_id), "reruns": rerun_count(reruns),
    }
    return {"manifest": manifest, "scores": scores}


def check_manifest(manifest, side, ids):
    if not isinstance(manifest, dict):
        raise ValueError("Missing run manifest")
    profile = manifest.copy()
    if profile.pop("dataset_revision", None) != REVISION or profile.pop("task_ids", None) != sorted(ids):
        raise ValueError("Run manifest does not match the expected dataset and task selection")
    run_id = execution_id(profile.pop("run_id", None))
    reruns = rerun_count(profile.pop("reruns", None))
    validate_profile(profile, side)
    return profile, run_id, reruns


def require_match(actual, expected, field):
    # In Python, True == 1. A Boolean is not a numeric sampling parameter.
    if actual != expected or (type(actual) is bool) != (type(expected) is bool):
        raise ValueError(f"Run profile mismatch: {field}")


def check_harbor(trial, profile):
    info = trial["agent_info"]
    if not isinstance(info, dict) or not isinstance(info.get("version"), str) or not info["version"].strip():
        raise ValueError("Empty Harbor agent version")
    version = info["version"].strip().splitlines()
    require_match(info.get("name"), profile["agent"], "agent")
    require_match(version[-1].removeprefix("OpenHands version: "), profile["agent_version"], "version")
    provider, name = profile["model"].split("/", 1)
    model = info.get("model_info")
    if not isinstance(model, dict):
        raise ValueError("Missing Harbor model identity")
    require_match(model.get("provider"), provider, "model provider")
    if model.get("name") not in (name, profile["model"]):
        raise ValueError("Run profile mismatch: Harbor model")
    config = trial["config"]
    if config.get("source_trial") is not None:
        raise ValueError("A Harbor regrade is not an independent execution")
    agent = config["agent"]
    require_match(agent["model_name"], profile["model"], "configured model")
    if agent.get("name") is not None:
        require_match(agent["name"], profile["agent"], "configured agent")
    kw = agent.get("kwargs", {})
    cfg = profile["settings"]
    if not isinstance(kw, dict) or kw.get("disable_tool_calls", False) is not False:
        raise ValueError("Invalid agent kwargs or disabled native tools")
    for key in cfg:
        if kw.get(key) is not None:
            require_match(kw[key], cfg[key], key)
    if kw.get("max_tokens") is not None:
        require_match(kw["max_tokens"], cfg["max_output_tokens"], "max_tokens")
    if kw.get("version") is not None:
        require_match(kw["version"], profile["agent_version"], "agent version")
    if any(kw.get(k) is not None for k in (
        "git_version", "model_info", "max_budget_per_task", "system_prompt", "tools", "model",
    )):
        raise ValueError("Unsupported Harbor overrides")
    multiplier = config.get("agent_timeout_multiplier")
    require_match(config.get("timeout_multiplier", 1) if multiplier is None else multiplier, 1, "timeout multiplier")
    if agent.get("override_timeout_sec") is not None:
        require_match(agent["override_timeout_sec"], cfg["timeout_sec"], "agent timeout")
    cap = agent.get("max_timeout_sec")
    if cap is not None and (not _number(cap) or cap < cfg["timeout_sec"]):
        raise ValueError("Harbor caps the effective timeout below 900 seconds")
