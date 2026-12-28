"""Check conversion of synthetic trial receipts. No model calls."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from bbeh.adapter import REVISION, fetch, instruction, select
from scripts.score_run import harbor_scores, original_scores


def profile(side):
    return {
        "side": side,
        "driver_revision": "abc1234",
        "model": "openai/test",
        "served_model": "test-2026-01-01",
        "agent": "openhands",
        "agent_version": "0.56.0",
        "settings": {
            "endpoint": "vendor-v1",
            "temperature": 0.0,
            "top_p": 1.0,
            "max_output_tokens": 4096,
            "max_iterations": 100,
            "timeout_sec": 900,
            "native_tool_calling": True,
            "system_prompt_sha256": "a" * 64,
            "tools_sha256": "b" * 64,
            "working_dir": "/workspace",
            "reasoning_effort": None,
        },
    }


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.subset = select("parity")
        self.run_id = str(uuid4())

    def assert_run(self, run, side, score):
        self.assertEqual(run["scores"], dict.fromkeys(self.subset, score))
        self.assertEqual(
            run["manifest"],
            {**profile(side), "dataset_revision": REVISION, "task_ids": sorted(self.subset),
             "run_id": self.run_id, "reruns": 0},
        )

    def harbor_job(self):
        result = {"id": self.run_id, "finished_at": "2026-01-01T00:00:00Z",
                  "n_total_trials": len(self.subset), "stats": {"n_retries": 0}}
        (self.root / "result.json").write_text(json.dumps(result), encoding="utf-8")
        for key in self.subset:
            trial = {
                "id": str(uuid4()),
                "task_name": f"google-deepmind/{key}",
                "finished_at": "2026-01-01T00:00:00Z",
                "exception_info": None,
                "reward_valid": True,
                "verifier_environment_mode": "separate",
                "agent_info": {
                    "name": "openhands",
                    "version": "0.56.0",
                    "model_info": {"provider": "openai", "name": "test"},
                },
                "config": {
                    "job_id": self.run_id,
                    "agent": {"name": "openhands", "model_name": "openai/test", "kwargs": {}},
                    "timeout_multiplier": 1,
                },
                "verifier_result": {"rewards": {"reward": 0.0}},
            }
            path = self.root / key / "result.json"
            path.parent.mkdir()
            path.write_text(json.dumps(trial), encoding="utf-8")
        return path, trial

    def test_harbor_records(self):
        path, trial = self.harbor_job()
        self.assert_run(harbor_scores(self.root, profile("harbor")), "harbor", 0)
        info = trial["agent_info"]
        for change in (
            {"exception_info": {"message": "error"}},
            {"exception_info": {"exception_type": "AgentSetupTimeoutError"}},
            {"exception_info": {"exception_type": "ApiRateLimitError"}},
            {"exception_info": {"exception_type": "VerifierTimeoutError"}},
            {"exception_info": {"exception_type": "AgentTimeoutError"}, "reward_valid": False},
            {"id": None},
            {"id": "bad-id"},
            {"finished_at": None},
            {"reward_valid": False},
            {"verifier_environment_mode": "shared"},
            {"agent_info": {**info, "name": "oracle"}},
            {"agent_info": {**info, "name": "other"}},
            {"agent_info": {**info, "version": "0.55.0"}},
            {"agent_info": {**info, "model_info": {"provider": "other", "name": "test"}}},
            {"agent_info": {**info, "version": None}},
            {"agent_info": {**info, "model_info": {"provider": "openai", "name": "other"}}},
            {"task_name": "google-deepmind/bbeh-mini-0003"},
            {"verifier_result": {"rewards": {"reward": True}}},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text(json.dumps({**trial, **change}), encoding="utf-8")
                harbor_scores(self.root, profile("harbor"))
        path.unlink()
        with self.assertRaises(ValueError):
            harbor_scores(self.root, profile("harbor"))

    def test_harbor_counts_valid_agent_failures_and_keeps_the_grade(self):
        path, trial = self.harbor_job()
        for error in ("AgentTimeoutError", "ContextWindowExceededError", "NonZeroAgentExitCodeError"):
            for reward in (0, 1):
                with self.subTest(error=error, reward=reward):
                    trial["exception_info"] = {"exception_type": error}
                    trial["verifier_result"]["rewards"]["reward"] = reward
                    path.write_text(json.dumps(trial), encoding="utf-8")
                    run = harbor_scores(self.root, profile("harbor"))
                    self.assertEqual(len(run["scores"]), 46)
                    self.assertEqual(run["scores"][path.parent.name], reward)

    def test_harbor_checks_gateway_response_model_when_available(self):
        path, _ = self.harbor_job()
        logs = path.parent / "agent" / "completions"
        logs.mkdir(parents=True)
        first = {"response": {"model": "test-2026-01-01"}}
        (logs / "first.json").write_text(json.dumps(first), encoding="utf-8")
        self.assert_run(harbor_scores(self.root, profile("harbor")), "harbor", 0)
        second = {"response": {"model": "test-2026-02-01"}}
        (logs / "second.json").write_text(json.dumps(second), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "served_model"):
            harbor_scores(self.root, profile("harbor"))

    def test_harbor_uses_job_and_trial_receipts(self):
        path, trial = self.harbor_job()
        job = self.root / "result.json"
        result = json.loads(job.read_bytes())
        result["stats"]["n_retries"] = 2
        job.write_text(json.dumps(result), encoding="utf-8")
        run = harbor_scores(self.root, profile("harbor"))
        self.assertEqual(run["manifest"]["reruns"], 2)
        self.assertEqual(run["manifest"]["run_id"], self.run_id)
        with self.assertRaises(ValueError):
            harbor_scores(self.root, {**profile("harbor"), "run_id": str(uuid4())})
        for change in ({"id": str(uuid4())}, {"id": None}, {"finished_at": None},
                       {"n_total_trials": 45}, {"stats": {"n_retries": -1}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                job.write_text(json.dumps({**result, **change}), encoding="utf-8")
                harbor_scores(self.root, profile("harbor"))
        job.write_text(json.dumps(result), encoding="utf-8")
        other = self.root / next(iter(self.subset)) / "result.json"
        trial["id"] = json.loads(other.read_bytes())["id"]
        path.write_text(json.dumps(trial), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate Harbor trial ID"):
            harbor_scores(self.root, profile("harbor"))

    def test_harbor_checks_effective_settings_for_each_trial(self):
        path, trial = self.harbor_job()
        config = trial["config"]
        agent = config["agent"]
        # OpenHands can print an install warning before the version line.
        info = {**trial["agent_info"], "version": "warning\nOpenHands version: 0.56.0\n"}
        explicit = {**agent, "override_timeout_sec": 900, "kwargs": {"temperature": 0, "max_tokens": 4096}}
        matching = {**trial, "agent_info": info, "config": {**config, "agent": explicit}}
        path.write_text(json.dumps(matching), encoding="utf-8")
        self.assert_run(harbor_scores(self.root, profile("harbor")), "harbor", 0)
        for override in (
            {"agent": {**agent, "model_name": "openai/other"}},
            {"agent": {**agent, "model_name": None}},
            {"agent": {**agent, "name": "other"}},
            {"agent": {**agent, "override_timeout_sec": 300}},
            {"agent": {**agent, "max_timeout_sec": 800}},
            {"job_id": str(uuid4())},
            {"job_id": None},
            {"source_trial": {"action": "regrade"}},
            {"agent_timeout_multiplier": 2},
            {"timeout_multiplier": 2},
            {"agent": {**agent, "kwargs": []}},
            {"agent": {**agent, "kwargs": {"temperature": 0.8}}},
            {"agent": {**agent, "kwargs": {"temperature": False}}},
            {"agent": {**agent, "kwargs": {"max_tokens": 2048}}},
            {"agent": {**agent, "kwargs": {"max_iterations": 10}}},
            {"agent": {**agent, "kwargs": {"disable_tool_calls": True}}},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                changed = {**trial, "config": {**config, **override}}
                path.write_text(json.dumps(changed), encoding="utf-8")
                harbor_scores(self.root, profile("harbor"))

    def test_harbor_consistent_job_cannot_be_relabeled(self):
        self.harbor_job()
        for override in ({"side": "original"}, {"model": "openai/other"}, {"agent_version": "0.57.0"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                harbor_scores(self.root, {**profile("harbor"), **override})

    def original_job(self, examples):
        for key, (index, _) in self.subset.items():
            path = self.root / f"{key}.json"
            row = examples[index - 1]
            prompt = instruction(row["input"]).lstrip("\n")
            record = {
                "run_id": self.run_id,
                "outcome": "completed",
                "served_model": "test-2026-01-01",
                "reruns": 0,
                "task_id": key,
                "completed": True,
                "answer": row["target"],
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "model": "openai/test",
                "agent": "openhands",
                "version": "0.56.0",
                "timeout_sec": 900,
                "native_tool_calling": True,
            }
            path.write_text(json.dumps(record), encoding="utf-8")
        return path, record

    def test_original_attempts_and_identity_without_downloads(self):
        rows = [{"input": "\nQuestion?", "target": "(A)"}] * 460
        sources = {
            "bbeh/mini/data.json": json.dumps({"examples": rows}).encode(),
            "bbeh/evaluate.py": b"def evaluate_correctness(answer, ref): return answer == ref",
        }
        path, record = self.original_job(rows)
        with patch("scripts.score_run.fetch", side_effect=lambda name, _: sources[name]):
            for outcome in ("timeout", "context_limit", "agent_error"):
                for answer in (None, "(A)"):
                    with self.subTest(outcome=outcome, answer=answer):
                        updated = {**record, "outcome": outcome, "answer": answer, "reruns": 2,
                                   "served_model": None if answer is None else record["served_model"]}
                        path.write_text(json.dumps(updated), encoding="utf-8")
                        run = original_scores(self.root, self.root, profile("original"))
                        self.assertEqual(run["manifest"]["run_id"], self.run_id)
                        self.assertEqual(run["manifest"]["reruns"], 2)
                        self.assertEqual(len(run["scores"]), 46)
                        self.assertEqual(run["scores"][record["task_id"]], int(answer is not None))
            for change in ({"run_id": None}, {"run_id": str(uuid4())}, {"outcome": "infra_error"},
                           {"outcome": "timeout", "served_model": "other"}, {"served_model": None},
                           {"outcome": None}, {"reruns": False}, {"reruns": -1}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    path.write_text(json.dumps({**record, **change}), encoding="utf-8")
                    original_scores(self.root, self.root, profile("original"))

    @unittest.skipUnless(os.getenv("BBEH_SOURCE_DIR"), "Set BBEH_SOURCE_DIR to the pinned upstream root")
    def test_original_records(self):
        source = Path(os.environ["BBEH_SOURCE_DIR"])
        examples = json.loads(fetch("bbeh/mini/data.json", source))["examples"]
        path, record = self.original_job(examples)
        key = record["task_id"]
        self.assert_run(original_scores(self.root, source, profile("original")), "original", 1)
        path.write_text(json.dumps({**record, "answer": None}), encoding="utf-8")
        self.assertEqual(original_scores(self.root, source, profile("original"))["scores"][key], 0)
        for change in (
            {"completed": False},
            {"answer": 1},
            {"task_id": "bbeh-mini-0003"},
            {"prompt_sha256": "f" * 64},
            {"model": "openai/other"},
            {"agent": "other"},
            {"version": "0.55.0"},
            {"timeout_sec": 600},
            {"temperature": 0.8},
            {"native_tool_calling": False},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text(json.dumps({**record, **change}), encoding="utf-8")
                original_scores(self.root, source, profile("original"))
        path.unlink()
        with self.assertRaises(ValueError):
            original_scores(self.root, source, profile("original"))
