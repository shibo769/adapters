"""Synthetic receipts only. No network, credentials, model or benchmark needed."""

import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import audit_pairs
import run_mini as mini

MODEL = "openai/test-model"
ROW = {"input": "\nCheck 'π'\n", "target": "42"}
PROMPT = mini.prompt(ROW)
KEY = "bbeh-mini-0001"
TIMESTAMPS = itertools.count(1)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def logs(root, state="finished", prompt=PROMPT):
    events = root / "sessions" / "s1" / "events"
    save(events / "0.json", {"action": "system", "args": {"openhands_version": mini.VERSION}})
    save(events / "1.json", {"action": "message", "source": "user", "args": {"content": prompt}})
    for i, value in [(2, "running"), (10, state)]:
        save(events / f"{i}.json", {"source": "environment", "observation": "agent_state_changed",
                                     "extras": {"agent_state": value}})
    save(root / "completions" / "openai__test-model-1.2.json",
         {"kwargs": {"tools": ["finish"]}, "timestamp": next(TIMESTAMPS)})


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name) / "raw"
        self.job = Path(temp.name) / "job"
        self.orig = self.raw / "logs" / KEY
        self.agent = self.job / "trial" / "agent"
        self.record = dict(completed=True, task_id=KEY, agent="openhands", version=mini.VERSION,
                           model=MODEL, score=1, answer="42", native_tool_calling=True,
                           agent_state="finished", timeout_sec=900,
                           prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
        self.trial = dict(id="1", task_name="google-deepmind/" + KEY, finished_at="t",
                          agent_info=dict(name="openhands", version="OpenHands version: 0.56.0"),
                          config=dict(agent=dict(model_name=MODEL)), reward_valid=True,
                          verifier_environment_mode="separate", verifier_result=dict(rewards=dict(reward=0)))
        logs(self.orig)
        logs(self.agent)

    def check(self):
        save(self.raw / f"{KEY}.json", self.record)
        save(self.job / "trial" / "result.json", self.trial)
        with patch.object(mini, "source", return_value=([ROW], str.__eq__)), \
                patch.object(mini, "selected", return_value=[1]):
            return audit_pairs.audit([(self.raw, self.job)], None, MODEL, True)

    def test_valid_disagreement(self):
        self.assertEqual(self.check(), 1)

    def test_version_output_with_dependency_warning(self):
        self.trial["agent_info"]["version"] = "warning\nOpenHands version: 0.56.0"
        self.assertEqual(self.check(), 1)
        self.trial["agent_info"]["version"] += "1"
        with self.assertRaisesRegex(ValueError, "version"):
            self.check()

    def test_refusal_without_answer_counts_as_zero(self):
        logs(self.orig, "rejected")
        self.record.update(agent_state="rejected", answer=None, score=0)
        self.assertEqual(self.check(), 1)

    def test_controller_failure_on_either_side(self):
        for root in [self.orig, self.agent]:
            for state in ["error", "stopped", "paused", "running", None]:
                with self.subTest(side=root.name, state=state), self.assertRaisesRegex(ValueError, "state"):
                    logs(root, state)
                    self.check()
            logs(root)

    def test_exact_prompt(self):
        logs(self.agent, prompt=PROMPT.rstrip())
        with self.assertRaisesRegex(ValueError, "prompt"):
            self.check()

    def test_emulated_tool_calls(self):
        save(self.orig / "completions" / "openai__test-model-1.2.json",
             {"kwargs": {"tools": ["finish"]}, "fncall_messages": []})
        with self.assertRaisesRegex(ValueError, "native"):
            self.check()

    def test_original_identity_and_grade(self):
        for field, value in [("task_id", "other"), ("answer", "41"), ("score", True),
                             ("model", "other"), ("timeout_sec", 10), ("completed", False)]:
            with self.subTest(field=field), patch.dict(self.record, {field: value}), \
                    self.assertRaises(ValueError):
                self.check()

    def test_mismatched_harbor_config(self):
        for value in [dict(model_name="other"), dict(override_timeout_sec=10),
                      dict(kwargs={"temperature": "1"}), dict(kwargs={"disable_tool_calls": True})]:
            with self.subTest(value=value), patch.dict(self.trial["config"]["agent"], value), \
                    self.assertRaises(ValueError):
                self.check()

    def test_duplicate_trial(self):
        save(self.job / "other" / "result.json", self.trial)
        logs(self.job / "other" / "agent")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.check()

    def test_repeated_directories(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            audit_pairs.audit([(self.raw, self.job)] * 3, None, MODEL, False)

    def test_copied_receipt(self):
        file = Path("completions") / "openai__test-model-1.2.json"
        (self.agent / file).write_bytes((self.orig / file).read_bytes())
        with self.assertRaisesRegex(ValueError, "Reused completion"):
            self.check()


if __name__ == "__main__":
    unittest.main()
