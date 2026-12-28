"""Synthetic receipts only. No network, credentials, model or benchmark needed."""

import contextlib
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
import uuid
import unittest
from pathlib import Path
from unittest.mock import patch

import audit_pairs
import run_mini as mini
import inference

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
         {"kwargs": {"tools": ["finish"]}, "timestamp": next(TIMESTAMPS),
          "response": {"model": "test-model-2026-01-01"}})


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"

    def launch(self, agent, *flags, model=MODEL):
        command = ["run_mini.py", "--run", "--output-dir", str(self.root), *flags]
        with patch("sys.argv", command), patch.object(mini, "selected", return_value=[1, 2]), \
                patch.object(mini, "source", return_value=([ROW, ROW], str.__eq__)), \
                patch.object(mini, "run_agent", side_effect=agent), \
                patch.dict(os.environ, LLM_API_KEY="dummy", LLM_BASE_URL="https://host/v1", LLM_MODEL=model):
            mini.main()

    def test_resume_only_failed_infrastructure(self):
        calls = []

        def agent(prompt, image, path):
            path.mkdir()
            calls.append(path.name)
            (path / "openhands.txt").write_text(str(len(calls)))
            if len(calls) == 2:
                raise mini.InfrastructureError("Docker unavailable")
            if len(calls) == 3:
                raise inference.RelayError("Gateway unavailable")
            (path / "exit_code.txt").write_text("124" if len(calls) == 1 else "0")
            (path / "served_model.txt").write_text("test-model-dated")
            return "42", "finished"

        with self.assertRaises(mini.InfrastructureError):
            self.launch(agent)
        first = self.root / f"{KEY}.json"
        snapshot = first.read_bytes()
        self.assertEqual(json.loads(snapshot)["outcome"], "timeout")
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.launch(agent, "--resume", model="openai/another")
        with self.assertRaises(inference.RelayError):
            self.launch(agent, "--resume")
        self.launch(agent, "--resume")
        self.launch(agent, "--resume")
        second = "bbeh-mini-0002"
        self.assertEqual(calls, [KEY, second, second, second])
        self.assertEqual(first.read_bytes(), snapshot)
        receipt = json.loads((self.root / f"{second}.json").read_bytes())
        self.assertEqual(receipt["run_id"], json.loads(snapshot)["run_id"])
        self.assertEqual(receipt["reruns"], 2)
        self.assertEqual(mini.rerun_count(self.root, second, receipt["run_id"]), 2)
        for index in (1, 2):
            log = self.root / "incomplete" / second / str(index) / "openhands.txt"
            self.assertEqual(log.read_text(), str(index + 1))

    def test_unknown_failure_never_allows_retry(self):
        def unknown(prompt, image, path):
            path.mkdir()
            raise ValueError("Unclassified interruption")

        with self.assertRaisesRegex(ValueError, "Unclassified"):
            self.launch(unknown)
        with self.assertRaisesRegex(ValueError, "No verified infrastructure failure"):
            self.launch(unknown, "--resume")

    def test_bad_model_rejected_before_first_task(self):
        for model in ["other/test", "openai/", "openai/white space"]:
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "LLM_MODEL"):
                self.launch(self.fail, model=model)
            self.assertFalse(self.root.exists())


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
                           run_id=str(uuid.uuid4()), outcome="completed", reruns=0,
                           served_model="test-model-2026-01-01", agent_state="finished", timeout_sec=900,
                           prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
        job_id = str(uuid.uuid4())
        save(self.job / "result.json", dict(id=job_id))
        self.trial = dict(id=str(uuid.uuid4()), task_name="google-deepmind/" + KEY, finished_at="t",
                          agent_info=dict(name="openhands", version="OpenHands version: 0.56.0"),
                          config=dict(agent=dict(model_name=MODEL), job_id=job_id), reward_valid=True,
                          verifier_environment_mode="separate", verifier_result=dict(rewards=dict(reward=0)))
        logs(self.orig)
        logs(self.agent)
        (self.orig / "exit_code.txt").write_text("0")
        (self.orig / "served_model.txt").write_text(self.record["served_model"])

    def check(self):
        save(self.raw / f"{KEY}.json", self.record)
        save(self.job / "trial" / "result.json", self.trial)
        with patch.object(mini, "source", return_value=([ROW], str.__eq__)), \
                patch.object(mini, "selected", return_value=[1]):
            return audit_pairs.audit([(self.raw, self.job)], None, MODEL, True)

    def test_first_pair_is_preliminary_and_uses_all_ids(self):
        self.check()
        pair = [(self.raw, self.job)]
        with patch.object(mini, "source", return_value=([ROW] * 46, str.__eq__)), \
                patch.object(mini, "selected", return_value=list(range(1, 47))):
            with self.assertRaisesRegex(ValueError, "Wrong original task set"):
                audit_pairs.audit(pair, None, MODEL, False, first_pair=True)
            with self.assertRaisesRegex(ValueError, "three complete"):
                audit_pairs.audit(pair, None, MODEL, False)
        with patch.object(mini, "source", return_value=([ROW], str.__eq__)), \
                patch.object(mini, "selected", return_value=[1]):
            self.assertEqual(audit_pairs.audit(pair, None, MODEL, False, first_pair=True), 1)

    def test_detect_changed_gateway_model_before_scoring(self):
        save(self.agent / "completions/openai__test-model-1.3.json",
             {"response": {"model": "different-checkpoint"}})
        with self.assertRaisesRegex(ValueError, "changed served model"):
            self.check()

    def test_reruns_match_preserved_attempts(self):
        self.record.update(reruns=1)
        with self.assertRaisesRegex(ValueError, "reruns"):
            self.check()
        save(self.raw / "incomplete" / KEY / "1" / "infrastructure.json",
             dict(run_id=self.record["run_id"], task_id=KEY, reason="RelayError"))
        self.assertEqual(self.check(), 1)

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

    def test_controller_failure_is_an_attempt(self):
        for state in ["error", "stopped", "paused", "running"]:
            with self.subTest(state=state):
                logs(self.orig, state)
                logs(self.agent, state)
                self.record.update(agent_state=state, outcome="agent_error")
                self.assertEqual(self.check(), 1)
        logs(self.orig, None)
        with self.assertRaisesRegex(ValueError, "state"):
            self.check()

    def test_launcher_grades_timeout_on_isolated_network(self):
        root = self.raw / "synthetic"
        calls = []

        def run(cmd, **kwargs):
            calls.append(cmd)
            if "timeout" in cmd:
                logs(root, "running")
                return subprocess.CompletedProcess(cmd, 124)
            return subprocess.CompletedProcess(cmd, 0)

        with patch.dict(os.environ, LLM_API_KEY="private", LLM_BASE_URL="https://host/v1", LLM_MODEL=MODEL), \
                patch.object(inference, "relay", return_value=contextlib.nullcontext()), \
                patch.object(subprocess, "run", side_effect=run), \
                patch.object(subprocess, "check_output", return_value=b'"42"'):
            self.assertEqual(mini.run_agent(PROMPT, "image", root), ("42", "running"))
        self.assertIn("--network=none", calls[0])
        self.assertNotIn("LLM_API_KEY", calls[0])
        self.assertNotIn("private", str(calls))
        self.assertEqual((root / "exit_code.txt").read_text(), "124")

    def test_nonzero_and_timeout_keep_written_answer(self):
        for code, result in [(1, "agent_error"), (124, "timeout")]:
            (self.orig / "exit_code.txt").write_text(str(code))
            self.record.update(outcome=result)
            self.assertEqual(self.check(), 1)

    def test_interrupted_first_request(self):
        for root in [self.orig, self.agent]:
            (root / "completions/openai__test-model-1.2.json").unlink()
        (self.orig / "served_model.txt").unlink()
        save(self.orig / "request.json", dict(model=MODEL, native_tool_calling=True, id=str(uuid.uuid4())))
        (self.orig / "context_limit").touch()
        self.record.update(outcome="context_limit", served_model=None, answer=None, score=0)
        self.trial["exception_info"] = dict(exception_type="ContextWindowExceededError")
        self.assertEqual(self.check(), 1)

    def test_harbor_agent_errors_only_with_valid_reward(self):
        for error in ["NonZeroAgentExitCodeError", "AgentTimeoutError", "ContextLengthExceededError"]:
            self.trial["exception_info"] = dict(exception_type=error)
            self.assertEqual(self.check(), 1)
            with patch.dict(self.trial, reward_valid=False), self.assertRaises(ValueError):
                self.check()
        self.trial["exception_info"] = dict(exception_type="ApiRateLimitError")
        with self.assertRaisesRegex(ValueError, "Unexpected Harbor"):
            self.check()

    def test_independent_run_ids(self):
        self.record["run_id"] = self.trial["config"]["job_id"]
        with self.assertRaisesRegex(ValueError, "Reused run ID"):
            self.check()

    def test_inference_relay(self):
        for url in ["http://host/v1", "https://user:password@host", "https://host?a=b", "https://host/#frag"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                inference.endpoint(url)
        url = inference.endpoint("https://host:443/gateway/v1/")
        body = json.dumps(dict(model="test-model", tools=["finish"])).encode()
        with patch("http.client.HTTPSConnection") as conn, patch.dict(os.environ, LLM_API_KEY="dummy"):
            reply = conn.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = b'{"model":"test-model-2026-01-01"}'
            inference.forward(url, MODEL, body, self.orig)
            conn.assert_called_once_with("host", 443, timeout=900)
            args = conn.return_value.request.call_args.args
            self.assertEqual(args[:3], ("POST", "/gateway/v1/chat/completions", body))
            self.assertEqual(args[3]["Authorization"], "Bearer dummy")
            with self.assertRaises(ValueError):
                inference.forward(url, "openai/other", body, self.orig)
            reply.status = 503
            reply.read.return_value = b'unavailable'
            with self.assertRaises(inference.RelayError):
                inference.forward(url, MODEL, body, self.orig)
            reply.read.return_value = b'{}'
            reply.status = 302
            with self.assertRaises(ValueError):
                inference.forward(url, MODEL, body, self.orig)
            reply.status = 400
            reply.read.return_value = b'{"error":{"code":"context_length_exceeded"}}'
            inference.forward(url, MODEL, body, self.orig)
            self.assertTrue((self.orig / "context_limit").exists())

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
