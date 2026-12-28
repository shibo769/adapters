"""Offline checks for the parity summary using synthetic binary scores."""

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from bbeh.adapter import select
from bbeh.parity import package
from scripts.compare import summarize
from tests.test_score_run import profile


class CompareTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.left, self.right = self.root / "original", self.root / "harbor"
        self.left.mkdir()
        self.right.mkdir()
        self.ids = list(select("parity"))
        self.write_runs(self.left, [0, 23, 46])
        self.write_runs(self.right, [23, 23, 46])

    def write_runs(self, directory, counts):
        for n, count in enumerate(counts, start=1):
            scores = {key: int(i < count) for i, key in enumerate(self.ids)}
            identity = profile(directory.name)
            identity["driver_revision"] = "b9b9bff" if directory == self.left else "0.28.0"
            run = package(identity, scores, str(uuid4()))
            (directory / f"{n}.json").write_text(json.dumps(run), encoding="utf-8")

    def test_manifest_cli_and_paired_statistics(self):
        manifest = self.root / "ids.json"
        manifest.write_text(json.dumps(self.ids), encoding="utf-8")
        script = Path(__file__).resolve().parents[1] / "scripts" / "compare.py"
        output = subprocess.check_output(
            [sys.executable, script, self.left, self.right, "--manifest", manifest], text=True
        )
        result = json.loads(output)
        self.assertEqual(result, summarize(self.left, self.right, self.ids))
        self.assertEqual(result["tasks_per_run"], 46)
        self.assertEqual(result["run_order"], ["1.json", "2.json", "3.json"])
        self.assertEqual(result["original_runs"], [0, 0.5, 1])
        self.assertEqual(result["harbor_runs"], [0.5, 0.5, 1])
        self.assertEqual(result["original"]["mean"], 0.5)
        self.assertAlmostEqual(result["original"]["sample_sem"], math.sqrt(1 / 12))
        self.assertAlmostEqual(result["harbor"]["sample_sem"], 1 / 6)
        self.assertAlmostEqual(result["paired_run_mse"], 1 / 12)
        self.assertAlmostEqual(result["discordance_rate"], 1 / 6)
        self.assertEqual(result["discordant_runs_by_task"][self.ids[0]], ["1.json"])
        self.assertEqual(result["discordant_runs_by_task"][self.ids[-1]], [])

    def test_renamed_copies_or_repeated_ids_are_not_repetitions(self):
        for directory in (self.left, self.right):
            first = directory / "1.json"
            second = directory / "2.json"
            saved = second.read_bytes()
            for copied in (True, False):
                duplicate = json.loads(first.read_bytes())
                if not copied:
                    duplicate["scores"] = dict.fromkeys(self.ids, 1)
                second.write_text(json.dumps(duplicate), encoding="utf-8")
                with self.subTest(side=directory.name, copied=copied), patch(
                    "scripts.compare.mean", side_effect=AssertionError("premature summary")
                ), self.assertRaisesRegex(ValueError, "Duplicate .* run_id"):
                    summarize(self.left, self.right, self.ids)
                second.write_bytes(saved)

    def test_run_id_cannot_be_reused_across_sides(self):
        path = self.right / "3.json"
        run = json.loads(path.read_bytes())
        run["manifest"]["run_id"] = json.loads((self.left / "1.json").read_bytes())["manifest"]["run_id"]
        path.write_text(json.dumps(run), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate run_id across"):
            summarize(self.left, self.right, self.ids)

    def test_distinct_executions_can_have_identical_scores(self):
        for directory in (self.left, self.right):
            self.write_runs(directory, [23] * 3)
        path = self.left / "2.json"
        run = json.loads(path.read_bytes())
        run["manifest"]["reruns"] = 2
        path.write_text(json.dumps(run), encoding="utf-8")
        result = summarize(self.left, self.right, self.ids)
        self.assertEqual(result["original"]["sample_sem"], 0)
        self.assertEqual(result["harbor"]["sample_sem"], 0)
        self.assertEqual(result["executions"]["original"]["2.json"], {
            "run_id": run["manifest"]["run_id"], "attempted": 48, "scored": 46, "reruns": 2,
        })

    def test_overlap_includes_ties(self):
        self.write_runs(self.left, [0, 1, 2])
        self.write_runs(self.right, [2, 3, 4])
        self.assertTrue(summarize(self.left, self.right, self.ids)["ranges_overlap"])
        self.write_runs(self.right, [3, 4, 5])
        self.assertFalse(summarize(self.left, self.right, self.ids)["ranges_overlap"])

    def test_missing_or_unpaired_run(self):
        (self.right / "1.json").rename(self.right / "4.json")
        with self.assertRaisesRegex(ValueError, "identical filenames"):
            summarize(self.left, self.right, self.ids)
        (self.right / "4.json").unlink()
        with self.assertRaisesRegex(ValueError, "three JSON files"):
            summarize(self.left, self.right, self.ids)

    def test_bad_manifest_or_incomplete_run(self):
        for ids in ([], ["bad"], [None], self.ids * 2, self.ids[:-1], ["bbeh-mini-0001"] + self.ids[1:]):
            with self.subTest(count=len(ids)), self.assertRaises(ValueError):
                summarize(self.left, self.right, ids)

    def test_duplicate_keys_and_invalid_scores(self):
        path = self.right / "1.json"
        path.write_text('{"bbeh-mini-0010":0,"bbeh-mini-0010":1}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            summarize(self.left, self.right, self.ids)
        scores = dict.fromkeys(self.ids, 1)
        for value in (True, None, 0.5, "1", -1, 2):
            scores[self.ids[0]] = value
            path.write_text(json.dumps(package(profile("harbor"), scores, str(uuid4()))), encoding="utf-8")
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "nonbinary"):
                summarize(self.left, self.right, self.ids)

    def test_mixed_model_rejected_before_statistics(self):
        path = self.right / "2.json"
        run = json.loads(path.read_bytes())
        run["manifest"]["model"] = "openai/different-checkpoint"
        path.write_text(json.dumps(run), encoding="utf-8")
        with patch("scripts.compare.mean", side_effect=AssertionError("premature summary")):
            with self.assertRaisesRegex(ValueError, "model"):
                summarize(self.left, self.right, self.ids)

    def test_entire_harbor_side_must_match_original(self):
        for key, value in (("model", "other/test"), ("served_model", "test-2026-02-01"),
                           ("agent_version", "0.55.0"),
                           ("temperature", 0.5), ("max_iterations", 12),
                           ("max_output_tokens", 32), ("endpoint", "provider2"),
                           ("system_prompt_sha256", "c" * 64), ("tools_sha256", "d" * 64)):
            self.write_runs(self.right, [23, 23, 46])
            for path in self.right.glob("*.json"):
                run = json.loads(path.read_bytes())
                manifest = run["manifest"]
                target = manifest if key in manifest else manifest["settings"]
                target[key] = value
                path.write_text(json.dumps(run), encoding="utf-8")
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(self.left, self.right, self.ids)

    def test_missing_metadata_wrong_selection_or_driver_drift(self):
        path = self.left / "3.json"
        run = json.loads(path.read_bytes())
        for change in ({"run_id": None}, {"run_id": ""}, {"run_id": True},
                       {"run_id": run["manifest"]["run_id"].upper()}, {"reruns": -1},
                       {"driver_revision": "other123"}, {"driver_revision": ""}, {"served_model": "unknown"},
                       {"task_ids": self.ids[:-1]}, {"side": "harbor"},
                       {"dataset_revision": "wrong"}, {"settings": {}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bad = {**run, "manifest": {**run["manifest"], **change}}
                path.write_text(json.dumps(bad), encoding="utf-8")
                summarize(self.left, self.right, self.ids)
        path.write_text(json.dumps(run["scores"]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest"):
            summarize(self.left, self.right, self.ids)
