"""Offline selection tests plus an opt-in end-to-end check with real upstream data."""

import hashlib
import json
import os
import runpy
import sys
import tempfile
import tomllib
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from bbeh.adapter import BBEHAdapter, fetch, instruction, select


class SelectionTests(unittest.TestCase):
    def test_strata(self):
        mini = select("mini")
        parity = select("parity")
        self.assertEqual(len(mini), 460)
        self.assertEqual(len(parity), 46)
        self.assertLessEqual(parity.items(), mini.items())
        self.assertEqual(Counter(f for i, f in parity.values()), {f: 2 for i, f in mini.values()})
        self.assertEqual(list(parity)[:3], ["bbeh-mini-0003", "bbeh-mini-0058", "bbeh-mini-0060"])
        self.assertTrue({"bbeh-mini-0015", "bbeh-mini-0259"}.isdisjoint(parity))

    def test_selection(self):
        ids = ["bbeh-mini-0040", "bbeh-mini-0001"]
        self.assertEqual(list(select("mini", ids, 1)), ids[:1])
        for inputs in (["../other"], [ids[0], ids[0]], ["bbeh-mini-0000"], []):
            with self.assertRaises(ValueError):
                select("mini", inputs)
        with self.assertRaises(ValueError):
            select("parity", ids)
        with self.assertRaises(ValueError):
            select("mini", limit=0)

    def test_published_prompt(self):
        # One paragraph from the BBEH paper, Appendix C, followed by our file contract.
        question = "\nWhat is the answer?\n"
        rendered = instruction(question)
        self.assertTrue(rendered.startswith(question + "\n\n"))
        suffix, contract = rendered[len(question) + 2:].split("\n\n")
        self.assertEqual(
            hashlib.sha256(suffix.encode()).hexdigest(),
            "fe994abad29dd035835ba6eab727f695959b50cfc78fa985c8c28de14bf14a93",
        )
        self.assertEqual(contract, "Write your final answer to `/workspace/answer.txt` as UTF-8 text.\n")

    def test_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "LICENSE").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch("LICENSE", Path(tmp))


@unittest.skipUnless(os.getenv("BBEH_SOURCE_DIR"), "Set BBEH_SOURCE_DIR to the pinned upstream root")
class UpstreamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = Path(os.environ["BBEH_SOURCE_DIR"])
        self.adapter = BBEHAdapter(self.root, self.source)

    def test_all_examples(self):
        rows = json.loads(fetch("bbeh/mini/data.json", self.source))["examples"]
        raw_scorer = fetch("bbeh/evaluate.py", self.source)
        ids = self.adapter.run()
        self.assertEqual(len(ids), 460)
        tests = self.root / ids[0] / "tests"
        with patch.dict(sys.modules), patch.object(sys, "path", [str(tests), *sys.path]):
            sys.modules.pop("evaluate", None)
            grade = runpy.run_path(str(tests / "grade.py"))["grade"]
        missing = self.root / "missing"
        bad = self.root / "bad"
        bad.write_bytes(b"\xff")
        wrong = self.root / "wrong"
        wrong.write_text("definitely_wrong_bbeh_answer", encoding="utf-8")
        for i, (name, row) in enumerate(zip(ids, rows, strict=True), 1):
            with self.subTest(task=name):
                task = self.root / name
                self.assertEqual(name, f"bbeh-mini-{i:04d}")
                self.assertEqual((task / "tests/evaluate.py").read_bytes(), raw_scorer)
                config = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
                self.assertEqual(config["task"]["name"], f"google-deepmind/{name}")
                self.assertEqual(config["artifacts"], ["/workspace/answer.txt"])
                self.assertEqual(config["verifier"]["environment_mode"], "separate")
                self.assertEqual([p.name for p in (task / "environment").iterdir()], ["Dockerfile"])
                self.assertEqual(config["agent"]["network_mode"], "no-network")
                self.assertEqual(config["verifier"]["environment"]["network_mode"], "no-network")
                self.assertEqual((task / "instruction.md").read_bytes(), instruction(row["input"]).encode())
                target = task / "tests/target.txt"
                solution = task / "solution/target.txt"
                self.assertEqual(target.read_bytes(), row["target"].encode())
                self.assertEqual(solution.read_bytes(), target.read_bytes())
                self.assertEqual(grade(solution, target), 1)
                if i == 143:
                    answer = self.root / "answer.txt"
                    answer.write_text("The answer is: (A)", encoding="utf-8")
                    self.assertEqual(grade(answer, target), 1)
                    answer.write_text("The answer is: (A) 1 and 8", encoding="utf-8")
                    self.assertEqual(grade(answer, target), 0)
                for response in (missing, wrong, bad):
                    self.assertEqual(grade(response, target), 0)

    def test_regeneration(self):
        name, = self.adapter.run(limit=1)
        task = self.root / name
        with self.assertRaises(FileExistsError):
            self.adapter.run(limit=1)
        (task / "instruction.md").write_bytes(b"edited")
        self.adapter.run(limit=1, overwrite=True)
        self.assertNotEqual((task / "instruction.md").read_bytes(), b"edited")
        (task / "notes").write_bytes(b"mine")
        with self.assertRaises(ValueError):
            self.adapter.run(limit=1, overwrite=True)
        self.assertEqual((task / "notes").read_bytes(), b"mine")

