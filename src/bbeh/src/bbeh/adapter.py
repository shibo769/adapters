"""Convert one pinned release of BIG-Bench Extra Hard Mini to Harbor."""

import hashlib
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path

REVISION = "80d12ca916b7158f22293fcf3144f4d3d854d4be"
BASE = f"https://raw.githubusercontent.com/google-deepmind/bbeh/{REVISION}"
HASHES = {
    "bbeh/mini/data.json": "14e77b3d6be68faa008d268abf53b1f8d2420ffdd762504a304dafc3f8d43026",
    "bbeh/evaluate.py": "4b4f06e5babb015de2ba639bae995a5526182ffb5b5890af54dfcf038580eb34",
    "LICENSE": "ed714919b09bcaee887dfed4bca3972041cac53453c3089f57a367e05a50704d",
    "README.md": "86d16ad213c64a4777a5368ae1a76664d1152b9316c04dede597b8e8cbedf56c",
}
ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "task-template"


def fetch(path: str, source_dir: Path | None) -> bytes:
    if source_dir is not None:
        data = (source_dir / path).read_bytes()
    else:
        with urllib.request.urlopen(f"{BASE}/{path}", timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != HASHES[path]:
        raise ValueError(f"SHA-256 mismatch for {path}. Use {REVISION} with original line endings.")
    return data


def select(split: str, task_ids: list[str] | None = None, limit: int | None = None):
    groups = json.loads((ROOT / "strata.json").read_text(encoding="utf-8"))
    rows = sorted(i for group in groups.values() for i in group)
    if len(groups) != 23 or any(len(g) != 20 for g in groups.values()) or rows != list(range(1, 461)):
        raise ValueError("Invalid partition of the 460 Mini examples")
    if split not in {"mini", "parity"}:
        raise ValueError(f"Unknown split: {split}")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    selected = {}
    for family, indices in groups.items():
        if split == "parity":
            # Deterministic within-family sampling without looking at the answers.
            indices = sorted(indices, key=lambda i: hashlib.sha256(f"bbeh-mini-v1:{i}".encode()).digest())[:2]
        for i in indices:
            selected[f"bbeh-mini-{i:04d}"] = (i, family)
    ids = sorted(selected) if task_ids is None else task_ids
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Supply distinct task IDs")
    if unknown := set(ids) - selected.keys():
        raise ValueError(f"Unknown task IDs in {split}: {sorted(unknown)}")
    return {key: selected[key] for key in ids[:limit]}


def _template(path: str) -> str:
    return (TEMPLATE / path).read_text(encoding="utf-8")


def instruction(question: str) -> str:
    """Preserve the raw question and append BBEH Appendix C and the artifact contract."""
    return _template("instruction.md").replace("{input}", question)


def _rename(source: Path, target: Path) -> None:
    # On Windows a scanner may briefly hold a newly written file open.
    for attempt in range(6):
        try:
            source.rename(target)
            return
        except PermissionError as exc:
            if os.name != "nt" or exc.winerror not in (5, 32) or attempt == 5:
                raise
            time.sleep(0.05 * 2**attempt)


class BBEHAdapter:
    def __init__(self, output_dir: Path, source_dir: Path | None = None):
        self.output_dir = output_dir
        self.source_dir = source_dir

    def run(self, split="mini", task_ids=None, limit=None, overwrite=False) -> list[str]:
        selection = select(split, task_ids, limit)
        source = {path: fetch(path, self.source_dir) for path in HASHES}
        examples = json.loads(source["bbeh/mini/data.json"])["examples"]
        if len(examples) != 460:
            raise ValueError("Expected 460 Mini examples")
        common = {
            name: _template(name).encode()
            for name in ("environment/Dockerfile", "solution/solve.sh", "tests/test.sh", "tests/grade.py")
        }
        common.update({
            "tests/evaluate.py": source["bbeh/evaluate.py"],
            "tests/LICENSE": source["LICENSE"],
            "tests/UPSTREAM.md": source["README.md"],
        })
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for task_id, (index, family) in selection.items():
            example = examples[index - 1]
            target = example["target"].encode()
            config = _template("task.toml").replace("{task_id}", task_id).replace("{family}", family)
            files = {
                **common,
                "instruction.md": instruction(example["input"]).encode(),
                "task.toml": config.encode(),
                "solution/target.txt": target,
                "tests/target.txt": target,
            }
            self._write(task_id, files, overwrite)
        return list(selection)

    def _write(self, task_id: str, files: dict[str, bytes], overwrite: bool):
        dest = self.output_dir / task_id
        if dest.is_symlink() or (dest.exists() and not overwrite):
            raise FileExistsError(f"{dest} already exists. Use --overwrite to regenerate tasks.")
        if dest.exists():
            # Do not remove unrelated files when regenerating an existing output tree.
            expected = {Path(name) for name in files} | {Path("solution"), Path("environment"), Path("tests")}
            if not dest.is_dir() or any(
                p.is_symlink() or p.relative_to(dest) not in expected for p in dest.rglob("*")
            ):
                raise ValueError(f"Refusing to replace unexpected content in {dest}")
            marker = dest / "task.toml"
            if not marker.is_file() or f'name = "google-deepmind/{task_id}"' not in marker.read_text(encoding="utf-8"):
                raise ValueError(f"Not a generated BBEH task: {dest}")
        with tempfile.TemporaryDirectory(dir=self.output_dir) as tmp:
            staged = Path(tmp) / "task"
            for name, data in files.items():
                path = staged / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                if name.endswith(".sh"):
                    path.chmod(0o755)
            backup = Path(tmp) / "old"
            if dest.exists():
                _rename(dest, backup)
            try:
                _rename(staged, dest)
            except OSError:
                if backup.exists():
                    _rename(backup, dest)
                raise
