"""Repository paths and small cross-platform file helpers.

Everything a team member can download instead of rebuilding lives under `downloadable_files/` (see its README):
  downloadable_files/data/<dataset>/{train,test,corpus}.jsonl   built by `er build-data` (seed 0)
  downloadable_files/data/union/corpus.jsonl                     shared corpus for the one index
  downloadable_files/indexes/union/<unique index files>          built by `er build-index` (names in retrieval/index.py)
  downloadable_files/chunks/<chunk>.json                         question-id chunks for splitting runs across people
All text files are UTF-8 regardless of OS (Windows would otherwise default to cp1252).
"""
from __future__ import annotations

import gzip
import json
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS = ROOT / "downloadable_files"
DATA = DOWNLOADS / "data"
INDEX = DOWNLOADS / "indexes"
CHUNKS = DOWNLOADS / "chunks"
RESULTS = ROOT / "results"


def corpus_path(corpus: str = "union") -> Path:
    return DATA / corpus / "corpus.jsonl"


def split_path(dataset: str, split: str) -> Path:
    return DATA / dataset / f"{split}.jsonl"


def corpus_name(dataset: str) -> str:
    """Corpus (and index folder) a dataset is retrieved from: HotpotQA and MuSiQue share the "union" corpus the main
    results were built on; a dataset added later (e.g. twowiki) has a corpus of its own, so the union corpus, its
    fingerprint and every index bound to it stay untouched."""
    return "union" if dataset in ("hotpotqa", "musique") else dataset


def open_text(path: Path | str, mode: str = "r"):
    """Open a text file UTF-8; `.gz` paths are read/written through gzip transparently."""
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def read_jsonl(path: Path | str) -> list[dict]:
    with open_text(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path | str, rows, append: bool = False) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path | str, obj, indent: int = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # not a git checkout (e.g. a downloaded zip)
        return "unknown"


def run_meta(engine: str = "transformers", device: str | None = None) -> dict:
    """Provenance stamped on every trajectory record (IDEAS.md, 29 Oct: machine / engine / commit per record)."""
    if device is None:
        try:
            from .device import get_device
            device = str(get_device())
        except Exception:
            device = "unknown"
    return {"machine": os.environ.get("ER_MACHINE") or platform.node(),
            "platform": f"{platform.system()}-{platform.machine()}", "device": device,
            "engine": engine, "commit": git_commit()}


def load_chunk(name: str) -> dict:
    """A chunk file is {"name", "dataset", "split", "qids": [...], ...}; `name` may be the bare name or a path."""
    p = Path(name)
    if not p.exists():
        p = CHUNKS / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"chunk {name!r} not found (looked in {CHUNKS}); run scripts/make_chunks.py")
    return read_json(p)
