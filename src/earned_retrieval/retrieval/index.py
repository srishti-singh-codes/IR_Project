"""BM25 and dense indexes over a Search-R1-format corpus (jsonl with "id" and "contents").

* BM25  : bm25s (pure Python/NumPy, no Java) – same scoring family as pyserini's Lucene BM25 (k1=0.9, b=0.4).
* Dense : embeddings cached as .npy; exact inner-product search with torch on CUDA / MPS / CPU.
          (60K x 768 fits in memory; no faiss-gpu needed.  faiss-cpu Flat is also written for upstream code.)

Index files have **unique, corpus-bound names** so they can be built once, uploaded, and downloaded by everyone
(downloadable_files/README.md):

    <corpus>-n<passages>-<fingerprint8>__<retriever-tag>__<version>.npy      passage embeddings (float32, row i = corpus[i])
    <same stem>.faiss                                                        faiss-cpu IndexFlatIP of the same matrix
    <same stem>/                                                             bm25s index directory

The fingerprint is a hash of the ordered passage ids, so a matrix can never be paired with a different corpus
(a different sample, seed or size gives a different file name). All formats are little-endian NumPy / JSON and load
identically on macOS, Linux and Windows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..device import get_device

INDEX_VERSION = "v1"
# Human-readable part of the file name per registry key (retrieval/encoders.py). Unknown keys use the key itself.
FILE_TAGS = {
    "bm25": "bm25s-k0.9-b0.4",
    "e5": "e5-base-v2",
    "agentic-r": "agentic-r-e5",
    "critic-embed": "critic-embed-stella400m",
    "lrat-e5": "lrat-me5-large",
    "lrat-qwen3": "lrat-qwen3-0.6b",
    "iter-0.6b": "iter-qwen3-0.6b",
    "iter-4b": "iter-qwen3-4b",
    "agentir": "agentir-4b",
    "qwen3-0.6b": "qwen3-embedding-0.6b",
}


def load_corpus(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def corpus_fingerprint(corpus: list[dict], n_hex: int = 8) -> str:
    """Order-sensitive hash of the passage ids (embedding row i must be passage i)."""
    h = hashlib.sha256()
    for d in corpus:
        h.update(d["id"].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:n_hex]


def corpus_tag(corpus_name: str, corpus: list[dict]) -> str:
    return f"{corpus_name}-n{len(corpus)}-{corpus_fingerprint(corpus)}"


def index_stem(corpus_name: str, corpus: list[dict], retriever: str, version: str = INDEX_VERSION) -> str:
    return f"{corpus_tag(corpus_name, corpus)}__{FILE_TAGS.get(retriever, retriever)}__{version}"


def _warn_other_builds(index_dir: Path, retriever: str, stem: str) -> None:
    tag = FILE_TAGS.get(retriever, retriever)
    others = sorted({p.name.split("__")[0] for p in index_dir.glob(f"*__{tag}__*") if not p.name.startswith(stem)})
    if others:
        print(f"[index] no {retriever} index for this corpus ({stem}); found builds for other corpora: {others}. "
              f"Rebuilding — if you expected to reuse a download, your corpus files differ from the uploader's.")


class BM25Index:
    def __init__(self, corpus: list[dict], index_dir: Path | None = None, corpus_name: str | None = None,
                 k1: float = 0.9, b: float = 0.4):
        import bm25s

        self.corpus = corpus
        self.ids = [d["id"] for d in corpus]
        self.corpus_tag = corpus_tag(corpus_name or (index_dir.name if index_dir else "corpus"), corpus)
        self.path = None
        if index_dir:
            self.path = index_dir / index_stem(corpus_name or index_dir.name, corpus, "bm25")
        if self.path and self.path.exists():
            self.retriever = bm25s.BM25.load(str(self.path))
        else:
            if self.path:
                _warn_other_builds(index_dir, "bm25", self.path.name)
            tokens = bm25s.tokenize([d["contents"] for d in corpus], stopwords="en")
            self.retriever = bm25s.BM25(k1=k1, b=b)
            self.retriever.index(tokens)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.retriever.save(str(self.path))

    def search(self, queries: list[str], topk: int = 3, exclude: list[set[str]] | None = None):
        import bm25s

        k = topk + (max(len(e) for e in exclude) if exclude else 0)
        k = min(k, len(self.corpus))
        docs, scores = self.retriever.retrieve(bm25s.tokenize(queries, stopwords="en", show_progress=False), k=k,
                                               show_progress=False)
        return _collect(self.corpus, self.ids, docs, scores, topk, exclude)


class DenseIndex:
    def __init__(self, corpus: list[dict], encoder, index_dir: Path | None = None, device=None,
                 corpus_name: str | None = None):
        self.corpus = corpus
        self.ids = [d["id"] for d in corpus]
        self.encoder = encoder
        self.device = device or get_device()
        self.corpus_tag = corpus_tag(corpus_name or (index_dir.name if index_dir else "corpus"), corpus)
        self.path = None
        if index_dir:
            self.path = index_dir / (index_stem(corpus_name or index_dir.name, corpus, encoder.name) + ".npy")
        if self.path and self.path.exists():
            emb = np.load(self.path)
            assert emb.shape[0] == len(corpus), f"corrupt cache {self.path}: {emb.shape[0]} rows != {len(corpus)}"
        else:
            if self.path:
                _warn_other_builds(index_dir, encoder.name, self.path.stem)
            print(f"[dense] encoding {len(corpus)} passages with {encoder.name} on {self.device} …")
            texts = [d["contents"] for d in corpus]
            emb = _encode_resumable(encoder, texts, self.path.with_suffix(".parts")) if self.path \
                else encoder.encode_passages(texts)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                np.save(self.path, emb)
                _write_faiss(self.path.with_suffix(".faiss"), emb)
        self.emb = torch.from_numpy(emb).to(self.device)

    def search_vectors(self, q: np.ndarray, topk: int = 3, exclude: list[set[str]] | None = None):
        k = min(topk + (max(len(e) for e in exclude) if exclude else 0), len(self.corpus))
        qt = torch.from_numpy(q).to(self.device, self.emb.dtype)
        scores, idx = torch.topk(qt @ self.emb.T, k=k, dim=-1)
        return _collect(self.corpus, self.ids, idx.cpu().numpy(), scores.float().cpu().numpy(), topk, exclude)

    def search(self, queries: list[str], topk: int = 3, exclude: list[set[str]] | None = None):
        return self.search_vectors(self.encoder.encode_queries(queries), topk, exclude)


def _encode_resumable(encoder, texts: list[str], parts_dir: Path, shard: int = 4096) -> np.ndarray:
    """Encode in shards saved to parts_dir, so a killed build resumes where it stopped instead of from zero."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for k, i in enumerate(range(0, len(texts), shard)):
        part = parts_dir / f"{k:04d}_{len(texts)}.npy"  # corpus size in the name guards against a changed corpus
        if part.exists():
            out.append(np.load(part))
            continue
        print(f"[dense] shard {k + 1}/{-(-len(texts) // shard)}")
        emb = encoder.encode_passages(texts[i:i + shard])
        np.save(part, emb)
        out.append(emb)
    emb = np.concatenate(out, 0)
    for p in parts_dir.iterdir():
        p.unlink()
    parts_dir.rmdir()
    return emb


def _collect(corpus, ids, doc_idx, scores, topk, exclude):
    out = []
    for qi in range(len(doc_idx)):
        hits = []
        for j, s in zip(doc_idx[qi], scores[qi]):
            j = int(j)
            if exclude and ids[j] in exclude[qi]:
                continue  # M_t penalty (hard version): skip passages the agent already read
            hits.append({"document": corpus[j], "score": float(s)})
            if len(hits) == topk:
                break
        out.append(hits)
    return out


def _write_faiss(path: Path, emb: np.ndarray) -> None:
    try:
        import faiss
    except ImportError:
        return
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb.astype(np.float32))
    faiss.write_index(index, str(path))
