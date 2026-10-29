"""BM25 and dense indexes over a Search-R1-format corpus (jsonl with "id" and "contents").

* BM25  : bm25s (pure Python/NumPy, no Java) – same scoring family as pyserini's Lucene BM25 (k1=0.9, b=0.4).
* Dense : embeddings cached as .npy; exact inner-product search with torch on CUDA / MPS / CPU.
          (60K x 768 fits in memory; no faiss-gpu needed.  faiss-cpu Flat is also written for upstream code.)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..device import get_device


def load_corpus(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


class BM25Index:
    def __init__(self, corpus: list[dict], index_dir: Path | None = None, k1: float = 0.9, b: float = 0.4):
        import bm25s

        self.corpus = corpus
        self.ids = [d["id"] for d in corpus]
        if index_dir and (index_dir / "bm25s").exists():
            self.retriever = bm25s.BM25.load(str(index_dir / "bm25s"))
        else:
            tokens = bm25s.tokenize([d["contents"] for d in corpus], stopwords="en")
            self.retriever = bm25s.BM25(k1=k1, b=b)
            self.retriever.index(tokens)
            if index_dir:
                index_dir.mkdir(parents=True, exist_ok=True)
                self.retriever.save(str(index_dir / "bm25s"))

    def search(self, queries: list[str], topk: int = 3, exclude: list[set[str]] | None = None):
        import bm25s

        k = topk + (max(len(e) for e in exclude) if exclude else 0)
        k = min(k, len(self.corpus))
        docs, scores = self.retriever.retrieve(bm25s.tokenize(queries, stopwords="en", show_progress=False), k=k,
                                               show_progress=False)
        return _collect(self.corpus, self.ids, docs, scores, topk, exclude)


class DenseIndex:
    def __init__(self, corpus: list[dict], encoder, index_dir: Path | None = None, device=None):
        self.corpus = corpus
        self.ids = [d["id"] for d in corpus]
        self.encoder = encoder
        self.device = device or get_device()
        cache = index_dir / f"{encoder.name}.npy" if index_dir else None
        if cache and cache.exists():
            emb = np.load(cache)
            assert emb.shape[0] == len(corpus), f"stale cache {cache}: {emb.shape[0]} != {len(corpus)}"
        else:
            print(f"[dense] encoding {len(corpus)} passages with {encoder.name} on {self.device} …")
            texts = [d["contents"] for d in corpus]
            emb = _encode_resumable(encoder, texts, index_dir / f"{encoder.name}.parts") if cache \
                else encoder.encode_passages(texts)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, emb)
                _write_faiss(index_dir / f"{encoder.name}_Flat.index", emb)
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
