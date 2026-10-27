"""Search-R1-compatible retrieval server:  POST /retrieve {"queries": [...], "topk": 3, "return_scores": true}

Drop-in replacement for third_party/Search-R1/search_r1/search/retrieval_server.py that runs on CUDA/MPS/CPU
(no faiss-gpu).  Extra optional fields per request: "questions", "reasonings", "past_queries", "exclude_ids"
so that the Table 1(c) input conditions can be exercised through the same endpoint.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from .encoders import DenseEncoder
from .index import BM25Index, DenseIndex, load_corpus


class QueryRequest(BaseModel):
    queries: list[str]
    topk: int | None = None
    return_scores: bool = False
    questions: list[str] | None = None
    reasonings: list[str] | None = None
    past_queries: list[list[str]] | None = None
    exclude_ids: list[list[str]] | None = None


def build_retriever(retriever: str, corpus_path: Path, index_dir: Path):
    corpus = load_corpus(corpus_path)
    if retriever == "bm25":
        return BM25Index(corpus, index_dir)
    return DenseIndex(corpus, DenseEncoder(retriever), index_dir)


def make_app(retriever: str, corpus_path: Path, index_dir: Path, default_topk: int = 3) -> FastAPI:
    app = FastAPI()
    idx = build_retriever(retriever, corpus_path, index_dir)

    @app.post("/retrieve")
    def retrieve(req: QueryRequest):
        n = len(req.queries)
        qs = req.queries
        if hasattr(idx, "encoder"):
            qs = [idx.encoder.format_query(
                q, question=(req.questions or [None] * n)[i], reasoning=(req.reasonings or [None] * n)[i],
                past_queries=(req.past_queries or [None] * n)[i]) for i, q in enumerate(qs)]
        exclude = [set(e) for e in req.exclude_ids] if req.exclude_ids else None
        res = idx.search(qs, topk=req.topk or default_topk, exclude=exclude)
        if not req.return_scores:
            res = [[h["document"] for h in r] for r in res]
        return {"result": res}

    @app.get("/health")
    def health():
        return {"retriever": retriever, "n_passages": len(idx.corpus)}

    return app
