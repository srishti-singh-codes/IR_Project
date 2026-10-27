"""`er` command line.  Every command runs on CUDA, MPS or CPU (auto-detected; override with ER_DEVICE)."""
from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Earned-Not-Lucky Phase 1 pipeline")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
INDEX = ROOT / "data" / "indexes"
RESULTS = ROOT / "results"


@app.command()
def info():
    """Print device / dtype that will be used."""
    from .device import describe
    typer.echo(describe())


@app.command()
def build_data(dataset: str = "all", n_train: int = 1500, n_test: int = 500, seed: int = 0,
               hotpot_hard_only: bool = False):
    """Build HotpotQA / MuSiQue in the Graph-R1 setting (union of candidate paragraphs as corpus)."""
    from .data.build_corpus import build, merge_corpora
    ds = ["hotpotqa", "musique"] if dataset == "all" else [dataset]
    for d in ds:
        build(d, DATA, n_train, n_test, seed, hotpot_hard_only)
    merge_corpora(DATA)


@app.command()
def build_index(retriever: str = "bm25", corpus: str = "union"):
    """Build a BM25 or dense index (e5 | agentic-r | critic-embed | agentir) over data/processed/<corpus>/corpus.jsonl."""
    from .retrieval.server import build_retriever
    idx = build_retriever(retriever, DATA / corpus / "corpus.jsonl", INDEX / corpus)
    hits = idx.search(["Who directed the film Ed Wood?"], topk=3) if retriever == "bm25" else \
        idx.search([idx.encoder.format_query("Who directed the film Ed Wood?")], topk=3)
    typer.echo(json.dumps([{"id": h["document"]["id"], "score": round(h["score"], 3),
                            "title": h["document"]["contents"].split("\n")[0]} for h in hits[0]], indent=1))


@app.command()
def serve(retriever: str = "e5", corpus: str = "union", port: int = 8000, topk: int = 3):
    """Start a Search-R1-compatible /retrieve server (so upstream Search-R1 / Critic-R / Agentic-R drivers work)."""
    import uvicorn
    from .retrieval.server import make_app
    uvicorn.run(make_app(retriever, DATA / corpus / "corpus.jsonl", INDEX / corpus, topk), host="0.0.0.0", port=port)


@app.command()
def rollout(dataset: str = "hotpotqa", split: str = "test", retriever: str = "e5", corpus: str = "union",
            agent: str = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3", limit: int = 0,
            history_mode: str = "subquery", exclude_read: bool = False, topk: int = 3, max_turns: int = 4,
            max_new_tokens: int = 512, temperature: float = 0.0, seed: int = 0, tag: str = "",
            server_url: str = "", dtype: str = "auto", adapter: str = ""):
    """Run the frozen Search-R1 agent over a split and log trajectories to results/.

    --adapter <path.pt> applies a trained rank-16 residual adapter (adapter/train.py) to the dense query embeddings.
    history-mode attention / attention_penalty at live time (attention computed during generation) is E4 work in
    progress; use history/replay.py for the offline (E3) version.
    """
    from .agent.searchr1 import Retriever, SearchR1Agent, run_dataset
    from .retrieval.server import build_retriever
    if history_mode in ("attention", "attention_penalty", "oracle"):
        raise typer.BadParameter(f"live history-mode '{history_mode}' is not implemented yet; see history/replay.py (E3)")
    exs = [json.loads(l) for l in open(DATA / dataset / f"{split}.jsonl")]
    if limit:
        exs = exs[:limit]
    if server_url:
        ret = Retriever(url=server_url, topk=topk)
    else:
        idx = build_retriever(retriever, DATA / corpus / "corpus.jsonl", INDEX / corpus)
        if adapter:
            import torch
            from .adapter.model import ResidualAdapter
            ad = ResidualAdapter.load(adapter) if hasattr(ResidualAdapter, "load") else None
            if ad is None:
                ad = ResidualAdapter(idx.emb.shape[1]); ad.load_state_dict(torch.load(adapter, map_location="cpu"))
            ad.eval()
            _enc = idx.encoder.encode_queries
            def _adapted(texts):
                with torch.no_grad():
                    return ad(torch.from_numpy(_enc(texts))).numpy()
            idx.encoder.encode_queries = _adapted
            tag = (tag + "_" if tag else "") + "adapter-" + Path(adapter).stem
        ret = Retriever(index=idx, topk=topk)
    ag = SearchR1Agent(agent, dtype=dtype, max_new_tokens=max_new_tokens, max_turns=max_turns,
                       temperature=temperature, seed=seed)
    name = f"{dataset}_{split}_{retriever}_{history_mode}{'_norepeat' if exclude_read else ''}{('_' + tag) if tag else ''}"
    out = RESULTS / "baselines" / f"{name}.jsonl"
    run_dataset(ag, ret, exs, out, history_mode, exclude_read)
    typer.echo(f"wrote {out}")
    evaluate(str(out))


@app.command()
def retrieval_eval(retriever: str = "bm25", dataset: str = "hotpotqa", split: str = "test", corpus: str = "union",
                   topk: int = 10, limit: int = 0):
    """Agent-free sanity baseline: gold-passage recall@{1,3,5,topk} when the raw question is the query."""
    from .retrieval.server import build_retriever
    exs = [json.loads(l) for l in open(DATA / dataset / f"{split}.jsonl")]
    if limit:
        exs = exs[:limit]
    idx = build_retriever(retriever, DATA / corpus / "corpus.jsonl", INDEX / corpus)
    qs = [e["question"] for e in exs]
    if hasattr(idx, "encoder"):
        qs = [idx.encoder.format_query(q, question=q) for q in qs]
    res = idx.search(qs, topk=topk)
    ks = sorted({1, 3, 5, topk})
    out = {"retriever": retriever, "dataset": dataset, "split": split, "n": len(exs)}
    for k in ks:
        out[f"recall@{k}"] = sum(len(set(h["document"]["id"] for h in r[:k]) & set(e["gold_ids"])) / len(e["gold_ids"])
                                 for r, e in zip(res, exs)) / len(exs)
        out[f"all_gold@{k}"] = sum(set(e["gold_ids"]) <= set(h["document"]["id"] for h in r[:k])
                                   for r, e in zip(res, exs)) / len(exs)
    typer.echo(json.dumps(out, indent=2))
    p = RESULTS / "baselines" / f"retrieval_{dataset}_{split}_{retriever}.metrics.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))


@app.command()
def evaluate(path: str, delta: float = 1.0):
    """EM / F1 / gold recall / unsupported rate / turns for a trajectory jsonl."""
    from .eval.metrics import summarize
    s = summarize(Path(path), delta)
    typer.echo(json.dumps(s, indent=2))
    Path(path).with_suffix(".metrics.json").write_text(json.dumps(s, indent=2))


@app.command()
def download_models(agent: bool = True, retrievers: bool = True, agentir: bool = False):
    """Pre-download all Phase 1 checkpoints into the Hugging Face cache."""
    from huggingface_hub import snapshot_download
    ids = []
    if agent:
        ids.append("PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3")
    if retrievers:
        ids += ["intfloat/e5-base-v2", "liuwenhan/Agentic-R_e5", "zarif98sjs/Critic-Embed"]
    if agentir:
        ids.append("Tevatron/AgentIR-4B")
    for i in ids:
        typer.echo(f"→ {i}")
        snapshot_download(i, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.py", "*.model", "*.jinja"])


if __name__ == "__main__":
    app()
