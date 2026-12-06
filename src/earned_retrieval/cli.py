"""`er` command line.  Every command runs on CUDA, MPS or CPU (auto-detected; override with ER_DEVICE).

Data and indexes live under downloadable_files/ (see downloadable_files/README.md): build them once with
`er build-data` / `er build-index`, or download the zips a teammate uploaded and `scripts/downloadables.py unpack`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from .paths import CHUNKS, DATA, INDEX, RESULTS, load_chunk, read_jsonl, run_meta


def _utf8_console() -> None:
    """Windows: stdout/stderr fall back to the ANSI code page (cp1252) when not attached to a UTF-8 console, e.g. over
    SSH or when redirected, and any non-ASCII character in a message (arrows, ellipses) raises UnicodeEncodeError.
    Re-open both streams as UTF-8 so every print in the pipeline behaves the same on macOS, Linux and Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and (stream.encoding or "").lower().replace("-", "") != "utf8":
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


_utf8_console()

app = typer.Typer(add_completion=False, help="Earned-Not-Lucky Phase 1 pipeline")


@app.command()
def info():
    """Print device / dtype that will be used, and where data / indexes / chunks are read from."""
    from .device import describe
    typer.echo(describe())
    typer.echo(json.dumps({"data": str(DATA), "indexes": str(INDEX), "chunks": str(CHUNKS), **run_meta()}, indent=2))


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
    """Build a BM25 or dense index (e5 | agentic-r | critic-embed | agentir) over downloadable_files/data/<corpus>/corpus.jsonl.

    Output file names are unique per corpus + retriever (retrieval/index.py); an existing file is reused, not rebuilt.
    """
    from .retrieval.server import build_retriever
    idx = build_retriever(retriever, DATA / corpus / "corpus.jsonl", INDEX / corpus)
    typer.echo(f"index: {idx.path}")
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


def _examples(dataset: str, split: str, chunk: str, limit: int) -> tuple[list[dict], str, str, dict | None]:
    """Questions to run: a whole split, or exactly the ids of a chunk file (dataset/split then come from the chunk)."""
    ch = None
    if chunk:
        ch = load_chunk(chunk)
        dataset, split = ch["dataset"], ch["split"]
    exs = read_jsonl(DATA / dataset / f"{split}.jsonl")
    if ch:
        by_id = {e["id"]: e for e in exs}
        missing = [q for q in ch["qids"] if q not in by_id]
        if missing:
            raise typer.BadParameter(f"chunk {ch['name']} has {len(missing)} ids not in {dataset}/{split} "
                                     f"(different data build? run scripts/downloadables.py verify)")
        exs = [by_id[q] for q in ch["qids"]]
    if limit:
        exs = exs[:limit]
    return exs, dataset, split, ch


@app.command()
def rollout(dataset: str = "hotpotqa", split: str = "test", retriever: str = "e5", corpus: str = "union",
            agent: str = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3", limit: int = 0,
            history_mode: str = "subquery", exclude_read: bool = False, block_gold: bool = False, empty_search: bool = False,
            topk: int = 3, max_turns: int = 4,
            max_new_tokens: int = 512, temperature: float = 0.0, seed: int = 0, tag: str = "",
            retriever_url: str = "", dtype: str = "auto", adapter: str = "", chunk: str = "",
            engine: str = "transformers", engine_url: str = "", engine_model: str = "", model_path: str = "",
            workers: int = 1):
    """Run the frozen Search-R1 agent over a split (or one chunk) and log trajectories to results/.

    --engine transformers | openai | mlx   who generates the tokens (agent/engines.py); the loop is identical.
        openai: --engine-url http://host:8011 (vllm-metal via scripts/serve_agent_vllm_metal.sh, or vLLM on CUDA);
                --workers 8 runs 8 questions concurrently (match the server's --max-num-seqs; fixed per table).
        mlx:    --model-path models/searchr1-3b-it-bf16-mlx (scripts/convert_agent_mlx.sh; `uv sync --extra mac`).
    --retriever-url  use a running `er serve` /retrieve server instead of the in-process index.

    --chunk <name>  runs exactly the questions of downloadable_files/chunks/<name>.json and writes to
                    results/chunks/<name>/<retriever>_<history_mode>[...].jsonl (merge with scripts/aggregate_chunks.py).
    --adapter <path.pt> applies a trained rank-16 residual adapter (adapter/train.py) to the dense query embeddings.
    --exclude-read  never returns a passage the agent has already been shown (read-passage demotion, hard version).
    --block-gold    evidence-blocked condition: the question's gold passages are never returned, so a correct answer
                    cannot come from the annotated evidence (run name gets _blockgold).
    --empty-search  closed-book condition: every search returns no passage, the loop is otherwise unchanged, so a correct
                    answer can only come from the model's own weights or from a guess (run name gets _emptysearch).
    history-mode attention / attention_penalty at live time (attention computed during generation) is E4 work in
    progress; use history/replay.py for the offline (E3) version.
    Every record carries machine / platform / device / engine / commit so merged results stay attributable.
    """
    from .agent.searchr1 import Retriever, SearchR1Agent, run_dataset
    from .retrieval.server import build_retriever
    if history_mode in ("attention", "attention_penalty", "oracle"):
        raise typer.BadParameter(f"live history-mode '{history_mode}' is not implemented yet; see history/replay.py (E3)")
    exs, dataset, split, ch = _examples(dataset, split, chunk, limit)
    if retriever_url:
        ret = Retriever(url=retriever_url, topk=topk)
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
        if history_mode in ("Qq", "Qq_reasoning"):
            from .history.live import LiveInput
            ret.live_input = LiveInput(retriever)
    ag = SearchR1Agent(agent, dtype=dtype, max_new_tokens=max_new_tokens, max_turns=max_turns,
                       temperature=temperature, seed=seed, engine=engine, engine_url=engine_url,
                       engine_model=engine_model, model_path=model_path)
    run = (f"{retriever}_{history_mode}{'_norepeat' if exclude_read else ''}{'_blockgold' if block_gold else ''}"
           f"{'_emptysearch' if empty_search else ''}{('_' + tag) if tag else ''}")
    meta = run_meta(engine=engine, device=str(ag.device))
    meta.update(ag.gen.describe())
    meta.update({"agent": agent, "retriever": retriever, "corpus": corpus,
                 "corpus_tag": getattr(getattr(ret, "index", None), "corpus_tag", "unknown(server)"),
                 "topk": topk, "max_turns": max_turns,
                 "temperature": temperature, "workers": workers, "dataset": dataset, "split": split,
                 "chunk": ch["name"] if ch else None})
    if ch:
        out = RESULTS / "chunks" / ch["name"] / f"{run}.jsonl"
    else:
        out = RESULTS / "baselines" / f"{dataset}_{split}_{run}.jsonl"
    typer.echo(f"{len(exs)} questions → {out}  ({meta['machine']} / {meta['device']} / engine {engine}"
               f"{' x' + str(workers) if workers > 1 else ''} / commit {meta['commit']})")
    run_dataset(ag, ret, exs, out, history_mode, exclude_read, meta=meta, workers=workers, block_gold=block_gold,
                empty_search=empty_search)
    typer.echo(f"wrote {out}")
    evaluate(str(out))


@app.command()
def retrieval_eval(retriever: str = "bm25", dataset: str = "hotpotqa", split: str = "test", corpus: str = "union",
                   topk: int = 10, limit: int = 0):
    """Agent-free sanity baseline: gold-passage recall@{1,3,5,topk} when the raw question is the query."""
    from .retrieval.server import build_retriever
    exs = read_jsonl(DATA / dataset / f"{split}.jsonl")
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
    out.update({k: v for k, v in run_meta().items() if k in ("machine", "commit")})
    typer.echo(json.dumps(out, indent=2))
    p = RESULTS / "baselines" / f"retrieval_{dataset}_{split}_{retriever}.metrics.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")


@app.command()
def evaluate(path: str, delta: float = 1.0):
    """EM / F1 / gold recall / unsupported rate / turns for a trajectory jsonl."""
    from .eval.metrics import summarize
    s = summarize(Path(path), delta)
    typer.echo(json.dumps(s, indent=2))
    Path(path).with_suffix(".metrics.json").write_text(json.dumps(s, indent=2), encoding="utf-8")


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
    if retrievers:
        # Critic-Embed applies stella's 2_Dense_768 projection, which lives in the base model's repo (encoders.py);
        # fetch it here so a box running with HF_HUB_OFFLINE=1 (scripts/run_chunk.sh) does not fail on first use.
        from huggingface_hub import hf_hub_download
        typer.echo("→ NovaSearch/stella_en_400M_v5 (2_Dense_768 projection)")
        hf_hub_download("NovaSearch/stella_en_400M_v5", "2_Dense_768/pytorch_model.bin")


if __name__ == "__main__":
    app()
