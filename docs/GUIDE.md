# Project guide: what was built, why, and how to read it

This is the orientation document for the repository. Read it top to bottom once; afterwards the README is
enough. It covers (1) what was done on 2026-10-27, (2) how the repository is organised, (3) every upstream
codebase and what we take from it, (4) our own package module by module, (5) data, (6) how to run things,
(7) how to read results, and (8) what is still open.

---

## 1. What was done, in order

1. **Read the proposal** (`research/papers/IR_Project_Proposal.pdf`) and the Milestone 1 requirements.
   The proposal defines Phase 1: one frozen Search-R1 3B agent, four frozen retrievers (BM25, E5-base-v2,
   Agentic-R, Critic-Embed), HotpotQA + MuSiQue in the "Graph-R1 setting", and four experiments E1–E4 that
   answer RQ1–RQ3; RQ4 (policy shift) is a pilot.
2. **Found the code for every cited paper** (web search; several papers are from mid-2026). Thirteen repos
   exist and are pinned as git submodules. PathRouter has no public code.
3. **Created the git repo and GitHub remote** (`srishti-singh-codes/IR_Project`, private).
4. **Audited the upstream repos.** Every one of them needs vLLM, faiss-gpu, flash-attn or xformers, i.e.
   NVIDIA only. Because the requirement is "runs on Mac and CUDA", the parts we need were re-implemented in
   one package (`src/earned_retrieval`) that auto-detects CUDA / Apple MPS / CPU. The upstream repos stay in
   `third_party/` as the reference for formats, prompts and for reference runs on a GPU box.
5. **Built the datasets** from the public Hugging Face sources with the exact construction the proposal
   describes (Section 5). Graph-R1's own dumps are only on TeraBox, so we rebuild the setting ourselves.
6. **Built BM25 and E5 indexes** over the 44,666-passage union corpus, measured retrieval-only recall.
7. **Ported the Search-R1 agent loop** (prompt, stop sequences, `<information>` template) to plain
   Transformers so it runs on MPS, with per-turn trajectory logging. Found and fixed a bug in the upstream
   stop criterion (token-id matching misses merged tokens like `>\n\n`, so the agent runs past `</search>`).
8. **Wrote the experiment modules** for E1 (attention), E2 (adapter + label conditions), E3 (history replay),
   plus shell runners for E1–E4, RQ4 and Phase 2 data, and a registry of every released checkpoint we reuse.
9. **Wrote the Milestone 1 report** (`report/milestone1/main.tex`, ACM sigconf; compile with `tectonic`).
10. Ran pilots on the Mac: 3-question agent runs with BM25 and E5 to prove the loop works end to end.

Commit history (`git log --oneline`) mirrors these steps.

---

## 2. Repository map

```
IR_Project/
├── README.md                 quick start + status table
├── pyproject.toml            dependencies; `uv sync` creates .venv; `er` CLI entry point
├── configs/
│   ├── phase1.yaml           proposal settings (agent, k, turns, splits, adapter rank)
│   └── checkpoints.yaml      every released model we reuse (agents A/B1–B4, 9 retrievers, datasets)
├── downloadable_files/       built once, shared via Drive (README.md inside); MANIFEST.json + chunks/ are in git
│   ├── data/<dataset>/       corpus.jsonl, train/test.jsonl, train/test.parquet, stats.json
│   ├── data/union/           shared corpus for both benchmarks (44,666 passages)
│   ├── indexes/union/        union-n44666-<fp>__e5-base-v2__v1.npy / .faiss, …__bm25s-k0.9-b0.4__v1/ (unique, corpus-bound names)
│   └── chunks/               4 named question chunks per dataset × split (+ test overlap slice); CHUNKS.md claim sheet
├── to_export/                git-ignored staging for Drive uploads after a run (UPLOAD.md lists what goes where)
├── docs/
│   ├── GUIDE.md              this file
│   ├── BASELINES.md          table of all 13 repos: role, stack, Mac-compatibility, how we use each
│   ├── DATA.md               dataset construction, formats, counts
│   └── EXPERIMENT_PLAN.md    E1–E4, RQ4, Phase 2: commands, cost, timeline
├── research/
│   ├── papers/               proposal + milestone requirements PDFs
│   └── notes/                papers.md (reading list), paper_deep_dives.md (ADKE/EKA/PathRouter + combined method),
│                             survey_extra.md (SIRA, text ranking)
├── report/milestone1/        main.tex, refs.bib, main.pdf
├── results/
│   ├── baselines/            *.jsonl trajectories (ignored) + *.metrics.json (tracked)
│   ├── ours/                 attention/, labels/, adapters/, history/ outputs
│   └── summary.md            auto-generated tables (scripts/collect_results.py)
├── scripts/
│   ├── setup_env.sh          one-shot env setup (add --cuda on Linux+NVIDIA for vLLM)
│   ├── run_baselines.sh      Table 1(a): 4 retrievers × 2 datasets (LIMIT=n for pilots)
│   ├── collect_results.py    metrics json → results/summary.md
│   └── experiments/          e1_attention.sh e2_adapter.sh e3_history.sh e4_live.sh
│                             rq4_policy_shift.sh phase2_data.sh common.sh
├── src/earned_retrieval/     our package (see Section 4)
└── third_party/              13 upstream repos as submodules (see Section 3)
```

---

## 3. The upstream codebases and what we take from each

Run `git submodule update --init` once after cloning (they are shallow, ~120 MB total). None of them is
imported by our code; they are references and GPU-only reproduction targets. Full table with links:
`docs/BASELINES.md`. The short version:

| Repo | What it is | What we take |
|---|---|---|
| **Search-R1** | RL framework (veRL + vLLM) that trained the agent we use. `infer.py` is the inference loop; `search_r1/search/retrieval_server.py` the FAISS server. | The checkpoint `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3`; the prompt text, `<search>`/`<information>`/`<answer>` protocol, EM normalisation, corpus jsonl format (`id`, `contents`), the `/retrieve` request schema. |
| **Graph-R1** | Agentic GraphRAG with RL; defines the dataset setting (`datasets/<D>/raw/qa_*.json` + `corpus.jsonl`). | The corpus construction (union of candidate paragraphs); `script_process.py` shows the parquet prompt format we also emit. |
| **Critic-R** | Search-R1 fork with a critic LLM loop (Critic-R-Zero) and a fine-tuned stella retriever (Critic-Embed). | The retriever checkpoint `zarif98sjs/Critic-Embed` and *its inference recipe* (`search-r1/search/retrieval_server__stella400M.py`: instruct prefix, mean pooling, base model's `2_Dense_768` projection). Critic-R-Zero needs a 72B critic → Phase 2 on GPU. |
| **Agentic-R** | FlashRAG + Search-R1 + tevatron; co-trains agent and retriever. | Checkpoint `liuwenhan/Agentic-R_e5` and its input format `query: <Q> [SEP] <sub-query>` (`FlashRAG/flashrag/pipeline/reasoning_pipeline.py`). Their 7B agent is RQ4 agent B4. |
| **LRAT** | Retriever training from agent trajectories (SIGIR 2026). | Checkpoints `Yuqi-Zhou/LRAT-multilingual-e5-large`, `LRAT-Qwen3-Embedding-0.6B`; the "all trajectories" label baseline C1′; the released `LRAT-Train` trajectories (Phase 2). |
| **ITER** | History-conditioned retriever (Qwen3-Embedding fine-tunes) with redundancy negatives. | Checkpoints `ielabgroup/ITER-Qwen3-Embedding-{0.6B,4B}`; the i0–i7 query "ladder" (`docs/query_representations.md`) as the reference for our `+ past sub-queries` and `+ reasoning` conditions. |
| **AgentIR** | Reasoning-aware retriever (Qwen3-4B embedder). | Checkpoint `Tevatron/AgentIR-4B` and its instruction prefix; the `Reasoning: … Query: …` input is our AgentIR-style condition. |
| **EarlyKnowledgeAlignment (EKA)** | Graph-R1 fork: retrieve top-k passages before planning. | Ablation idea only (`get_knowledge.py`); trivial to replay on our corpus. |
| **DRAGIN** | Attention-based dynamic RAG. | Reference for attention-weighted query formulation (our φ). |
| **HAConvDR** | History-aware conversational DR. | The rule "keep a history turn only if it improves retrieval" = our oracle selection row. |
| **FiD** | Fusion-in-Decoder + reader→retriever distillation. | The idea that reader cross-attention is a relevance label (our C4). |
| **BrowseComp-Plus** | Deep-research benchmark with fixed corpus. | Phase 2 benchmark (`Tevatron/browsecomp-plus`). |
| **FlashRAG** | RAG toolkit; hosts wiki-18 and standard QA dumps. | Phase 2 corpora (`RUC-NLPIR/FlashRAG_datasets`). |

**How to read an upstream repo quickly**: open its README for the environment recipe, then the one file we
cite in the table above. Do not try to install their environments on a Mac; use ours.

---

## 4. Our package: `src/earned_retrieval` (≈2,000 lines)

Everything is reachable through the `er` CLI (`src/earned_retrieval/cli.py`) or `python -m earned_retrieval.<module>`.

### `device.py`
`get_device()` → cuda / mps / cpu (override with `ER_DEVICE`); `get_dtype()` → bf16 on CUDA/MPS, fp32 on CPU.
Every other module calls these; nothing else in the package mentions CUDA.

### `data/build_corpus.py` — `er build-data`
Samples 1,500 train / 500 test questions per dataset (seed 0), writes `corpus.jsonl` (Search-R1 format),
`train/test.jsonl` with `gold_ids` and `candidate_ids`, and veRL-style parquet. Passage id = sha1(title+text)[:16]
so shared paragraphs dedupe and gold ids point straight into the corpus. `merge_corpora` makes `union/`.

### `retrieval/`
- `encoders.py` — `REGISTRY` of released dense retrievers (`e5`, `agentic-r`, `critic-embed`, `lrat-e5`,
  `lrat-qwen3`, `iter-0.6b`, `iter-4b`, `agentir`), each with its own prefix, pooling, max length and, for
  Critic-Embed, the extra projection. `DenseEncoder.format_query()` implements the per-model input format and
  the Table 1(c) input conditions (past sub-queries, reasoning). This is the file to extend for a new retriever.
- `index.py` — `BM25Index` (bm25s, no Java) and `DenseIndex` (passage embeddings cached as `.npy`, exact
  inner-product search with torch on the chosen device; also writes a faiss-cpu Flat index for upstream code).
  `exclude=` implements the hard M_t penalty (skip already-read passages).
- `server.py` — FastAPI `POST /retrieve` with the Search-R1 request schema plus optional `questions`,
  `reasonings`, `past_queries`, `exclude_ids`. `er serve --retriever e5` lets any upstream driver use our corpus.

### `agent/searchr1.py` — `er rollout`
Port of `Search-R1/infer.py`: builds the prompt (chat template), generates until `</search>` (string-level
stop), retrieves top-k, appends `<information>…</information>`, repeats up to `max_turns`, extracts
`<answer>`. Logs a `Trajectory` per question: every turn's reasoning, sub-query, retrieved ids, the final
answer, and the raw text (needed by the attention pass). `history_mode` and `exclude_read` select the
Table 1(c) input conditions; `--adapter` plugs a trained adapter into query encoding. Output resumes per qid.
`--chunk <name>` runs one question chunk (downloadable_files/chunks) into `results/chunks/<name>/`; every record
carries machine / device / engine / commit. `--workers N` runs N questions concurrently on a server engine.

### `agent/engines.py` — `--engine transformers | openai | mlx`
The only engine-specific code: `generate(prompt) -> (text, hit_eos)`. `transformers` is HF `generate()` with the
string-level stop; `openai` posts the templated prompt to any `/v1/completions` server (vllm-metal on a Mac via
`scripts/serve_agent_vllm_metal.sh`, vLLM on CUDA) with the same stop strings; `mlx` streams from mlx-lm
(`scripts/convert_agent_mlx.sh` makes the bf16 folder). Same weights, greedy everywhere; see docs/SPEED_ON_MAC.md §5
for the agreement numbers and the one-engine-per-table rule.

### `eval/metrics.py` — `er evaluate`
EM/F1 with Search-R1 normalisation; gold recall per turn and per trajectory; correct-but-unsupported rate;
`label_trajectory()` = faithful / lucky / wrong (the RQ1 definition, δ=1.0 by default); `summarize()`;
`paired_bootstrap()`.

### `attention/` — E1 (RQ3), written for the proposal's "one teacher-forced pass with hooks"
- `spans.py` maps the raw trajectory text to token spans: question, each turn's reasoning, sub-query,
  the `<information>` block and each `Doc i` inside it, the next-step tokens after the block, and the history s_t.
- `teacher_forced.py` loads the agent with eager attention, hooks every (or the last N) decoder layers, and
  reduces attention in the hook: next-step tokens → each passage gives `a_t(d)`; sub-query tokens → history
  tokens gives φ (per-item sums and top-64 tokens). Never keeps a full attention matrix.
- `analysis.py` computes lucky share, AUC of raw and position-debiased `a_t` against gold membership, a
  shuffled control and a rank-1 heuristic, and prints the E1 go/no-go verdict.

### `adapter/` — E2 (RQ1, RQ3)
- `model.py` `ResidualAdapter`: q' = normalize(q + B(A q)), rank 16, B zero-init (24,576 params).
- `labels.py` builds (query, positives, negatives) pairs from train trajectories under C1, C1′ (`C1p`), C2,
  C3 (+ lucky negatives), C4 (attention labels), size-matched across conditions.
- `train.py` caches E5 query embeddings, trains with InfoNCE on CPU (minutes), three seeds, and reports
  replayed gold recall@3 before/after on the test trajectories' sub-queries and on raw test questions.

### `history/replay.py` — E3 (RQ2)
Replays every logged test turn under: sub-query only | + past sub-queries | + reasoning | + φ (attention
tokens) | + φ + M_t penalty | shuffled-attention control | oracle (greedy HAConvDR rule). Retrieval metrics
only, for any retriever in the registry. Writes a metrics json and a markdown table per (dataset, retriever).

### `cli.py`
`er info | build-data | build-index | serve | rollout | retrieval-eval | evaluate | download-models`.
`retrieval-eval` is the agent-free sanity row (raw question as query) used in the report.

---

## 5. Data (details in `docs/DATA.md`)

| | HotpotQA | MuSiQue |
|---|---|---|
| source | `hotpotqa/hotpot_qa` distractor | `dgslibisey/MuSiQue` (answerable) |
| questions | 1,500 train / 500 test | 1,500 train / 500 test |
| paragraphs per question | 10 (2 gold) | 20 (2–4 gold) |
| unique passages | 19,338 | 25,384 |

Union corpus: 44,666 passages (the proposal's "~60K" was a pre-dedup estimate). One shared index serves both
benchmarks; distractors of every sampled question are in it, so retrieval is genuinely hard.

---

## 6. How to run things

```bash
bash scripts/setup_env.sh              # uv + venv; `er info` prints the device
uv run er build-data                   # ~3 min
uv run er download-models              # agent (6 GB) + three retrievers
uv run er build-index --retriever bm25 # 40 s
uv run er build-index --retriever e5   # ~18 min on an M-series Mac, ~1 min on a GPU
uv run er retrieval-eval --retriever e5 --dataset hotpotqa
uv run er rollout --dataset hotpotqa --retriever e5 --limit 20     # ~1 min/question on MPS
uv run er evaluate results/baselines/hotpotqa_test_e5_subquery.jsonl
LIMIT=100 bash scripts/run_baselines.sh                            # Table 1(a) pilot, all 4 retrievers
bash scripts/experiments/e1_attention.sh                           # then e2, e3, e4, rq4
```

Tips: set `HF_HUB_OFFLINE=1` once models are cached (avoids a Hugging Face download-lock hang seen on the Mac);
`LIMIT=n` keeps any script to n questions; rollouts resume from their jsonl, so a stopped run loses nothing;
on a CUDA box add `--extra cuda` to `uv sync` for vLLM (not yet wired into the loop; Transformers path works
everywhere).

---

## 7. How to read results

- `results/baselines/<dataset>_<split>_<retriever>_<mode>[_tag].jsonl` — one trajectory per line.
- `…​.metrics.json` next to it — EM, F1, Rec (per trajectory), Rec_turn, Uns, turns, label counts, lucky share.
- `results/baselines/retrieval_<dataset>_<split>_<retriever>.metrics.json` — retrieval-only recall@k.
- `results/summary.md` — both tables, regenerated by `python scripts/collect_results.py`.
- `results/ours/attention/e1_*.json` — E1 verdict; `results/ours/adapters/*/…metrics.json` — E2;
  `results/ours/history/*.md` — E3 tables.

Current numbers (500 test questions, raw question as query): BM25 recall@3 0.615 (HotpotQA) / 0.351 (MuSiQue);
E5 0.782 / 0.349. Agent pilots on 3 questions only; see the report.

---

## 8. What is open

1. Agentic-R and Critic-Embed indexes and the 100-question (then 500) Table 1(a) runs: `scripts/run_baselines.sh`.
2. E1 on the 3,000 train questions (needs a GPU for time; code is ready).
3. Live attention-selected history inside `er rollout` (E4 "ours" row); the offline E3 version exists.
4. vLLM fast path for CUDA rollouts (optional; would cut E1 from days to hours).
5. Report Section 6 (team assignments) is a placeholder to edit.
