# Earned, Not Lucky: Evidence-, History-, and Attention-Aware Retrieval for Frozen Search Agents

UMass Amherst CS 646 (Fall 2026) course project — Srishti Singh, Srijan Kumar Dubey, Tanush Mohindra, Vaibhav Kumar, Yuan-Jhe Yin.

This repository tracks everything for the project: the research record (papers, notes), the baselines we re-run,
our own implementation, and results. Proposal: [research/papers/IR_Project_Proposal.pdf](research/papers/IR_Project_Proposal.pdf).

**All code under `src/` runs on macOS (Apple Silicon / MPS), NVIDIA CUDA, and CPU** — the device is auto-detected
(`ER_DEVICE=cuda|mps|cpu` overrides). The upstream baseline repositories in `third_party/` are CUDA-only as
released (vLLM / faiss-gpu / flash-attn); we reproduce their *retrievers and evaluation protocol* through our
own device-agnostic code and keep the originals pinned as submodules for reference runs on a GPU box.

## Layout

| Path | What |
|---|---|
| `research/papers/` | Proposal, milestone requirements, downloaded papers |
| `research/notes/` | Reading notes, related-work table ([papers.md](research/notes/papers.md)) |
| `docs/START_HERE.md` | **New teammate?** Five-day on-ramp: concepts, papers in order, run the code, pick a task |
| `docs/GUIDE.md` | What was built, how to read every codebase and module |
| `docs/BASELINES_EXPLAINED.md` | Baselines from zero: the story, datasets, retrievers, measurements, exact steps |
| `docs/SPEED_ON_MAC.md` | Measured engine speeds on the Mac (Transformers vs MLX vs vllm-metal), parity, what upstream code can run |
| `docs/IDEAS.md` | Ideas and decisions log (engines, sample sizes, splitting work, quantization) |
| `docs/TABLES.md` | Templates for every results table (0, 1a, 1b, 1c, E1, RQ4, cost, engines) |
| `docs/RQ1.md` | RQ1 in depth: theory, data, baselines, code changes, borrowed pieces |
| `docs/BASELINES.md` | Every cited repo: what it is, which Table-1 row it backs, how to run it (Mac vs CUDA) |
| `docs/DATA.md` | Dataset construction (Graph-R1 setting), formats, statistics |
| `third_party/` | 13 upstream repos as git submodules (pinned commits) |
| `src/earned_retrieval/` | Our package (`er` CLI): data, retrieval, agent rollouts, metrics, + RQ modules |
| `scripts/` | `setup_env.sh`, `run_baselines.sh`, `run_chunk.sh` (chunk queue), `chunk_status.py`, `make_chunks.py`, `aggregate_chunks.py`, `downloadables.py`, `serve_agent_vllm_metal.sh`, `convert_agent_mlx.sh`, `collect_results.py`, `experiments/{e1..e4,rq4,phase2}` |
| `report/milestone1/` | Milestone 1 report source + PDF |
| `configs/phase1.yaml` | Phase 1 settings from the proposal |
| `downloadable_files/` | Built once, shared via Drive: `data/<dataset>/{corpus,train,test}.jsonl`, `indexes/union/<unique name>`, `chunks/` (question chunks per person), `MANIFEST.json` (sha256). [How-to](downloadable_files/README.md) |
| `to_export/` | Staging for Drive uploads after a run (git-ignored; see `UPLOAD.md` inside) |
| `results/baselines/`, `results/ours/` | Trajectory logs (ignored) + `*.metrics.json` and `summary.md` (tracked) |

## Quick start

```bash
git clone --recurse-submodules <this repo> && cd IR_Project
bash scripts/setup_env.sh            # macOS or Linux; add --cuda on an NVIDIA box to also install vLLM
uv run er download-models            # Search-R1 3B-it v0.3 (agent), e5-base-v2, Agentic-R_e5, Critic-Embed
# EITHER download the built data + indexes from the team Drive (downloadable_files/README.md):
uv run python scripts/downloadables.py unpack ~/Downloads/ir_files     # extracts + sha256-verifies
# OR build them yourself (~20 min per dense index on an M-series Mac):
uv run er build-data --n-train 5000 --n-test 2000   # HotpotQA + MuSiQue (v2 sizes); union corpus of their candidates
uv run er build-index --retriever e5 # also: bm25, agentic-r, critic-embed
uv run er rollout --dataset hotpotqa --retriever e5 --limit 20   # smoke test
uv run er rollout --chunk hotpotqa-test-c1of4-ac2940 --retriever e5   # your share of the test set (chunks/CHUNKS.md)
# Mac, 3-5x faster: serve the agent with vllm-metal and run 8 questions at once (docs/SPEED_ON_MAC.md §5)
OWNER=<your name in chunks/CHUNKS.md> bash scripts/run_chunk.sh    # queue of your chunks, all four retrievers;
                                                                    # starts the vllm-metal server itself, 8 questions at once
uv run python scripts/chunk_status.py                               # progress of every chunk
uv run python scripts/aggregate_chunks.py                             # merge everyone's chunks → results/aggregated/
```

`uv run er serve --retriever e5` starts a Search-R1-compatible `POST /retrieve` server on :8000, so the
upstream Search-R1 / Critic-R / Agentic-R inference drivers can be pointed at our corpus unchanged.

## Phase 1 pipeline (proposal Table 1 / Table 2)

| Module | Experiment | Status |
|---|---|---|
| `data/build_corpus.py` | corpus + splits in the Graph-R1 setting | done |
| `retrieval/` | BM25, E5-base-v2, Agentic-R, Critic-Embed, (AgentIR) — Table 1(a) | done |
| `agent/searchr1.py` | frozen Search-R1 rollouts with trajectory logging, history modes, M_t exclusion | done |
| `eval/metrics.py` | EM, F1, gold recall, unsupported rate, faithful/lucky labels, paired bootstrap | done |
| `attention/` | E1: teacher-forced attention pass → a_t(d), φ(s_t); AUC / lucky-share analysis | done (tested on pilot) |
| `adapter/` | E2: rank-16 residual adapter, label conditions C1, C1′, C2, C3, C4 — Table 1(b) | done (tested on pilot) |
| `history/` | E3: input conditions replayed on logged traces, oracle, shuffled control — Table 1(c) | done (tested on pilot) |
| `scripts/experiments/` | E1–E4 + RQ4 + Phase 2 data runners (`LIMIT=n` for pilots) | done |
| `report/milestone1/` | Milestone 1 report (ACM sigconf, `tectonic main.tex`) | done |

**Team hub (shared notes, PDFs, rendered docs):** https://claude.ai/artifact/XGQ8F46dHdcwBxbi2DRCqE#notes · **Tutorial PDF** (maths, papers, freezing analysis): [docs/tutorial/main.pdf](docs/tutorial/main.pdf) · docs site: `mkdocs serve`.

Full experiment plan with commands: [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md). Checkpoints reused: [configs/checkpoints.yaml](configs/checkpoints.yaml).

## Compute notes

* Search-R1 3B-it in bf16 is ~6.2 GB; it runs on a 16 GB Apple Silicon Mac (MPS) at roughly 0.5–1 min per
  question with greedy decoding, and far faster with vLLM on CUDA (`--extra cuda`).
* All retrievers index the 60K corpus in minutes on CPU/MPS; dense search is exact (torch matmul), no faiss-gpu.
