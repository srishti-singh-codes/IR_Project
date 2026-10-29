# Results tables: templates for every baseline and experiment

Every number in these tables is produced by us, on our corpus, with the settings in `configs/phase1.yaml`
(agent = Search-R1 3B-it PPO v0.3, bf16, greedy, k = 3, ≤ 4 searches, 512 new tokens per turn). Each table
states its **engine and batching setting** once in the caption; rows inside one table never mix engines.
"±" is a 95 % paired-bootstrap interval over questions (2,000 resamples); "n" is the number of test questions.
Fill-in cells are "?". `scripts/collect_results.py` emits Tables 0 and 1a automatically from `results/`.

Column definitions used throughout:

| column | definition |
|---|---|
| EM | exact match of the agent's answer after SQuAD normalisation, averaged over questions |
| F1 | token F1 of answer vs. gold, best over gold aliases |
| Rec. | gold-passage recall per trajectory: \|∪ₜ Dₜ ∩ G_Q\| / \|G_Q\| |
| Rec@turn | same, per search turn, averaged over turns |
| Full | fraction of questions with Rec. = 1 (all gold passages seen) |
| Uns. ↓ | correct-but-unsupported: EM = 1 and Rec. = 0 |
| Uns-cond ↓ | #{EM = 1, Rec. < 1} / #{EM = 1} (PathRouter-style shortcut share among correct) |
| Turns | searches per question |
| Ans. | fraction of questions with an `<answer>` before the turn limit |
| s/q | wall-clock seconds per trajectory (engine and batching in caption) |

---

## Table 0. Retrieval-only sanity rows (no agent; raw question as query)

*Engine-independent. v1 build: n = 500 per dataset, 44,666-passage corpus (to be re-measured on the v2 corpus). Measured 27–29 Oct 2026; raw question as query, so the released agent-trajectory retrievers (Agentic-R_e5, Critic-Embed) are off-distribution here and roughly tie E5. Their intended comparison is Table 1a, under the agent's sub-queries.*

| retriever | HotpotQA R@1 | R@3 | R@5 | R@10 | all-gold@3 | MuSiQue R@1 | R@3 | R@5 | R@10 | all-gold@3 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.385 | 0.615 | 0.699 | 0.801 | 0.324 | 0.228 | 0.351 | 0.404 | 0.474 | 0.062 |
| E5-base-v2 | 0.438 | 0.782 | 0.839 | 0.894 | 0.600 | 0.227 | 0.349 | 0.401 | 0.465 | 0.078 |
| Agentic-R_e5 | 0.450 | 0.766 | 0.825 | 0.884 | 0.554 | 0.240 | 0.396 | 0.471 | 0.547 | 0.092 |
| Critic-Embed | 0.451 | 0.767 | 0.824 | 0.876 | 0.570 | 0.227 | 0.360 | 0.430 | 0.511 | 0.082 |
| E5 + rank-16 adapter (best cell of Table 1b) | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |

---

## Table 1a. Frozen retrievers under the frozen agent (live rollouts)

*Engine: ___ ; batching: ___ ; n = 500 per dataset; 3 seeds where sampling is used (greedy ⇒ 1 run + engine-variance note).*

| retriever | input | HotpotQA EM | F1 | Rec. | Full | Uns.↓ | Turns | MuSiQue EM | F1 | Rec. | Full | Uns.↓ | Turns | s/q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | qₜ | ? ± ? | ? | ? ± ? | ? | ? | ? | ? ± ? | ? | ? ± ? | ? | ? | ? | ? |
| E5-base-v2 | qₜ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Agentic-R_e5 (released) | Q [SEP] qₜ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| Critic-Embed (released) | instruct + qₜ | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| E5 + reranker (optional row) | qₜ, top-20 → 3 | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| **Ours: E5 + best adapter (1b) + best input (1c)** | | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |
| EKA ablation: D₀ + best of ours (1 + 4 calls) | | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |

Source: `results/aggregated/TABLE1a.md` from `scripts/aggregate_chunks.py` (merged chunk runs, with coverage and machine mix). Also report (below the table): Ans. per row; the engine-variance line "same engine, repeated run on 100 questions: EM Δ = ?, Rec Δ = ?".

---


### Table 1a, preliminary (v1 corpus, 44,666 passages; superseded by the v2 build): chunk 1 of 4, 125 test questions per dataset, 29 Oct

*Engine: vllm-metal bf16, `--max-num-seqs 8`, `--workers 8`; one machine (M-series Mac); commit 231c838–0f5c583 (logging-only
changes between). Source: `results/aggregated/TABLE1a.md` (merged by `scripts/aggregate_chunks.py`); audit:
`results/bench/audit_all_chunks.txt` (206 pass, 0 fail). ± not yet computed: with n = 125 a 5-point EM gap is inside
the noise (docs/IDEAS.md power table); these rows fix the pipeline, the full 500-question rows come from chunks 2–4.*

| retriever | HotpotQA EM | F1 | Rec. | Uns.↓ | lucky/correct | Turns | MuSiQue EM | F1 | Rec. | Uns.↓ | lucky/correct | Turns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.464 | 0.584 | 0.792 | 0.008 | 0.241 | 2.10 | 0.264 | 0.317 | 0.533 | 0.000 | 0.212 | 2.80 |
| E5-base-v2 | 0.480 | 0.608 | 0.876 | 0.000 | 0.117 | 1.93 | 0.216 | 0.312 | 0.637 | 0.000 | 0.333 | 2.54 |
| Agentic-R_e5 (released) | 0.520 | 0.659 | 0.916 | 0.000 | 0.123 | 1.90 | 0.216 | 0.298 | 0.648 | 0.000 | 0.259 | 2.42 |
| Critic-Embed (released) | 0.456 | 0.574 | 0.840 | 0.008 | 0.158 | 1.94 | 0.248 | 0.321 | 0.624 | 0.000 | 0.290 | 2.46 |

Reading (125 questions, so directional only): on HotpotQA the dense retrievers raise gold recall over BM25 by 5–12 points
and Agentic-R_e5 leads EM; on MuSiQue every dense retriever raises recall by 9–12 points yet none beats BM25's EM, and
21–33 % of correct answers are "lucky" (correct without full evidence). That gap between evidence and answers is the
RQ1 phenomenon the proposal predicts; the 500-question rows will say whether it holds outside the noise.

---

## Table 1b. Query-adapter label conditions (RQ1, RQ3) — replay on logged test trajectories

*Engine for the logged trajectories: ___ . Adapter: rank 16, 3 seeds, size-matched to the smallest cell (n_pairs = ?). Metric = gold recall when each logged sub-query is re-embedded through the adapter and top-3 is re-retrieved from the frozen E5 index. Last two columns: live rollout for the cells marked †.*

| eligibility | target | pairs | HotpotQA Rec@turn | Rec. | raw-Q R@3 | MuSiQue Rec@turn | Rec. | raw-Q R@3 | live EM † | live Uns.↓ † |
|---|---|---|---|---|---|---|---|---|---|---|
| identity (no adapter) | — | 0 | ? | ? | 0.782 | ? | ? | 0.349 | ? | ? |
| All (C1′) | exposure | ? | ? ± ? | ? ± ? | ? | ? | ? | ? | | |
| Correct, EM = 1 (C1) | exposure | ? | ? | ? | ? | ? | ? | ? | | |
| Evidence, EM = 1 ∧ Rec = 1 (C2) | exposure | ? | ? | ? | ? | ? | ? | ? | † ? | † ? |
| Evidence + audited lucky negatives (C3, if audit passes) | exposure | ? | ? | ? | ? | ? | ? | ? | | |
| Evidence | attention (C4) | ? | ? | ? | ? | ? | ? | ? | † ? | † ? |
| All | attention | ? | ? | ? | ? | ? | ? | ? | | |
| gold-positive reference (headroom) | gold | ? | ? | ? | ? | ? | ? | ? | | |

Contrasts to report with CIs: Correct vs Evidence (filtering), All vs Correct (LRAT claim), Evidence/exposure vs Evidence/attention (attention targets), Evidence vs gold reference (headroom).

---

## Table 1c. Retriever input conditions (RQ2) — replay, no training

*Engine for the logged trajectories: ___ . Same frozen retriever per block; input budget matched (≤ 96 added tokens).*

| retriever input | HotpotQA Rec@turn | Rec. | new-gold rate | MuSiQue Rec@turn | Rec. | new-gold rate |
|---|---|---|---|---|---|---|
| qₜ only | ? | ? | ? | ? | ? | ? |
| Q ⊕ qₜ (Agentic-R style) | ? | ? | ? | ? | ? | ? |
| rₜ ⊕ qₜ (AgentIR style) | ? | ? | ? | ? | ? | ? |
| previous sub-queries ⊕ qₜ (ITER style) | ? | ? | ? | ? | ? | ? |
| most-recent 64 tokens ⊕ qₜ | ? | ? | ? | ? | ? | ? |
| random 64 history tokens ⊕ qₜ (control) | ? | ? | ? | ? | ? | ? |
| shuffled-attention selection ⊕ qₜ (control) | ? | ? | ? | ? | ? | ? |
| DRAGIN-style attention selection ⊕ qₜ | ? | ? | ? | ? | ? | ? |
| **φ(sₜ) attention-selected ⊕ qₜ** | ? | ? | ? | ? | ? | ? |
| **φ(sₜ) ⊕ qₜ + Mₜ penalty (λ = ?)** | ? | ? | ? | ? | ? | ? |
| oracle selection (HAConvDR rule; upper bound) | ? | ? | ? | ? | ? | ? |

One block each for retriever = E5, Agentic-R_e5, Critic-Embed (to show the selection is retriever-agnostic); BM25 block optional.

---

## Table 2. E1 go/no-go: trajectory label mix and attention signal (train split)

*Engine: ___ ; n = 1,500 train questions per dataset with E5.*

| | HotpotQA | MuSiQue |
|---|---|---|
| trajectories | 1,500 | 1,500 |
| search turns (pairs) | ? | ? |
| EM = 1 | ? % | ? % |
| EM = 1 ∧ Rec = 1 ("correct with full coverage") | ? % | ? % |
| EM = 1 ∧ Rec < 1 ("correct without support", lucky) | ? % | ? % |
| Uns-cond (lucky / correct) | ? % | ? % |
| EM = 0 ∧ Rec = 1 (evidence-present failure) | ? % | ? % |
| EM = 0 ∧ Rec < 1 (joint failure) | ? % | ? % |
| AUC of post-read attention aₜ(d) vs gold (raw) | ? | ? |
| AUC position-adjusted | ? | ? |
| AUC shuffled-within-turn control | ≈ 0.50 | ≈ 0.50 |
| AUC rank-1 heuristic | ? | ? |
| within-question AUC (mean over turns) | ? | ? |

Go/no-go: lucky ≥ 5 % and position-adjusted AUC clearly > 0.5 (CI excludes 0.5).

---

## Table 3. RQ4 policy-shift pilot

*Adapter trained on agent A's trajectories; evaluated under agents B. Replay rows use B's own logged trajectories.*

| agent | retriever | HotpotQA Rec. (replay) | EM (live) | Rec. (live) | Uns.↓ | MuSiQue Rec. (replay) | EM (live) | Rec. (live) | Uns.↓ |
|---|---|---|---|---|---|---|---|---|---|
| A: 3B-it PPO | E5 | ? | ? | ? | ? | ? | ? | ? | ? |
| A | E5 + A-adapter | ? | ? | ? | ? | ? | ? | ? | ? |
| B1: 3B-it GRPO | E5 | ? | ? | ? | ? | ? | ? | ? | ? |
| B1 | E5 + A-adapter | ? | ? | ? | ? | ? | ? | ? | ? |
| B1 | Agentic-R_e5 | ? | ? | ? | ? | ? | ? | ? | ? |
| B1 | Critic-Embed | ? | ? | ? | ? | ? | ? | ? | ? |
| B2: 3B base PPO | (same four rows) | | | | | | | | |
| B3: 7B PPO (GPU) | (same four rows) | | | | | | | | |

---

## Table 4. Cost and reproducibility

| item | value |
|---|---|
| engine for Table 1a / RQ4 live rows | ? (Transformers-MPS / MLX / vllm-metal / vLLM-CUDA) |
| batching setting | ? |
| s per trajectory (mean, median) | ? |
| trajectories per GPU-hour | ? |
| total agent runs (train + test + live) | ? |
| attention pass: s per trajectory, peak memory | ? |
| adapter training: minutes per cell per seed | ? |
| same-engine repeat on 100 questions: EM Δ, Rec Δ, first-query agreement | ? |
| cross-engine (Transformers vs MLX) on 100 questions: EM Δ, Rec Δ | ? |

---

## Table 5. Engine comparison (29 Oct, 20 HotpotQA test questions, E5, greedy; `scripts/bench/engine_agreement.sh`)

| engine (`--engine`) | wall-clock s/q | EM | Rec. | answer = Transformers | first query = | whole path = |
|---|---|---|---|---|---|---|
| Transformers on MPS (reference) | 42.3 | 0.750 | 0.925 | — | — | — |
| MLX bf16, in-process | 13.9 | 0.750 | 0.925 | 0.80 | 0.45 | 0.20 |
| vllm-metal bf16, 1 worker | 15.2 | 0.650 | 0.925 | 0.80 | 0.60 | 0.30 |
| **vllm-metal bf16, 8 workers (chunk default)** | **5.8** | 0.800 | 0.925 | 0.75 | 0.70 | 0.35 |

Earlier 12-question run (28 Oct): first-query agreement 5/12 (MLX) and 7/12 (vllm-metal), EM agreement 12/12 and 11/12.
