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

*Engine-independent. v2 corpus: n = 2,000 test questions per dataset, 122,003 passages (`union-n122003-724357a3`),
measured 31 Oct 2026 on the Mac (`er retrieval-eval --topk 10`; `results/baselines/retrieval_<dataset>_test_<retriever>.metrics.json`).
Raw question as query, so the released agent-trajectory retrievers (Agentic-R_e5, Critic-Embed) are off-distribution
here and roughly tie E5; their intended comparison is Table 1a, under the agent's sub-queries. Versus the v1 corpus
(44,666 passages, 500 questions; archived in `results/archive/union-n44666-aa714a82/baselines/`) R@3 is 3–6 points
lower on HotpotQA and 3–6 points lower on MuSiQue, the same corpus-size effect seen in Table 1a.*

| retriever | HotpotQA R@1 | R@3 | R@5 | R@10 | all-gold@3 | MuSiQue R@1 | R@3 | R@5 | R@10 | all-gold@3 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.380 | 0.586 | 0.659 | 0.752 | 0.282 | 0.210 | 0.309 | 0.358 | 0.417 | 0.040 |
| E5-base-v2 | 0.427 | 0.743 | 0.805 | 0.863 | 0.529 | 0.203 | 0.304 | 0.349 | 0.405 | 0.048 |
| Agentic-R_e5 | 0.436 | 0.720 | 0.789 | 0.844 | 0.478 | 0.223 | 0.338 | 0.401 | 0.484 | 0.058 |
| Critic-Embed | 0.434 | 0.721 | 0.775 | 0.832 | 0.496 | 0.205 | 0.318 | 0.378 | 0.449 | 0.057 |
| E5 + rank-16 adapter (best cell of Table 1b) | ? | ? | ? | ? | ? | ? | ? | ? | ? | ? |

<details><summary>v1 corpus block (44,666 passages, n = 500; superseded)</summary>

| retriever | HotpotQA R@1 | R@3 | R@5 | R@10 | all-gold@3 | MuSiQue R@1 | R@3 | R@5 | R@10 | all-gold@3 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.385 | 0.615 | 0.699 | 0.801 | 0.324 | 0.228 | 0.351 | 0.404 | 0.474 | 0.062 |
| E5-base-v2 | 0.438 | 0.782 | 0.839 | 0.894 | 0.600 | 0.227 | 0.349 | 0.401 | 0.465 | 0.078 |
| Agentic-R_e5 | 0.450 | 0.766 | 0.825 | 0.884 | 0.554 | 0.240 | 0.396 | 0.471 | 0.547 | 0.092 |
| Critic-Embed | 0.451 | 0.767 | 0.824 | 0.876 | 0.570 | 0.227 | 0.360 | 0.430 | 0.511 | 0.082 |

</details>

---

## Table 1a. Frozen retrievers under the frozen agent (live rollouts)

*Engine: vLLM OpenAI-compatible server, bf16, greedy — vllm-metal on the Mac, vLLM-CUDA on the RTX 3070 laptop (WSL2);
batching: `--max-num-seqs 8`, `--workers 8`, `--max-model-len 8192`; n = 2,000 test questions per dataset on the v2
corpus (122,003 passages, `union-n122003-724357a3`); machine mix: Mac 8 chunks (c1–c4 of both datasets) + laptop 24
chunks (ext c01–c12 of both), overlap slices run by both; greedy ⇒ 1 run + the engine-variance block below.
"±" = 95 % half-width (normal approximation, per cell). Rows filled 30 Oct 2026 (21:20 EDT, 16,000 / 16,000 trajectories) from `results/aggregated/TABLE1a.md`
(`scripts/aggregate_chunks.py`); audit `results/bench/audit_v2_all.txt`, 0 fail. The two n columns give the questions
in each cell; "s/q" is wall-clock seconds per trajectory with 8 in flight, Mac / laptop (HotpotQA cell).*

| retriever | input | HotpotQA n | EM ± | F1 | Rec. ± | Full | Uns.↓ | lucky/correct | Turns | MuSiQue n | EM ± | F1 | Rec. ± | Full | Uns.↓ | lucky/correct | Turns | s/q Mac / laptop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | qₜ | 2,000 | 0.436 ± 0.022 | 0.550 | 0.749 ± 0.014 | 0.574 | 0.005 | 0.252 | 2.13 | 2,000 | 0.176 ± 0.017 | 0.246 | 0.456 ± 0.015 | 0.194 | 0.004 | 0.439 | 2.76 | 45 / 9 |
| E5-base-v2 | qₜ | 2,000 | 0.466 ± 0.022 | 0.586 | 0.842 ± 0.012 | 0.718 | 0.002 | 0.134 | 2.00 | 2,000 | 0.193 ± 0.017 | 0.271 | 0.527 ± 0.015 | 0.249 | 0.005 | 0.392 | 2.62 | 42 / 8 |
| Agentic-R_e5 (released) | Q [SEP] qₜ | 2,000 | 0.455 ± 0.022 | 0.583 | 0.847 ± 0.012 | 0.725 | 0.002 | 0.137 | 1.94 | 2,000 | 0.196 ± 0.017 | 0.272 | 0.519 ± 0.015 | 0.242 | 0.005 | 0.407 | 2.53 | 41 / 8 |
| Critic-Embed (released) | instruct + qₜ | 2,000 | 0.458 ± 0.022 | 0.579 | 0.822 ± 0.013 | 0.692 | 0.003 | 0.155 | 1.99 | 2,000 | 0.205 ± 0.018 | 0.290 | 0.525 ± 0.015 | 0.253 | 0.003 | 0.441 | 2.54 | 66 / 10 |
| E5 + reranker (optional row) | qₜ, top-20 → 3 | | ? | ? | ? | ? | ? | ? | ? | | ? | ? | ? | ? | ? | ? | ? | ? |
| **Ours: E5 + best adapter (1b) + best input (1c)** | | | ? | ? | ? | ? | ? | ? | ? | | ? | ? | ? | ? | ? | ? | ? | ? |
| EKA ablation: D₀ + best of ours (1 + 4 calls) | | | ? | ? | ? | ? | ? | ? | ? | | ? | ? | ? | ? | ? | ? | ? | ? |

Source: `results/aggregated/TABLE1a.md` and one `<dataset>_test_<retriever>_subquery.metrics.json` per cell (n, EM, F1,
Rec, Full, Uns, turns, lucky share, half-widths, s/q per machine, chunks present, machines). Ans. = 1.000 in every cell
(the agent always emits an `<answer>` before the turn limit). The report's Table 1 is generated from the same JSON by
`scripts/table1a_tex.py`. Engine-variance line for Table 4: the cross-machine agreement block below (same engine
settings on two kernel stacks; a same-machine repeat is not needed for greedy decoding beyond it).

**Reading (n = 2,000 per cell, 95 % half-width ≈ ±2.2 EM points on HotpotQA, ±1.7 on MuSiQue, ±1.2–1.5 recall points).**
(1) *Dense retrievers earn more evidence at almost the same accuracy:* gold recall rises from 74.9 % (BM25) to 82.2–84.7 % on
HotpotQA and from 45.6 % to 51.9–52.7 % on MuSiQue, i.e. 7–10 and 6–7 points, while the EM gaps are 2–3 points (43.6 → 46.6 on
HotpotQA, 17.6 → 20.5 on MuSiQue), at the edge of the interval. (2) *A large share of correct answers is lucky:* 25.2 % of
BM25's correct HotpotQA answers and 39–44 % of every retriever's correct MuSiQue answers come without all gold passages having
been retrieved (correct with *no* gold passage, Uns., stays below 1 %). This is the RQ1 phenomenon at 3B scale and the input
to the C2/C3 label conditions. (3) *The released agent-trained retrievers do not separate from plain E5 under this agent:*
Agentic-R_e5 and Critic-Embed are within two recall points and about one EM point of E5-base-v2 on both datasets, so the
headroom the adapter must find is above the released checkpoints, not between them. Every row: Ans. = 1.000, 8 workers,
greedy; chunk ownership in `downloadable_files/chunks/CHUNKS.md`; audit `results/bench/audit_v2_all.txt`: 1,517 pass,
173 warn (informational: F6b gold string inside yes/no comparison questions, F7c/F7d malformed close tags written by the
agent), 0 fail over 140 files.

**Published reference points (looked up 30 Oct 2026; absolute numbers are not comparable, the papers retrieve from the
21M-passage 2018 Wikipedia dump, we from the 122,003 gold-complete candidate paragraphs).** Search-R1 (arXiv:2503.09516,
Table 2): Qwen2.5-3B-Instruct PPO + E5, top-3: HotpotQA EM 0.324, MuSiQue 0.103 (ours with E5: 0.466 / 0.193). Agentic-R
(arXiv:2601.11888, Table 1): E5 → Agentic-R under their own 7B PPO agent 41.68 → 45.82 (HotpotQA), 17.74 → 20.27 (MuSiQue);
+3 to +4 under R1-Searcher and SimpleDeepSearcher (ours: 46.6 → 45.5 and 19.3 → 19.6). Critic-R (arXiv:2606.00590,
Tables 2–3): Search-R1 14B GRPO, top-1, stella-400M → Critic-Embed 41.49 → 42.89 EM (HotpotQA), 18.49 → 19.07 (MuSiQue);
Agentic-R there 42.12 / 18.33 (ours vs E5: 46.6 → 45.8 and 19.3 → 20.5). PathRouter (arXiv:2606.16409): the text gives no
shortcut-success percentage; Figure 3 shows the four-route distribution for Qwen2.5-7B-Instruct on six datasets, with the
evidence-overlap threshold θ_P = 0.1 (Table 5); the "42 % / 47 %" quoted in our proposal and report draft were read off that
figure and should be labelled as such. Reading: the published gains of the agent-trained retrievers (+1 to +4 EM over their
base) do not carry over to our frozen 3B agent on the gold-complete corpus (−1.1 to +1.2, inside noise). To judge
Critic-Embed against its own base as its paper does, a plain stella-400M row is still to be run (index build + 4 chunk
rounds; cheap on the laptop).

**Cross-machine agreement on the 50-question overlap slices (Table 4's engine-variance line).** Same code, prompts,
indexes and greedy decoding; Mac = vllm-metal bf16 + MPS query encoders, laptop = vLLM-CUDA bf16 + CPU query encoders.
Per-question agreement is 74–90 % on EM and 68–96 % on trajectory recall, i.e. greedy decoding diverges on roughly one
trajectory in six across the two kernel stacks; the per-machine means differ by 0–8 EM points and ≤ 6 recall points, in
both directions and inside the n = 50 noise (±13 EM points), so cells that mix the two machines are not biased.

| dataset | run | machines | questions run by both | EM Mac / laptop | Rec. Mac / laptop | EM agreement | Rec agreement | mean \|EM Δ\| |
|---|---|---|---|---|---|---|---|---|
| hotpotqa | agentic-r_subquery | Mac / laptop | 50 | 0.46 / 0.46 | 0.830 / 0.850 | 0.880 | 0.960 | 0.120 |
| hotpotqa | bm25_subquery | Mac / laptop | 50 | 0.46 / 0.44 | 0.790 / 0.770 | 0.820 | 0.820 | 0.180 |
| hotpotqa | critic-embed_subquery | Mac / laptop | 50 | 0.46 / 0.52 | 0.790 / 0.850 | 0.900 | 0.860 | 0.100 |
| hotpotqa | e5_subquery | Mac / laptop | 50 | 0.48 / 0.46 | 0.840 / 0.840 | 0.820 | 0.880 | 0.180 |
| musique | agentic-r_subquery | Mac / laptop | 50 | 0.30 / 0.26 | 0.622 / 0.645 | 0.840 | 0.680 | 0.160 |
| musique | bm25_subquery | Mac / laptop | 50 | 0.30 / 0.22 | 0.553 / 0.552 | 0.880 | 0.820 | 0.120 |
| musique | critic-embed_subquery | Mac / laptop | 50 | 0.22 / 0.24 | 0.610 / 0.575 | 0.900 | 0.780 | 0.100 |
| musique | e5_subquery | Mac / laptop | 50 | 0.24 / 0.30 | 0.660 / 0.625 | 0.740 | 0.760 | 0.260 |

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

*Label mix measured 31 Oct 2026 from the E5 train-split rollouts (`results/aggregated/<ds>_train_e5_subquery.metrics.json`; engine vLLM-CUDA bf16 on the RTX 3070 laptop, 8 workers; audit `results/bench/audit_v2_train_e5.txt`: 0 fail). n = 5,000 train questions per dataset with E5. Attention rows measured 2 Nov 2026 from the teacher-forced pass on the same trajectories (`results/ours/attention/e1_<ds>_e5.json`; `teacher_forced.py --impl rows`, transformers bf16 on the RTX 3070 laptop; proposal §3.4 conventions: $J_t$ = first 128 post-read reasoning tokens, rows $u_k-1$; depth and $\eta$ chosen on the 200-question dev split, numbers on the remaining questions; 1,000-resample question-level bootstrap).*

| | HotpotQA | MuSiQue |
|---|---|---|
| trajectories | 5,000 | 5,000 |
| search turns (pairs) | 9,559 | 12,432 |
| EM = 1 | 59.1 % | 29.0 % |
| EM = 1 ∧ Rec = 1 ("correct with full coverage") | 49.3 % | 21.1 % |
| EM = 1 ∧ Rec < 1 ("correct without support", lucky) | 9.7 % | 7.9 % |
| Uns-cond (lucky / correct) | 16.5 % | 27.1 % |
| EM = 0 ∧ Rec = 1 (evidence-present failure) | 21.2 % | 18.9 % |
| EM = 0 ∧ Rec < 1 (joint failure) | 19.7 % | 52.1 % |
| chosen depth / η (dev, 200 q) | L24 / η = 1 | L24 / η = 1 |
| eval questions / mixed steps | 4,789 / 8,192 | 4,792 / 8,265 |
| within-step AUC of post-read attention aₜ(d) vs gold (proposal criterion) [95 % CI] | 0.754 [0.745–0.762] | 0.713 [0.704–0.721] |
| within-step AUC, retriever rank (−slot) [95 % CI] | 0.880 [0.874–0.887] | 0.840 [0.833–0.848] |
| within-step AUC, shuffled-within-step control | 0.500 | 0.505 |
| pooled AUC, raw aₜ(d) | 0.721 | 0.688 |
| pooled AUC, position-adjusted (per-slot mean removed) [95 % CI] | 0.637 [0.631–0.644] | 0.629 [0.623–0.636] |
| pooled AUC, shuffled-within-step control | 0.546 | 0.551 |
| pooled AUC, rank-1 heuristic | 0.767 | 0.764 |

Go/no-go (proposal §3.4 / §5.2): lucky ≥ 5 % and within-step AUC of aₜ(d) clearly > 0.5 (CI excludes 0.5). **Both met on both datasets → go.**

Lucky criterion met (9.7 % / 7.9 % of all trajectories; 16.5 % / 27.1 % of correct ones), so the C1 vs C2 pools differ by a usable margin: C2 keeps 2,465 (HotpotQA) and 1,055 (MuSiQue) of the 2,955 / 1,450 correct trajectories. Attention criterion met: on held-out questions the post-read attention mass of layer 24 (⌊2L/3⌋), length-normalised (η = 1), ranks the gold passage above a non-gold one in the same step with AUC 0.754 / 0.713, the within-step shuffled control sits at 0.50, and the dev split picks the same depth and η on both datasets (layer 18 is at or below chance, layer 12 barely above it). Caveat for the write-up: the retriever's own rank is a stronger gold detector within a step (0.880 / 0.840); the pooled position-adjusted AUC of 0.637 / 0.629 is the evidence that attention carries information beyond rank. Whether that extra information helps as a training label is what E2 (C3/C4) tests.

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
