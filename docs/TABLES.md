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

## Table 1a-E4. Our configurations, live rollouts (E4)

*Measured 5 Dec 2026 on the RTX 3070 laptop (vLLM bf16, 8 workers, same settings as Table 1a), 2,000 test questions per run; adapters are seed 0 of Table 1b's sub-query condition. Generated by `scripts/compare_live.py` (`results/aggregated/TABLE_E4.md`): each cell is the mean and the paired difference to `e5_subquery` with a 95 % bootstrap interval over questions. The baseline row is Table 1a's E5 row, of which the Mac ran 5 of the 16 HotpotQA chunks (625 questions) and 4 of the 16 MuSiQue chunks (500 questions); the same agent on the two machines disagrees on about one question in six, so differences under about 2 EM points against it are weak evidence.*

### hotpotqa (test) — live runs against `e5_subquery`

| run | n (paired) | EM | Δ EM | F1 | Δ F1 | Rec. | Δ Rec. | Full | Δ Full | lucky/correct | turns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5_subquery | 2000 | 0.466 | — | 0.586 | — | 0.842 | — | 0.718 | — | 0.134 | 2.00 |
| e5_Qq | 2000 | 0.466 | -0.001 [-0.017, +0.018] | 0.596 | +0.010 [-0.006, +0.027] | 0.842 | +0.000 [-0.010, +0.009] | 0.720 | +0.002 [-0.016, +0.018] | 0.130 | 1.92 |
| e5_Qq_reasoning | 2000 | 0.454 | -0.013 [-0.031, +0.005] | 0.578 | -0.007 [-0.025, +0.011] | 0.834 | -0.007 [-0.019, +0.004] | 0.717 | -0.001 [-0.022, +0.018] | 0.144 | 1.94 |
| e5_subquery_adapter-C1_seed0 | 2000 | 0.471 | +0.005 [-0.011, +0.021] | 0.588 | +0.003 [-0.013, +0.019] | 0.835 | -0.007 [-0.015, +0.002] | 0.709 | -0.009 [-0.025, +0.007] | 0.145 | 2.01 |
| e5_subquery_adapter-C2_seed0 | 2000 | 0.462 | -0.004 [-0.021, +0.012] | 0.585 | -0.001 [-0.018, +0.015] | 0.848 | +0.006 [-0.004, +0.015] | 0.733 | +0.015 [-0.003, +0.030] | 0.135 | 1.99 |
| e5_subquery_adapter-G1_seed0 | 2000 | 0.458 | -0.008 [-0.025, +0.010] | 0.576 | -0.010 [-0.027, +0.007] | 0.836 | -0.005 [-0.015, +0.004] | 0.710 | -0.008 [-0.025, +0.009] | 0.139 | 1.99 |

### musique (test) — live runs against `e5_subquery`

| run | n (paired) | EM | Δ EM | F1 | Δ F1 | Rec. | Δ Rec. | Full | Δ Full | lucky/correct | turns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5_subquery | 2000 | 0.193 | — | 0.271 | — | 0.527 | — | 0.249 | — | 0.392 | 2.62 |
| e5_Qq | 2000 | 0.139 | -0.053 [-0.069, -0.038] | 0.214 | -0.057 [-0.074, -0.040] | 0.396 | -0.131 [-0.143, -0.118] | 0.146 | -0.103 [-0.119, -0.086] | 0.482 | 2.63 |
| e5_Qq_reasoning | 2000 | 0.153 | -0.040 [-0.056, -0.023] | 0.226 | -0.046 [-0.062, -0.030] | 0.410 | -0.117 [-0.131, -0.103] | 0.159 | -0.090 [-0.107, -0.073] | 0.454 | 2.61 |
| e5_subquery_adapter-C1_seed0 | 2000 | 0.203 | +0.010 [-0.005, +0.026] | 0.288 | +0.017 [+0.000, +0.034] | 0.552 | +0.025 [+0.013, +0.037] | 0.271 | +0.021 [+0.005, +0.037] | 0.395 | 2.61 |
| e5_subquery_adapter-C2_seed0 | 2000 | 0.212 | +0.020 [+0.004, +0.037] | 0.295 | +0.024 [+0.008, +0.041] | 0.546 | +0.019 [+0.007, +0.031] | 0.270 | +0.021 [+0.004, +0.036] | 0.351 | 2.61 |
| e5_subquery_adapter-G1_seed0 | 2000 | 0.212 | +0.019 [+0.003, +0.036] | 0.292 | +0.021 [+0.004, +0.039] | 0.560 | +0.034 [+0.021, +0.046] | 0.275 | +0.026 [+0.009, +0.044] | 0.394 | 2.63 |

**C2 and G1 adapters against the C1 adapter (same machine):**

### hotpotqa (test) — live runs against `e5_subquery_adapter-C1_seed0`

| run | n (paired) | EM | Δ EM | F1 | Δ F1 | Rec. | Δ Rec. | Full | Δ Full | lucky/correct | turns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5_subquery_adapter-C1_seed0 | 2000 | 0.471 | — | 0.588 | — | 0.835 | — | 0.709 | — | 0.145 | 2.01 |
| e5_subquery_adapter-C2_seed0 | 2000 | 0.462 | -0.009 [-0.025, +0.005] | 0.585 | -0.004 [-0.019, +0.011] | 0.848 | +0.013 [+0.005, +0.021] | 0.733 | +0.024 [+0.009, +0.037] | 0.135 | 1.99 |
| e5_subquery_adapter-G1_seed0 | 2000 | 0.458 | -0.013 [-0.029, +0.004] | 0.576 | -0.012 [-0.028, +0.004] | 0.836 | +0.002 [-0.007, +0.011] | 0.710 | +0.001 [-0.015, +0.018] | 0.139 | 1.99 |

### musique (test) — live runs against `e5_subquery_adapter-C1_seed0`

| run | n (paired) | EM | Δ EM | F1 | Δ F1 | Rec. | Δ Rec. | Full | Δ Full | lucky/correct | turns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5_subquery_adapter-C1_seed0 | 2000 | 0.203 | — | 0.288 | — | 0.552 | — | 0.271 | — | 0.395 | 2.61 |
| e5_subquery_adapter-C2_seed0 | 2000 | 0.212 | +0.010 [-0.005, +0.026] | 0.295 | +0.007 [-0.009, +0.023] | 0.546 | -0.006 [-0.016, +0.004] | 0.270 | -0.001 [-0.015, +0.013] | 0.351 | 2.61 |
| e5_subquery_adapter-G1_seed0 | 2000 | 0.212 | +0.009 [-0.007, +0.026] | 0.292 | +0.004 [-0.013, +0.020] | 0.560 | +0.008 [-0.002, +0.020] | 0.275 | +0.004 [-0.011, +0.021] | 0.394 | 2.63 |

**Reading.** Question + sub-query leaves HotpotQA unchanged (EM −0.1, recall 0.0) and costs 5.3 EM and 13.1 recall points on MuSiQue; adding the current reasoning recovers about one point. The adapters change nothing on HotpotQA; on MuSiQue they add about 2 EM points (C2, G1; C1 +1.0, not significant) and 2–3 recall points. C2 against C1 directly is −0.9 / +1.0 EM, no measurable difference, so the live runs give RQ1 the same answer as the replay.

---

## Table 1b. Query-adapter supervision conditions (RQ1, RQ3) — replay on held-out search states

*Measured 3 Dec 2026 on the RTX 3070 laptop (tanush-laptop-rtx3070-wsl2, cuda, torch-2.11.0+cu130, commit bd9d083+dirty); source `results/ours/e2/e2_<dataset>.json`, full tables `results/ours/e2/TABLE1b_<dataset>.md`. Conditions and loss follow `research/papers/rq_drafts/` (rq1 §2, rq3 §1.2): weak positives = every passage shown at the step, explicit negatives only (K = 16 drawn once from the frozen-E5 top-100, never a shown or gold passage; C4 swaps ≤ 4), loss averaged within a trajectory and then over trajectories. Rank-16 adapter, three seeds; temperature, learning rate and update budget are chosen once on C1 by Recall@3 on the 200 development questions and shared by every condition; α, μ and the teacher temperature are chosen the same way. Metric: annotated-evidence Recall@3 on every logged test turn, averaged within a question and then over questions; Δ = paired bootstrap vs the frozen retriever over questions (2,000 resamples, 95 %). Logged trajectories: Table 1a's E5 rows (vLLM bf16, 8 workers).*

**Input = sub-query only (the input the trajectories were collected with; the frozen retriever reproduces the logged top-3 on 99 % of states).**

| condition | HotpotQA steps | R@3 | Δ R@3 | R@10 | coverage | MuSiQue steps | R@3 | Δ R@3 | R@10 | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen E5 (no adapter) | 0 | 0.639 | — | 0.735 | 0.842 | 0 | 0.315 | — | 0.413 | 0.527 |
| C1 correct trajectories | 4984 | 0.634 | -0.005 [-0.010, -0.001] | 0.735 | 0.837 | 3098 | 0.338 | +0.023 [+0.017, +0.028] | 0.448 | 0.554 |
| C1 size-matched to C2 | 4148 | 0.633 | -0.006 [-0.011, -0.002] | 0.734 | 0.836 | 2264 | 0.339 | +0.024 [+0.018, +0.030] | 0.449 | 0.558 |
| C2 correct ∧ full coverage | 4308 | 0.636 | -0.003 [-0.007, +0.001] | 0.734 | 0.839 | 2214 | 0.336 | +0.020 [+0.015, +0.026] | 0.443 | 0.549 |
| C3 evidence-weighted | 4984 (alpha=0.5) | 0.635 | -0.005 [-0.009, -0.001] | 0.736 | 0.838 | 3098 (alpha=0.5) | 0.338 | +0.023 [+0.017, +0.028] | 0.449 | 0.552 |
| C4 Lucky-pool negatives | 4308 (mu=0.02) | 0.635 | -0.004 [-0.008, -0.000] | 0.733 | 0.838 | 2214 (mu=0.02) | 0.336 | +0.021 [+0.015, +0.027] | 0.443 | 0.550 |
| G1 newly acquired gold | 6189 | 0.640 | +0.001 [-0.004, +0.006] | 0.740 | 0.839 | 6387 | 0.341 | +0.026 [+0.019, +0.033] | 0.450 | 0.558 |
| C2-matched (uniform, β = 0) | 4308 | 0.636 | -0.003 [-0.007, +0.001] | 0.734 | 0.839 | 2213 | 0.336 | +0.020 [+0.015, +0.026] | 0.443 | 0.549 |
| R3-A-mixed (attention, β = 0.5) | 4308 | 0.636 | -0.003 [-0.007, +0.001] | 0.735 | 0.838 | 2213 | 0.335 | +0.020 [+0.014, +0.026] | 0.443 | 0.548 |
| R3-A-full (attention, β = 1) | 4308 | 0.637 | -0.002 [-0.007, +0.002] | 0.735 | 0.839 | 2213 | 0.333 | +0.018 [+0.012, +0.024] | 0.443 | 0.546 |
| R3-B reciprocal-rank mixture | 4308 | 0.635 | -0.005 [-0.009, -0.000] | 0.733 | 0.838 | 2213 | 0.338 | +0.022 [+0.016, +0.028] | 0.445 | 0.552 |
| R3-C shuffled attention weights | 4308 | 0.636 | -0.004 [-0.008, +0.001] | 0.734 | 0.838 | 2213 | 0.336 | +0.020 [+0.014, +0.026] | 0.441 | 0.548 |

Shared settings (HotpotQA / MuSiQue): T = 0.02 / 0.05, lr = 0.003 / 0.003, 312 / 245 updates; development R@3 frozen → C1: 0.648 → 0.641 / 0.366 → 0.385.

| contrast (b − a), Δ R@3 | HotpotQA | MuSiQue |
|---|---|---|
| C2 − C1 | +0.002 [-0.000, +0.005] | -0.002 [-0.005, -0.000] |
| C2 − C1-size-matched | +0.003 [+0.000, +0.006] | -0.004 [-0.006, -0.001] |
| C3 − C1 | +0.001 [-0.001, +0.002] | -0.000 [-0.002, +0.001] |
| C3 − C2 | -0.002 [-0.004, +0.001] | +0.002 [+0.000, +0.004] |
| C4 − C2 | -0.001 [-0.003, +0.001] | +0.001 [-0.001, +0.002] |
| G1 − C2 | +0.004 [+0.000, +0.007] | +0.006 [+0.002, +0.010] |
| R3-A-mixed − C2-matched | -0.000 [-0.002, +0.002] | -0.001 [-0.002, +0.001] |
| R3-A-full − C2-matched | +0.001 [-0.002, +0.003] | -0.002 [-0.005, -0.000] |
| R3-B − C2-matched | -0.002 [-0.003, -0.000] | +0.002 [+0.001, +0.003] |
| R3-C − C2-matched | -0.001 [-0.002, +0.001] | -0.000 [-0.002, +0.001] |
| R3-A-mixed − R3-B | +0.001 [-0.001, +0.003] | -0.002 [-0.004, -0.001] |
| R3-A-mixed − R3-C | +0.000 [-0.001, +0.002] | -0.000 [-0.002, +0.001] |

**Input = `<Q> [SEP] <q>` (the drafts' Format(Q, q); the frozen retriever reproduces the logged top-3 on only 17–30 % of states, so gains here include re-learning the sub-query retriever).**

| condition | HotpotQA steps | R@3 | Δ R@3 | R@10 | coverage | MuSiQue steps | R@3 | Δ R@3 | R@10 | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen E5 (no adapter) | 0 | 0.782 | — | 0.880 | 0.848 | 0 | 0.332 | — | 0.447 | 0.411 |
| C1 correct trajectories | 4984 | 0.726 | -0.056 [-0.062, -0.050] | 0.841 | 0.800 | 3098 | 0.409 | +0.077 [+0.069, +0.086] | 0.557 | 0.509 |
| C1 size-matched to C2 | 4148 | 0.747 | -0.035 [-0.041, -0.029] | 0.860 | 0.819 | 2264 | 0.400 | +0.068 [+0.060, +0.077] | 0.550 | 0.501 |
| C2 correct ∧ full coverage | 4308 | 0.747 | -0.035 [-0.040, -0.029] | 0.859 | 0.821 | 2214 | 0.407 | +0.075 [+0.067, +0.085] | 0.552 | 0.508 |
| C3 evidence-weighted | 4984 (alpha=0.75) | 0.724 | -0.059 [-0.065, -0.052] | 0.841 | 0.798 | 3098 (alpha=0.5) | 0.410 | +0.078 [+0.070, +0.087] | 0.558 | 0.512 |
| C4 Lucky-pool negatives | 4308 (mu=0.02) | 0.755 | -0.028 [-0.032, -0.023] | 0.862 | 0.827 | 2214 (mu=0.02) | 0.412 | +0.080 [+0.071, +0.089] | 0.556 | 0.511 |
| G1 newly acquired gold | 6189 | 0.777 | -0.005 [-0.009, -0.001] | 0.879 | 0.846 | 6387 | 0.387 | +0.055 [+0.045, +0.066] | 0.531 | 0.483 |
| C2-matched (uniform, β = 0) | 4308 | 0.747 | -0.035 [-0.040, -0.029] | 0.859 | 0.821 | 2213 | 0.406 | +0.074 [+0.065, +0.083] | 0.551 | 0.505 |
| R3-A-mixed (attention, β = 0.5) | 4308 | 0.746 | -0.036 [-0.042, -0.030] | 0.859 | 0.820 | 2213 | 0.407 | +0.075 [+0.066, +0.084] | 0.554 | 0.507 |
| R3-A-full (attention, β = 1) | 4308 | 0.754 | -0.029 [-0.034, -0.023] | 0.865 | 0.827 | 2213 | 0.405 | +0.073 [+0.065, +0.083] | 0.553 | 0.506 |
| R3-B reciprocal-rank mixture | 4308 | 0.766 | -0.016 [-0.021, -0.011] | 0.873 | 0.837 | 2213 | 0.407 | +0.075 [+0.066, +0.084] | 0.553 | 0.507 |
| R3-C shuffled attention weights | 4308 | 0.762 | -0.020 [-0.026, -0.015] | 0.870 | 0.833 | 2213 | 0.403 | +0.071 [+0.063, +0.080] | 0.550 | 0.503 |

Shared settings (HotpotQA / MuSiQue): T = 0.01 / 0.02, lr = 0.003 / 0.001, 78 / 245 updates; development R@3 frozen → C1: 0.792 → 0.785 / 0.430 → 0.510.

| contrast (b − a), Δ R@3 | HotpotQA | MuSiQue |
|---|---|---|
| C2 − C1 | +0.022 [+0.018, +0.025] | -0.001 [-0.005, +0.002] |
| C2 − C1-size-matched | -0.000 [-0.003, +0.003] | +0.007 [+0.004, +0.010] |
| C3 − C1 | -0.002 [-0.004, -0.000] | +0.001 [-0.000, +0.003] |
| C3 − C2 | -0.024 [-0.028, -0.020] | +0.003 [+0.000, +0.005] |
| C4 − C2 | +0.007 [+0.005, +0.010] | +0.004 [+0.002, +0.006] |
| G1 − C2 | +0.030 [+0.025, +0.035] | -0.020 [-0.025, -0.015] |
| R3-A-mixed − C2-matched | -0.001 [-0.002, +0.000] | +0.001 [-0.000, +0.003] |
| R3-A-full − C2-matched | +0.006 [+0.004, +0.009] | -0.000 [-0.003, +0.002] |
| R3-B − C2-matched | +0.019 [+0.016, +0.021] | +0.001 [+0.000, +0.002] |
| R3-C − C2-matched | +0.014 [+0.012, +0.017] | -0.002 [-0.004, -0.001] |
| R3-A-mixed − R3-B | -0.020 [-0.023, -0.018] | +0.000 [-0.001, +0.002] |
| R3-A-mixed − R3-C | -0.016 [-0.018, -0.013] | +0.004 [+0.002, +0.006] |

**Reading.** (1) *RQ1 is not supported in replay.* With the sub-query input, C2 − C1 is a fraction of a point and changes sign between the datasets; under `<Q> [SEP] <q>` the 2-point HotpotQA gap between C2 and C1 disappears against the size-matched C1 (0.000), so it is a data-size effect, not an effect of evidence filtering. C3 and C4 stay within half a point of C1/C2. (2) *RQ3 is not supported in replay.* The attention mixture is indistinguishable from uniform weights on the same data, and it does not beat the shuffled-weight or reciprocal-rank controls consistently (on HotpotQA with `<Q> [SEP] <q>` both controls beat it). (3) *The adapter itself moves little.* With the sub-query input every weak condition is at or just below the frozen retriever on HotpotQA and about 2 points above it on MuSiQue, C1 included; gold positives (G1) are the best row by 0.3–0.6 points. The ~7-point MuSiQue gains under `<Q> [SEP] <q>` are shared by every condition and come from undoing the input change. (4) *Not covered:* live rollouts (E4), other negative-sampling choices (K, M, V are fixed, not tuned), and turn-specific relevance (Recall is scored against the whole question's gold set). All five unit checks of rq3 §1.3.3 pass in every run (`self_checks` in the JSON).

---

## Table 1c. Retriever input conditions (RQ2) — replay on logged search states, no training

*Measured 3 Dec 2026 on the RTX 3070 laptop (tanush-laptop-rtx3070-wsl2, cuda, commit 29926b9+dirty); source `results/ours/e3/e3_<dataset>.json`, query-attention files `results/ours/attention/<dataset>_{test,dev}_e5.qattn.jsonl.gz`. Conditions follow `research/papers/rq_drafts/rq2_draft.pdf`: frozen E5, input `<Q> [SEP] <qₜ> [SEP] <history>`, history limited to 64 tokens of the E5 tokenizer, complete units only. Attention = the rows that predicted the query tokens; query positions ranked by normalised source-attention entropy, 60 % kept, 3 content words per position as seeds; B6 takes whole sentences scored by their best seed. Layer and entropy direction chosen on the 200 development questions by B6's NewGoldRecall@3: `L24/low` (HotpotQA), `L24/high` (MuSiQue). States: 3913 / 4785 logged test turns (3344 / 4625 with remaining gold, 1977 / 1882 questions; 22 / 115 trajectories skipped for malformed tags). NewGoldRecall@3 = share of the not-yet-shown gold passages retrieved in the top 3, averaged within a question and then over questions (95 % bootstrap interval). The last five rows are not in the draft: the same selected history appended to qₜ without Q.*

| retriever input | HotpotQA NewGoldRecall@3 | NewGoldHit@3 | Recall@3 | Recall@20 | MuSiQue NewGoldRecall@3 | NewGoldHit@3 | Recall@3 | Recall@20 | added tokens (H / M) |
|---|---|---|---|---|---|---|---|---|---|
| B0 qₜ only | 0.697 [0.683, 0.710] | 0.857 | 0.642 | 0.776 | 0.322 [0.310, 0.335] | 0.550 | 0.322 | 0.473 | 0 / 0 |
| B1 Q + qₜ | 0.745 [0.731, 0.759] | 0.867 | 0.785 | 0.914 | 0.252 [0.239, 0.263] | 0.433 | 0.338 | 0.513 | 0 / 0 |
| B2 B1 + current reasoning rₜ | 0.733 [0.718, 0.747] | 0.860 | 0.772 | 0.904 | 0.268 [0.256, 0.281] | 0.455 | 0.355 | 0.545 | 49 / 51 |
| B3 B1 + recent history sentences | 0.699 [0.683, 0.713] | 0.827 | 0.746 | 0.898 | 0.246 [0.234, 0.258] | 0.430 | 0.335 | 0.536 | 55 / 57 |
| B4 B1 + random history sentences (control) | 0.663 [0.648, 0.679] | 0.790 | 0.727 | 0.892 | 0.209 [0.198, 0.221] | 0.375 | 0.315 | 0.501 | 56 / 58 |
| B5 B1 + attention keywords (ADKE-style) | 0.742 [0.728, 0.755] | 0.872 | 0.774 | 0.910 | 0.257 [0.244, 0.269] | 0.441 | 0.334 | 0.511 | 9 / 10 |
| **B6 B1 + attention-selected sentences** | 0.731 [0.716, 0.745] | 0.859 | 0.767 | 0.902 | 0.271 [0.259, 0.284] | 0.458 | 0.350 | 0.541 | 47 / 50 |
| qₜ + current reasoning (no Q) | 0.698 [0.684, 0.713] | 0.843 | 0.729 | 0.873 | 0.281 [0.269, 0.294] | 0.480 | 0.350 | 0.536 | 49 / 51 |
| qₜ + recent sentences (no Q) | 0.658 [0.643, 0.673] | 0.807 | 0.688 | 0.859 | 0.258 [0.246, 0.270] | 0.456 | 0.328 | 0.524 | 55 / 57 |
| qₜ + random sentences (no Q) | 0.626 [0.611, 0.642] | 0.773 | 0.679 | 0.855 | 0.212 [0.202, 0.223] | 0.387 | 0.307 | 0.495 | 56 / 58 |
| qₜ + attention keywords (no Q) | 0.697 [0.683, 0.711] | 0.857 | 0.649 | 0.789 | 0.308 [0.295, 0.321] | 0.526 | 0.316 | 0.476 | 9 / 10 |
| qₜ + attention-selected sentences (no Q) | 0.698 [0.684, 0.712] | 0.846 | 0.705 | 0.850 | 0.287 [0.275, 0.299] | 0.494 | 0.339 | 0.519 | 47 / 50 |

| contrast (b − a) | HotpotQA Δ NewGoldRecall@3 | Δ Recall@20 | MuSiQue Δ NewGoldRecall@3 | Δ Recall@20 |
|---|---|---|---|---|
| B6 - B2 | -0.002 [-0.007, +0.003] | -0.002 [-0.004, +0.000] | +0.003 [-0.002, +0.008] | -0.004 [-0.008, -0.000] |
| B6 - B3 | +0.032 [+0.026, +0.039] | +0.004 [+0.001, +0.006] | +0.025 [+0.019, +0.031] | +0.005 [+0.001, +0.010] |
| B6 - B4 | +0.068 [+0.059, +0.077] | +0.009 [+0.006, +0.013] | +0.062 [+0.054, +0.069] | +0.040 [+0.034, +0.047] |
| B6 - B5 | -0.011 [-0.018, -0.003] | -0.008 [-0.012, -0.005] | +0.015 [+0.007, +0.022] | +0.031 [+0.024, +0.037] |
| B6 - B1 | -0.014 [-0.022, -0.007] | -0.012 [-0.016, -0.008] | +0.020 [+0.012, +0.027] | +0.028 [+0.022, +0.036] |
| B1 - B0 | +0.048 [+0.039, +0.058] | +0.138 [+0.129, +0.147] | -0.071 [-0.080, -0.062] | +0.040 [+0.031, +0.049] |
| B2 - B1 | -0.012 [-0.020, -0.005] | -0.010 [-0.014, -0.006] | +0.017 [+0.009, +0.025] | +0.033 [+0.026, +0.039] |
| B3 - B1 | -0.046 [-0.055, -0.038] | -0.016 [-0.020, -0.012] | -0.006 [-0.013, +0.002] | +0.023 [+0.016, +0.030] |
| B4 - B1 | -0.082 [-0.092, -0.072] | -0.022 [-0.026, -0.017] | -0.042 [-0.050, -0.034] | -0.012 [-0.019, -0.005] |
| B6q - B2q | -0.000 [-0.006, +0.006] | -0.024 [-0.028, -0.020] | +0.006 [+0.002, +0.011] | -0.017 [-0.022, -0.013] |
| B6q - B3q | +0.040 [+0.033, +0.048] | -0.009 [-0.013, -0.005] | +0.029 [+0.023, +0.036] | -0.005 [-0.010, -0.000] |
| B6q - B4q | +0.072 [+0.063, +0.081] | -0.005 [-0.011, -0.000] | +0.075 [+0.067, +0.083] | +0.024 [+0.018, +0.031] |
| B2q - B0 | +0.002 [-0.008, +0.012] | +0.098 [+0.089, +0.106] | -0.042 [-0.050, -0.033] | +0.063 [+0.055, +0.072] |
| B3q - B0 | -0.039 [-0.049, -0.028] | +0.083 [+0.074, +0.092] | -0.064 [-0.074, -0.055] | +0.051 [+0.043, +0.059] |
| B5q - B0 | +0.001 [-0.007, +0.007] | +0.013 [+0.008, +0.018] | -0.014 [-0.019, -0.009] | +0.003 [-0.003, +0.009] |
| B6q - B0 | +0.002 [-0.008, +0.011] | +0.074 [+0.065, +0.082] | -0.035 [-0.044, -0.026] | +0.046 [+0.038, +0.054] |

**Reading.** (1) *The primary comparison is a tie:* attention-selected sentences (B6) against current reasoning (B2) is -0.002 [-0.007, +0.003] on HotpotQA and +0.003 [-0.002, +0.008] on MuSiQue. (2) *Attention does beat the cheap selection rules:* B6 is 2.5–3 points above recent sentences and 6–7 points above random sentences on both datasets, so the selection is not noise; it mostly recovers what the current reasoning already contains. (3) *No history condition beats the best history-free input on the primary metric:* that input is Q + qₜ on HotpotQA (0.745) and qₜ alone on MuSiQue (0.322); adding Q costs 7 points of new-gold recall on MuSiQue because the full question pulls back first-hop passages that were already shown. (4) *History helps deeper in the ranking:* Recall@20 rises by 3–10 points with reasoning or attention sentences, which matters for a reranker, not for top-3. (5) Keywords (B5) add only ~9 tokens and are within a point of their base input. Departures from the draft: both entropy directions were extracted and the development questions chose; layer averages only (no per-head ensemble); a stop-word filter on seed words.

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

*Agents B1 (3B-instruct, GRPO) and B2 (3B base, PPO), live rollouts on the four original test chunks (500 questions per dataset), laptop, same engine settings; finished 5 Dec 2026 14:17. Generated by `scripts/compare_live.py` (`results/aggregated/TABLE_RQ4_B1.md`, `TABLE_RQ4_B2.md`): paired difference to E5 under the same agent. The adapter is C2, seed 0, trained on agent A's trajectories.*

### hotpotqa (test) — live runs against `e5_subquery_agentB1`

| run | n (paired) | EM | Δ EM | F1 | Δ F1 | Rec. | Δ Rec. | Full | Δ Full | lucky/correct | turns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5_subquery_agentB1 | 500 | 0.454 | — | 0.585 | — | 0.780 | — | 0.618 | — | 0.251 | 1.46 |
| agentic-r_subquery_agentB1 | 500 | 0.436 | -0.018 [-0.056, +0.018] | 0.560 | -0.025 [-0.060, +0.010] | 0.783 | +0.003 [-0.022, +0.028] | 0.614 | -0.004 [-0.048, +0.036] | 0.229 | 1.46 |
| critic-embed_subquery_agentB1 | 500 | 0.436 | -0.018 [-0.054, +0.018] | 0.555 | -0.030 [-0.064, +0.005] | 0.779 | -0.001 [-0.026, +0.024] | 0.618 | +0.000 [-0.040, +0.042] | 0.257 | 1.46 |
| e5_subquery_agentB1_adapter-C2_seed0 | 500 | 0.432 | -0.022 [-0.054, +0.010] | 0.556 | -0.030 [-0.063, +0.005] | 0.773 | -0.007 [-0.029, +0.014] | 0.612 | -0.006 [-0.044, +0.032] | 0.273 | 1.53 |

### musique (test) — live runs against `e5_subquery_agentB1`

| run | n (paired) | EM | Δ EM | F1 | Δ F1 | Rec. | Δ Rec. | Full | Δ Full | lucky/correct | turns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5_subquery_agentB1 | 500 | 0.164 | — | 0.246 | — | 0.464 | — | 0.210 | — | 0.415 | 2.01 |
| agentic-r_subquery_agentB1 | 500 | 0.176 | +0.012 [-0.020, +0.044] | 0.257 | +0.011 [-0.023, +0.045] | 0.450 | -0.015 [-0.041, +0.010] | 0.160 | -0.050 [-0.082, -0.020] | 0.523 | 1.91 |
| critic-embed_subquery_agentB1 | 500 | 0.174 | +0.010 [-0.028, +0.048] | 0.247 | +0.002 [-0.035, +0.039] | 0.458 | -0.006 [-0.032, +0.020] | 0.200 | -0.010 [-0.040, +0.022] | 0.517 | 1.94 |
| e5_subquery_agentB1_adapter-C2_seed0 | 500 | 0.188 | +0.024 [-0.006, +0.056] | 0.265 | +0.019 [-0.012, +0.052] | 0.472 | +0.008 [-0.017, +0.033] | 0.204 | -0.006 [-0.036, +0.024] | 0.457 | 2.01 |

### hotpotqa (test) — live runs against `e5_subquery_agentB2`

| run | n (paired) | EM | Δ EM | F1 | Δ F1 | Rec. | Δ Rec. | Full | Δ Full | lucky/correct | turns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5_subquery_agentB2 | 500 | 0.482 | — | 0.611 | — | 0.863 | — | 0.758 | — | 0.116 | 2.26 |
| agentic-r_subquery_agentB2 | 500 | 0.484 | +0.002 [-0.026, +0.032] | 0.623 | +0.012 [-0.017, +0.041] | 0.871 | +0.008 [-0.010, +0.028] | 0.768 | +0.010 [-0.020, +0.044] | 0.140 | 2.25 |
| critic-embed_subquery_agentB2 | 500 | 0.488 | +0.006 [-0.028, +0.040] | 0.618 | +0.007 [-0.027, +0.041] | 0.852 | -0.011 [-0.034, +0.012] | 0.740 | -0.018 [-0.054, +0.020] | 0.160 | 2.26 |
| e5_subquery_agentB2_adapter-C2_seed0 | 500 | 0.474 | -0.008 [-0.034, +0.018] | 0.608 | -0.002 [-0.030, +0.023] | 0.862 | -0.001 [-0.016, +0.014] | 0.764 | +0.006 [-0.018, +0.030] | 0.122 | 2.26 |

### musique (test) — live runs against `e5_subquery_agentB2`

| run | n (paired) | EM | Δ EM | F1 | Δ F1 | Rec. | Δ Rec. | Full | Δ Full | lucky/correct | turns |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e5_subquery_agentB2 | 500 | 0.230 | — | 0.319 | — | 0.494 | — | 0.274 | — | 0.374 | 2.83 |
| agentic-r_subquery_agentB2 | 500 | 0.232 | +0.002 [-0.032, +0.036] | 0.316 | -0.003 [-0.036, +0.031] | 0.508 | +0.014 [-0.013, +0.041] | 0.262 | -0.012 [-0.044, +0.020] | 0.353 | 2.73 |
| critic-embed_subquery_agentB2 | 500 | 0.236 | +0.006 [-0.030, +0.042] | 0.328 | +0.009 [-0.027, +0.045] | 0.466 | -0.028 [-0.059, +0.002] | 0.244 | -0.030 [-0.066, +0.006] | 0.466 | 2.72 |
| e5_subquery_agentB2_adapter-C2_seed0 | 500 | 0.230 | +0.000 [-0.034, +0.034] | 0.318 | -0.001 [-0.033, +0.033] | 0.536 | +0.042 [+0.013, +0.071] | 0.274 | +0.000 [-0.032, +0.032] | 0.330 | 2.85 |

**Reading.** Under neither agent does any retriever change EM measurably against plain E5 (every interval includes zero), the released agent-trained retrievers included. The A-trained C2 adapter raises trajectory recall on MuSiQue under B2 by 4.2 points [+1.3, +7.1] with EM unchanged. Lucky share of correct answers under E5: B1 25.1 % / 41.5 %, B2 11.6 % / 37.4 % (HotpotQA / MuSiQue), so correct answers without full evidence are not specific to agent A.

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
