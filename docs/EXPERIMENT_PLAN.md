# Experiment plan — all four research questions

Everything below reuses released checkpoints (see `configs/checkpoints.yaml`); the only trained object in the
whole project is the ~25K-parameter query adapter (minutes on CPU). Every command runs on a Mac (MPS) for
pilots and on a CUDA box for full runs; `LIMIT=n` keeps a pilot small.

## 0. Setup (done)

`er build-data` → `downloadable_files/data/{hotpotqa,musique,union}`; `er download-models`; `er build-index --retriever {bm25,e5,agentic-r,critic-embed}`.

## E1 — go/no-go (RQ1, RQ3) `scripts/experiments/e1_attention.sh`

Chunk mode since 31 Oct 2026 (the train rollouts are not re-run by this script):

1. Train-split rollouts of agent A with E5 come from the per-chunk runs (`results/chunks/<ds>-train-*/e5_subquery.jsonl`,
   5,000 questions per dataset), merged by `scripts/aggregate_chunks.py` into the committed
   `results/aggregated/<ds>_train_e5_subquery.jsonl.gz`.
2. Labels faithful / lucky / wrong (coverage $e=|\mathcal U\cap G|/|G|$, $\delta=1$) are computed inside the analysis;
   the lucky share of correct answers is the RQ1 premise (Table 2 rows already filled from the rollouts alone).
3. Teacher-forced attention pass (`python -m earned_retrieval.attention.teacher_forced`), proposal §3.4 conventions:
   $J_t$ = first $W{=}128$ tokens of the reasoning written right after `</information>`; the row used for token $k$ is
   the one that predicted it ($A_{u_k-1,\cdot}$); $a^{\mathrm{mass}}_t(d)$ is stored for each candidate depth
   ($\lfloor L/3\rfloor,\lfloor L/2\rfloor,\lfloor 2L/3\rfloor$ = layers 12, 18, 24 of the 36-layer agent) and for the
   all-layer mean, together with $|\Omega_t(d)|$ so $\eta\in\{0,1\}$ can be applied afterwards; $\phi_t$ (RQ2) uses the
   same row convention. Output `results/ours/attention/<ds>_train_e5.attn.jsonl`, resumable.
   Implementation (`--impl rows`, default): the model runs under SDPA and a pre-hook on every attention layer
   recomputes only the needed rows from that layer's Q/K after RoPE (fp32 softmax), so nothing of size [H, L, L] is
   ever materialised; eager attention (`--impl eager`) crashed the 8 GB laptop GPU on the first long trajectory
   (CUDA illegal address, 1 Nov). Checked on the Mac: inside one forward pass the two agree to 0.15 % on every
   passage mass; across implementations the SDPA/eager hidden-state drift in bf16 moves individual masses by up to
   ~15 % (same for every trajectory, so rankings and AUCs are unaffected in expectation).
4. `python -m earned_retrieval.attention.analysis`: the depth and $\eta$ are chosen on the 200-question development
   subset (`earned_retrieval.eval.splits.dev_qids`, shared by every later choice) by within-step ROC-AUC on steps with
   both gold and non-gold passages; on the remaining questions it reports within-step AUC (the proposal's criterion),
   pooled raw and position-debiased AUC, the shuffled-within-step control and the rank-1 heuristic, with question-level
   bootstrap intervals (1,000 resamples of questions). Two like-for-like baselines sit next to the criterion: the
   within-step AUC of the retriever's own rank ($-$slot, with its interval) and the within-step shuffled control
   (0.500 by construction). **Pivot rule**: lucky share < 5 % or the within-step AUC interval includes 0.5.
   Output `results/ours/attention/e1_<ds>_e5.json` (+ a markdown summary on stdout).
   AUC is the Mann–Whitney statistic on average ranks (equal to sklearn's `roc_auc_score` to 1e-16); the within-step
   bootstrap resamples questions over step AUCs computed once, so the whole analysis takes 8 s per dataset (the first
   version recomputed every step AUC inside every resample and had not finished after 40 min, 1 Nov).

Cost, measured: 0.41 s per trajectory on the RTX 3070 with `--impl rows` (34 min for the 5,000 HotpotQA
trajectories, 2.44 it/s; 6 s per trajectory on the Mac GPU); the analysis is 8 s per dataset.

## E2 — adapter label conditions (RQ1, RQ3) → Table 1(b) `scripts/experiments/e2_adapter.sh`

Done 3 Dec 2026 (Table 1b). `bash scripts/experiments/e2_adapter.sh` runs `python -m earned_retrieval.adapter.train --dataset <ds>`
for both datasets (`SMOKE=1` for a one-minute check); log `logs/e2_<ds>.log`, outputs `results/ours/e2/`. Conditions, loss and
controls follow `research/papers/rq_drafts/` (RQ1: C1, size-matched C1, C2, C3, C4, G1; RQ3: C2-matched, attention mixture / full,
reciprocal-rank and shuffled controls), for two retrieval inputs (`q` and `<Q> [SEP] <q>`). Inputs: the aggregated train / test E5
trajectories, the E1 attention file (layer 24, eta = 1) and the E5 index. Everything is tensorised on one device: about 2 s per
condition for three seeds on the RTX 3070, under 5 min for both datasets including query encoding. Evaluation = Recall@3 / @10
on every logged test turn with a paired bootstrap over questions; live rollouts for selected adapters are E4.

## E3 — retriever input conditions (RQ2) → Table 1(c) `scripts/experiments/e3_history.sh`

Done 3 Dec 2026 (Table 1c). `bash scripts/experiments/e3_history.sh` (`LIMIT=40` for a smoke run): (1)
`attention/query_attention.py` over the test trajectories and the 200 development questions (query-token attention
reduced to ADKE-style seed words, 0.75 s per trajectory on the RTX 3070), (2) `history/replay.py --dataset <ds>`:
conditions B0–B6 of `rq_drafts/rq2_draft.pdf` plus the no-Q variants, frozen E5, 64-token history budget,
NewGoldRecall@3 with a paired bootstrap over questions. Outputs `results/ours/e3/`, logs `logs/e3_<ds>.log`.

## E4 — live rollouts (RQ1–3) → Table 1(a) `scripts/experiments/e4_live.sh`

Released-retriever rows: done (Table 1a). Our rows: `bash scripts/experiments/e4_live.sh` on the CUDA box (chunk mode,
same engine settings as Table 1a, resumable): retriever input Qq and Qq + reasoning, and the C2 / G1 / C1 adapters with
the sub-query input; about half an hour per configuration and dataset on the RTX 3070. Merge with
`scripts/aggregate_chunks.py`. Metrics: EM, F1, Rec., Full, Uns.↓, turns; paired bootstrap against the E5 row.

## RQ4 — policy shift `scripts/experiments/rq4_policy_shift.sh`

Train the adapter on agent A's trajectories (E2), deploy under agents B1 (3B-it GRPO), B2 (3B base PPO) and,
on CUDA, B3 (7B) / B4 (Agentic-R's co-trained 7B agent): replay B's test trajectories through the A-trained
adapter (retrieval metrics) and live-roll B with it (EM / Rec / Uns). Compare against Agentic-R_e5 and
Critic-Embed under the same B agents — both were released for other agents, so they are natural policy-shift
baselines that need no training.

## Phase 2 datasets (same code, bigger corpus)

`scripts/experiments/phase2_data.sh` downloads wiki-18 + 2Wiki/NQ/PopQA/Bamboogle (FlashRAG_datasets) and
BrowseComp-Plus; indexes with faiss-cpu HNSW or GPU Flat; released retrievers lrat-e5 / lrat-qwen3 / iter-0.6b /
iter-4b / agentir are already in the encoder registry.

## Timeline

| Week | Deliverable |
|---|---|
| Oct 27–30 | infra (done), Milestone 1 report, BM25/E5 retrieval rows, 100-q agent pilot |
| Oct 31–Nov 6 | E1 on 1,500+1,500 train trajectories (CUDA), go/no-go |
| Nov 7–13 | E2 adapter conditions C1–C4, E3 replay conditions |
| Nov 14–20 | E4 live rollouts, RQ4 pilot with B1/B2 |
| Nov 21–Dec 4 | analysis, bootstrap CIs, final report; Phase 2 only if time allows |

## Optional extra rows suggested by the literature survey

* **Reranker row** (from "Revisiting Text Ranking in Deep Research", research/notes/survey_extra.md): E5 top-20
  reranked to top-3 with a small cross-encoder that runs on MPS. Reranking changes which passages the agent reads,
  so faithful/lucky labels are recomputed on the reranked rollouts.
* **Original-question-only retrieval** as a sanity row: SIRA reports Search-R1 + E5 below plain E5 on BEIR, so
  `er retrieval-eval` (raw question as query) stays in every results table next to the agent rows.
* **Completion rate** (did the agent emit an `<answer>` within the turn limit) as an extra column; `has_answer`
  is already in `er evaluate` output.
