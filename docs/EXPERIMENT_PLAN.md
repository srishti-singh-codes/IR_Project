# Experiment plan — all four research questions

Everything below reuses released checkpoints (see `configs/checkpoints.yaml`); the only trained object in the
whole project is the ~25K-parameter query adapter (minutes on CPU). Every command runs on a Mac (MPS) for
pilots and on a CUDA box for full runs; `LIMIT=n` keeps a pilot small.

## 0. Setup (done)

`er build-data` → `downloadable_files/data/{hotpotqa,musique,union}`; `er download-models`; `er build-index --retriever {bm25,e5,agentic-r,critic-embed}`.

## E1 — go/no-go (RQ1, RQ3) `scripts/experiments/e1_attention.sh`

1. Roll out agent A with E5 on the 1,500 train questions of each dataset (`er rollout --split train`), greedy.
2. Label every trajectory faithful / lucky / wrong (`er evaluate`); report lucky share of correct answers.
3. Teacher-forced attention pass (`python -m earned_retrieval.attention.teacher_forced`) → a_t(d), φ(s_t).
4. `python -m earned_retrieval.attention.analysis` → AUC of position-debiased a_t vs. gold membership,
   shuffled-attention control. **Pivot rule**: lucky share < 5 % or AUC ≈ 0.5.

Cost: 3K agent runs ≈ 5–8 GPU-h (vLLM) or ~75 Mac-hours; attention pass ≈ 1 forward per trajectory.

## E2 — adapter label conditions (RQ1, RQ3) → Table 1(b) `scripts/experiments/e2_adapter.sh`

`python -m earned_retrieval.adapter.labels --cond {C1,C1p,C2,C3,C4}` (size-matched, seed-controlled) →
`python -m earned_retrieval.adapter.train --cond … --seed {0,1,2}`; evaluation = replayed gold recall@3 on
test trajectories and, for the 2 best conditions, live rollouts (E4). Paired bootstrap over questions.

## E3 — retriever input conditions (RQ2) → Table 1(c) `scripts/experiments/e3_history.sh`

`python -m earned_retrieval.history.replay --retriever e5 --dataset …` over test trajectories: sub-query only |
+ past sub-queries | + reasoning (AgentIR-style) | + φ (attention select, N=32 tokens) | + φ + M_t penalty |
oracle selection (HAConvDR rule) | shuffled-attention control. Retrieval metrics only (no agent). Runs also with
`--retriever agentic-r|critic-embed` to show the selection is retriever-agnostic. Also the ITER i7-style
structured history for the released ITER checkpoints (Phase 2).

## E4 — live rollouts (RQ1–3) → Table 1(a) `scripts/experiments/e4_live.sh`

`er rollout --dataset {hotpotqa,musique} --retriever {bm25,e5,agentic-r,critic-embed}` (500 test q each) and
`er rollout … --adapter results/ours/adapters/<best>.pt --history-mode attention_penalty` for the 2–3 best
settings. Metrics: EM, F1, Rec., Uns.↓, turns; paired bootstrap, 3 seeds where sampling is used.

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
