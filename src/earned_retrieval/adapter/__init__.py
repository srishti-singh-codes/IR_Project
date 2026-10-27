"""RQ1 / RQ3 / E2 — rank-16 zero-initialised residual adapter on cached E5 query embeddings.

q' = normalize(q + B(A q)), A: 768->16, B: 16->768 (B zero-init), ~25K params; trained with InfoNCE against cached
passage embeddings under label conditions C1 (correctness-only), C1' (all trajectories), C2 (faithful-only),
C3 (+lucky negatives), C4 (attention labels).  CPU is sufficient.

  python -m earned_retrieval.adapter.labels --train results/baselines/hotpotqa_train_e5_subquery.jsonl --cond C2
  python -m earned_retrieval.adapter.train  --cond C2 --train ... --test ... --seeds 0 1 2
"""
