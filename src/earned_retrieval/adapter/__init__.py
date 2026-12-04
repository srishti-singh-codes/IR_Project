"""RQ1 / RQ3 / E2 — rank-16 zero-initialised residual adapter on cached E5 query embeddings.

q' = normalize(q + B(A q)), A: 768->16, B: 16->768 (B zero-init), 24,576 params; trained with multi-positive InfoNCE
against the frozen passage matrix under the label cells of Table 1(b) (labels.py: eligibility x target).

  uv run python -m earned_retrieval.adapter.train --dataset hotpotqa      # all cells, dev-selected, 3 seeds
  bash scripts/experiments/e2_adapter.sh                                  # both datasets, logs/e2_<dataset>.log
"""
