"""RQ2 / E3 — retriever-input conditions replayed on logged trajectories (Table 1c), no training.

Conditions: subquery | past_queries | reasoning (AgentIR-style) | attention (top-N phi tokens of the history) |
attention_penalty (+ exclude already-read passages M_t) | shuffled_attention (control) | oracle (greedy
HAConvDR-style: keep a history item only if it raises gold recall@k).  Retrieval metrics only.

  python -m earned_retrieval.history.replay --test results/baselines/hotpotqa_test_e5_subquery.jsonl --retriever e5
"""
