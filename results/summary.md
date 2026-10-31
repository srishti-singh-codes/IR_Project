> **Table 1a (v2 corpus, 2,000 test questions per dataset, four frozen retrievers, two machines) is filled in
> [docs/TABLES.md](../docs/TABLES.md) from `results/aggregated/TABLE1a.md` (30 Oct 2026).** The rows below are the
> early smoke runs and the v1 retrieval-only sanity rows kept for reference.

## Agent rollouts (Table 1a layout)

| run | n | EM | F1 | Rec. | Uns.↓ | turns | lucky/correct |
|---|---|---|---|---|---|---|---|
| baselines/hotpotqa_test_bm25_subquery_smoke | 3 | 0.333 | 0.467 | 0.500 | 0.000 | 1.00 | 0.000 |
| baselines/hotpotqa_test_e5_subquery_smoke | 3 | 0.667 | 0.667 | 1.000 | 0.000 | 2.33 | 0.000 |
| baselines/hotpotqa_test_e5_subquery_verify | 1 | 1.000 | 1.000 | 1.000 | 0.000 | 2.00 | 0.000 |

## Retrieval-only (raw question as query)

| retriever | dataset | n | R@1 | R@3 | R@5 | R@10 | all-gold@3 |
|---|---|---|---|---|---|---|---|
| agentic-r | hotpotqa | 500 | 0.450 | 0.766 | 0.825 | 0.884 | 0.554 |
| bm25 | hotpotqa | 500 | 0.385 | 0.615 | 0.699 | 0.801 | 0.324 |
| critic-embed | hotpotqa | 500 | 0.451 | 0.767 | 0.824 | 0.876 | 0.570 |
| e5 | hotpotqa | 500 | 0.438 | 0.782 | 0.839 | 0.894 | 0.600 |
| agentic-r | musique | 500 | 0.240 | 0.396 | 0.471 | 0.547 | 0.092 |
| bm25 | musique | 500 | 0.228 | 0.351 | 0.404 | 0.474 | 0.062 |
| critic-embed | musique | 500 | 0.227 | 0.360 | 0.430 | 0.511 | 0.082 |
| e5 | musique | 500 | 0.227 | 0.349 | 0.401 | 0.465 | 0.078 |
