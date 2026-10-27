## Agent rollouts (Table 1a layout)

| run | n | EM | F1 | Rec. | Uns.↓ | turns | lucky/correct |
|---|---|---|---|---|---|---|---|
| baselines/hotpotqa_test_bm25_subquery_smoke | 3 | 0.333 | 0.467 | 0.500 | 0.000 | 1.00 | 0.000 |
| baselines/hotpotqa_test_e5_subquery_smoke | 3 | 0.667 | 0.667 | 1.000 | 0.000 | 2.33 | 0.000 |

## Retrieval-only (raw question as query)

| retriever | dataset | n | R@1 | R@3 | R@5 | R@10 | all-gold@3 |
|---|---|---|---|---|---|---|---|
| bm25 | hotpotqa | 500 | 0.385 | 0.615 | 0.699 | 0.801 | 0.324 |
| e5 | hotpotqa | 500 | 0.438 | 0.782 | 0.839 | 0.894 | 0.600 |
| bm25 | musique | 500 | 0.228 | 0.351 | 0.404 | 0.474 | 0.062 |
| e5 | musique | 500 | 0.227 | 0.349 | 0.401 | 0.465 | 0.078 |
