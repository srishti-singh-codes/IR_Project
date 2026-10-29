# Aggregated chunk results

| dataset | split | run | n / expected | EM | F1 | Rec. | Uns.↓ | turns | lucky/correct | machines |
|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | test | agentic-r_subquery | 125 / 500 | 0.520 | 0.659 | 0.916 | 0.000 | 1.90 | 0.123 | 1 |
| hotpotqa | test | bm25_subquery | 125 / 500 | 0.464 | 0.584 | 0.792 | 0.008 | 2.10 | 0.241 | 1 |
| hotpotqa | test | critic-embed_subquery | 125 / 500 | 0.456 | 0.574 | 0.840 | 0.008 | 1.94 | 0.158 | 1 |
| hotpotqa | test | e5_subquery | 125 / 500 | 0.480 | 0.608 | 0.876 | 0.000 | 1.93 | 0.117 | 1 |
| musique | test | agentic-r_subquery | 125 / 500 | 0.216 | 0.298 | 0.648 | 0.000 | 2.42 | 0.259 | 1 |
| musique | test | bm25_subquery | 125 / 500 | 0.264 | 0.317 | 0.533 | 0.000 | 2.80 | 0.212 | 1 |
| musique | test | critic-embed_subquery | 125 / 500 | 0.248 | 0.321 | 0.624 | 0.000 | 2.46 | 0.290 | 1 |
| musique | test | e5_subquery | 125 / 500 | 0.216 | 0.312 | 0.637 | 0.000 | 2.54 | 0.333 | 1 |

## Overlap slices (cross-machine agreement)

| dataset | run | machines | questions run by ≥2 machines | EM agreement | Rec agreement | mean |EM Δ| |
|---|---|---|---|---|---|---|
| hotpotqa | agentic-r_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| hotpotqa | bm25_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| hotpotqa | critic-embed_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| hotpotqa | e5_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| musique | agentic-r_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| musique | bm25_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| musique | critic-embed_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| musique | e5_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |

## Problems

- hotpotqa/test/agentic-r_subquery: 375 questions missing: hotpotqa-test-c2of4-5a94c7: 125, hotpotqa-test-c3of4-661fac: 125, hotpotqa-test-c4of4-cb624f: 125
- hotpotqa/test/bm25_subquery: 375 questions missing: hotpotqa-test-c2of4-5a94c7: 125, hotpotqa-test-c3of4-661fac: 125, hotpotqa-test-c4of4-cb624f: 125
- hotpotqa/test/critic-embed_subquery: 375 questions missing: hotpotqa-test-c2of4-5a94c7: 125, hotpotqa-test-c3of4-661fac: 125, hotpotqa-test-c4of4-cb624f: 125
- hotpotqa/test/e5_subquery: 375 questions missing: hotpotqa-test-c2of4-5a94c7: 125, hotpotqa-test-c3of4-661fac: 125, hotpotqa-test-c4of4-cb624f: 125
- musique/test/agentic-r_subquery: 375 questions missing: musique-test-c2of4-b7733f: 125, musique-test-c3of4-78c2fa: 125, musique-test-c4of4-28dd86: 125
- musique/test/bm25_subquery: 375 questions missing: musique-test-c2of4-b7733f: 125, musique-test-c3of4-78c2fa: 125, musique-test-c4of4-28dd86: 125
- musique/test/critic-embed_subquery: 375 questions missing: musique-test-c2of4-b7733f: 125, musique-test-c3of4-78c2fa: 125, musique-test-c4of4-28dd86: 125
- musique/test/e5_subquery: 375 questions missing: musique-test-c2of4-b7733f: 125, musique-test-c3of4-78c2fa: 125, musique-test-c4of4-28dd86: 125
