# Aggregated chunk results

| dataset | split | run | n / expected | EM | F1 | Rec. | Uns.↓ | turns | lucky/correct | machines |
|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | test | agentic-r_subquery | 375 / 2000 | 0.464 | 0.587 | 0.839 | 0.000 | 1.88 | 0.172 | 1 |
| hotpotqa | test | bm25_subquery | 500 / 2000 | 0.438 | 0.553 | 0.739 | 0.006 | 2.12 | 0.237 | 2 |
| hotpotqa | test | critic-embed_subquery | 375 / 2000 | 0.493 | 0.618 | 0.833 | 0.000 | 1.95 | 0.168 | 1 |
| hotpotqa | test | e5_subquery | 495 / 2000 | 0.481 | 0.599 | 0.852 | 0.002 | 2.01 | 0.109 | 2 |
| musique | test | agentic-r_subquery | 375 / 2000 | 0.187 | 0.266 | 0.525 | 0.003 | 2.48 | 0.414 | 1 |
| musique | test | bm25_subquery | 375 / 2000 | 0.181 | 0.245 | 0.466 | 0.005 | 2.75 | 0.441 | 1 |
| musique | test | critic-embed_subquery | 375 / 2000 | 0.208 | 0.284 | 0.540 | 0.000 | 2.48 | 0.410 | 1 |
| musique | test | e5_subquery | 375 / 2000 | 0.189 | 0.270 | 0.539 | 0.003 | 2.59 | 0.366 | 1 |

## Overlap slices (cross-machine agreement)

| dataset | run | machines | questions run by ≥2 machines | EM agreement | Rec agreement | mean |EM Δ| |
|---|---|---|---|---|---|---|
| hotpotqa | agentic-r_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.880 | 0.960 | 0.120 |
| hotpotqa | bm25_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.820 | 0.820 | 0.180 |
| hotpotqa | critic-embed_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| hotpotqa | e5_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.820 | 0.880 | 0.180 |
| musique | agentic-r_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.840 | 0.680 | 0.160 |
| musique | bm25_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.880 | 0.820 | 0.120 |
| musique | critic-embed_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| musique | e5_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.740 | 0.760 | 0.260 |

## Problems

- hotpotqa/test/agentic-r_subquery: 1625 questions missing: hotpotqa-test-c4of4-cb624f: 125, hotpotqa-test-ext-c01of12-261132: 125, hotpotqa-test-ext-c02of12-32a9fd: 125, hotpotqa-test-ext-c03of12-828863: 125, hotpotqa-test-ext-c04of12-5bb475: 125, hotpotqa-test-ext-c05of12-b629b6: 125, hotpotqa-test-ext-c06of12-1e73db: 125, hotpotqa-test-ext-c07of12-ac0e83: 125, hotpotqa-test-ext-c08of12-e5c918: 125, hotpotqa-test-ext-c09of12-c0d240: 125, hotpotqa-test-ext-c10of12-158bf3: 125, hotpotqa-test-ext-c11of12-316129: 125, hotpotqa-test-ext-c12of12-d30262: 125
- hotpotqa/test/bm25_subquery: 1500 questions missing: hotpotqa-test-c4of4-cb624f: 125, hotpotqa-test-ext-c01of12-261132: 125, hotpotqa-test-ext-c02of12-32a9fd: 125, hotpotqa-test-ext-c03of12-828863: 125, hotpotqa-test-ext-c04of12-5bb475: 125, hotpotqa-test-ext-c05of12-b629b6: 125, hotpotqa-test-ext-c06of12-1e73db: 125, hotpotqa-test-ext-c07of12-ac0e83: 125, hotpotqa-test-ext-c08of12-e5c918: 125, hotpotqa-test-ext-c09of12-c0d240: 125, hotpotqa-test-ext-c10of12-158bf3: 125, hotpotqa-test-ext-c11of12-316129: 125
- hotpotqa/test/critic-embed_subquery: 1625 questions missing: hotpotqa-test-c4of4-cb624f: 125, hotpotqa-test-ext-c01of12-261132: 125, hotpotqa-test-ext-c02of12-32a9fd: 125, hotpotqa-test-ext-c03of12-828863: 125, hotpotqa-test-ext-c04of12-5bb475: 125, hotpotqa-test-ext-c05of12-b629b6: 125, hotpotqa-test-ext-c06of12-1e73db: 125, hotpotqa-test-ext-c07of12-ac0e83: 125, hotpotqa-test-ext-c08of12-e5c918: 125, hotpotqa-test-ext-c09of12-c0d240: 125, hotpotqa-test-ext-c10of12-158bf3: 125, hotpotqa-test-ext-c11of12-316129: 125, hotpotqa-test-ext-c12of12-d30262: 125
- hotpotqa/test/e5_subquery: 1505 questions missing: hotpotqa-test-c4of4-cb624f: 125, hotpotqa-test-ext-c01of12-261132: 125, hotpotqa-test-ext-c02of12-32a9fd: 125, hotpotqa-test-ext-c03of12-828863: 125, hotpotqa-test-ext-c04of12-5bb475: 125, hotpotqa-test-ext-c05of12-b629b6: 125, hotpotqa-test-ext-c06of12-1e73db: 125, hotpotqa-test-ext-c07of12-ac0e83: 125, hotpotqa-test-ext-c08of12-e5c918: 125, hotpotqa-test-ext-c09of12-c0d240: 125, hotpotqa-test-ext-c10of12-158bf3: 125, hotpotqa-test-ext-c11of12-316129: 125, hotpotqa-test-ext-c12of12-d30262: 5
- musique/test/agentic-r_subquery: 1625 questions missing: musique-test-c4of4-28dd86: 125, musique-test-ext-c01of12-feea64: 125, musique-test-ext-c02of12-da7c00: 125, musique-test-ext-c03of12-e12cee: 125, musique-test-ext-c04of12-626209: 125, musique-test-ext-c05of12-3cc52b: 125, musique-test-ext-c06of12-e570cc: 125, musique-test-ext-c07of12-bd886b: 125, musique-test-ext-c08of12-572305: 125, musique-test-ext-c09of12-e5096a: 125, musique-test-ext-c10of12-ef63ad: 125, musique-test-ext-c11of12-b7a1ca: 125, musique-test-ext-c12of12-a78d3f: 125
- musique/test/bm25_subquery: 1625 questions missing: musique-test-c4of4-28dd86: 125, musique-test-ext-c01of12-feea64: 125, musique-test-ext-c02of12-da7c00: 125, musique-test-ext-c03of12-e12cee: 125, musique-test-ext-c04of12-626209: 125, musique-test-ext-c05of12-3cc52b: 125, musique-test-ext-c06of12-e570cc: 125, musique-test-ext-c07of12-bd886b: 125, musique-test-ext-c08of12-572305: 125, musique-test-ext-c09of12-e5096a: 125, musique-test-ext-c10of12-ef63ad: 125, musique-test-ext-c11of12-b7a1ca: 125, musique-test-ext-c12of12-a78d3f: 125
- musique/test/critic-embed_subquery: 1625 questions missing: musique-test-c4of4-28dd86: 125, musique-test-ext-c01of12-feea64: 125, musique-test-ext-c02of12-da7c00: 125, musique-test-ext-c03of12-e12cee: 125, musique-test-ext-c04of12-626209: 125, musique-test-ext-c05of12-3cc52b: 125, musique-test-ext-c06of12-e570cc: 125, musique-test-ext-c07of12-bd886b: 125, musique-test-ext-c08of12-572305: 125, musique-test-ext-c09of12-e5096a: 125, musique-test-ext-c10of12-ef63ad: 125, musique-test-ext-c11of12-b7a1ca: 125, musique-test-ext-c12of12-a78d3f: 125
- musique/test/e5_subquery: 1625 questions missing: musique-test-c4of4-28dd86: 125, musique-test-ext-c01of12-feea64: 125, musique-test-ext-c02of12-da7c00: 125, musique-test-ext-c03of12-e12cee: 125, musique-test-ext-c04of12-626209: 125, musique-test-ext-c05of12-3cc52b: 125, musique-test-ext-c06of12-e570cc: 125, musique-test-ext-c07of12-bd886b: 125, musique-test-ext-c08of12-572305: 125, musique-test-ext-c09of12-e5096a: 125, musique-test-ext-c10of12-ef63ad: 125, musique-test-ext-c11of12-b7a1ca: 125, musique-test-ext-c12of12-a78d3f: 125
