# Aggregated chunk results

| dataset | split | run | n / expected | EM | F1 | Rec. | Uns.↓ | turns | lucky/correct | machines |
|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | test | agentic-r_subquery | 250 / 2000 | 0.476 | 0.598 | 0.844 | 0.000 | 1.89 | 0.185 | 1 |
| hotpotqa | test | bm25_subquery | 405 / 2000 | 0.437 | 0.552 | 0.738 | 0.007 | 2.11 | 0.232 | 2 |
| hotpotqa | test | critic-embed_subquery | 250 / 2000 | 0.500 | 0.629 | 0.834 | 0.000 | 1.95 | 0.176 | 1 |
| hotpotqa | test | e5_subquery | 370 / 2000 | 0.486 | 0.603 | 0.855 | 0.003 | 2.01 | 0.117 | 2 |
| musique | test | agentic-r_subquery | 250 / 2000 | 0.200 | 0.271 | 0.533 | 0.004 | 2.47 | 0.440 | 1 |
| musique | test | bm25_subquery | 250 / 2000 | 0.168 | 0.232 | 0.457 | 0.004 | 2.71 | 0.333 | 1 |
| musique | test | critic-embed_subquery | 250 / 2000 | 0.228 | 0.306 | 0.540 | 0.000 | 2.44 | 0.439 | 1 |
| musique | test | e5_subquery | 250 / 2000 | 0.200 | 0.283 | 0.541 | 0.004 | 2.55 | 0.380 | 1 |

## Overlap slices (cross-machine agreement)

| dataset | run | machines | questions run by ≥2 machines | EM agreement | Rec agreement | mean |EM Δ| |
|---|---|---|---|---|---|---|
| hotpotqa | critic-embed_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |
| musique | critic-embed_subquery | Srishtis-MacBook-Pro.local | 0 | – | – | – |

## Problems

- hotpotqa/test/agentic-r_subquery: 1750 questions missing: hotpotqa-test-c3of4-661fac: 125, hotpotqa-test-c4of4-cb624f: 125, hotpotqa-test-ext-c01of12-261132: 125, hotpotqa-test-ext-c02of12-32a9fd: 125, hotpotqa-test-ext-c03of12-828863: 125, hotpotqa-test-ext-c04of12-5bb475: 125, hotpotqa-test-ext-c05of12-b629b6: 125, hotpotqa-test-ext-c06of12-1e73db: 125, hotpotqa-test-ext-c07of12-ac0e83: 125, hotpotqa-test-ext-c08of12-e5c918: 125, hotpotqa-test-ext-c09of12-c0d240: 125, hotpotqa-test-ext-c10of12-158bf3: 125, hotpotqa-test-ext-c11of12-316129: 125, hotpotqa-test-ext-c12of12-d30262: 125
- hotpotqa/test/bm25_subquery: 1595 questions missing: hotpotqa-test-c3of4-661fac: 95, hotpotqa-test-c4of4-cb624f: 125, hotpotqa-test-ext-c01of12-261132: 125, hotpotqa-test-ext-c02of12-32a9fd: 125, hotpotqa-test-ext-c03of12-828863: 125, hotpotqa-test-ext-c04of12-5bb475: 125, hotpotqa-test-ext-c05of12-b629b6: 125, hotpotqa-test-ext-c06of12-1e73db: 125, hotpotqa-test-ext-c07of12-ac0e83: 125, hotpotqa-test-ext-c08of12-e5c918: 125, hotpotqa-test-ext-c09of12-c0d240: 125, hotpotqa-test-ext-c10of12-158bf3: 125, hotpotqa-test-ext-c11of12-316129: 125
- hotpotqa/test/critic-embed_subquery: 1750 questions missing: hotpotqa-test-c3of4-661fac: 125, hotpotqa-test-c4of4-cb624f: 125, hotpotqa-test-ext-c01of12-261132: 125, hotpotqa-test-ext-c02of12-32a9fd: 125, hotpotqa-test-ext-c03of12-828863: 125, hotpotqa-test-ext-c04of12-5bb475: 125, hotpotqa-test-ext-c05of12-b629b6: 125, hotpotqa-test-ext-c06of12-1e73db: 125, hotpotqa-test-ext-c07of12-ac0e83: 125, hotpotqa-test-ext-c08of12-e5c918: 125, hotpotqa-test-ext-c09of12-c0d240: 125, hotpotqa-test-ext-c10of12-158bf3: 125, hotpotqa-test-ext-c11of12-316129: 125, hotpotqa-test-ext-c12of12-d30262: 125
- hotpotqa/test/e5_subquery: 1630 questions missing: hotpotqa-test-c3of4-661fac: 125, hotpotqa-test-c4of4-cb624f: 125, hotpotqa-test-ext-c01of12-261132: 125, hotpotqa-test-ext-c02of12-32a9fd: 125, hotpotqa-test-ext-c03of12-828863: 125, hotpotqa-test-ext-c04of12-5bb475: 125, hotpotqa-test-ext-c05of12-b629b6: 125, hotpotqa-test-ext-c06of12-1e73db: 125, hotpotqa-test-ext-c07of12-ac0e83: 125, hotpotqa-test-ext-c08of12-e5c918: 125, hotpotqa-test-ext-c09of12-c0d240: 125, hotpotqa-test-ext-c10of12-158bf3: 125, hotpotqa-test-ext-c11of12-316129: 125, hotpotqa-test-ext-c12of12-d30262: 5
- musique/test/agentic-r_subquery: 1750 questions missing: musique-test-c3of4-78c2fa: 125, musique-test-c4of4-28dd86: 125, musique-test-ext-c01of12-feea64: 125, musique-test-ext-c02of12-da7c00: 125, musique-test-ext-c03of12-e12cee: 125, musique-test-ext-c04of12-626209: 125, musique-test-ext-c05of12-3cc52b: 125, musique-test-ext-c06of12-e570cc: 125, musique-test-ext-c07of12-bd886b: 125, musique-test-ext-c08of12-572305: 125, musique-test-ext-c09of12-e5096a: 125, musique-test-ext-c10of12-ef63ad: 125, musique-test-ext-c11of12-b7a1ca: 125, musique-test-ext-c12of12-a78d3f: 125
- musique/test/bm25_subquery: 1750 questions missing: musique-test-c3of4-78c2fa: 125, musique-test-c4of4-28dd86: 125, musique-test-ext-c01of12-feea64: 125, musique-test-ext-c02of12-da7c00: 125, musique-test-ext-c03of12-e12cee: 125, musique-test-ext-c04of12-626209: 125, musique-test-ext-c05of12-3cc52b: 125, musique-test-ext-c06of12-e570cc: 125, musique-test-ext-c07of12-bd886b: 125, musique-test-ext-c08of12-572305: 125, musique-test-ext-c09of12-e5096a: 125, musique-test-ext-c10of12-ef63ad: 125, musique-test-ext-c11of12-b7a1ca: 125, musique-test-ext-c12of12-a78d3f: 125
- musique/test/critic-embed_subquery: 1750 questions missing: musique-test-c3of4-78c2fa: 125, musique-test-c4of4-28dd86: 125, musique-test-ext-c01of12-feea64: 125, musique-test-ext-c02of12-da7c00: 125, musique-test-ext-c03of12-e12cee: 125, musique-test-ext-c04of12-626209: 125, musique-test-ext-c05of12-3cc52b: 125, musique-test-ext-c06of12-e570cc: 125, musique-test-ext-c07of12-bd886b: 125, musique-test-ext-c08of12-572305: 125, musique-test-ext-c09of12-e5096a: 125, musique-test-ext-c10of12-ef63ad: 125, musique-test-ext-c11of12-b7a1ca: 125, musique-test-ext-c12of12-a78d3f: 125
- musique/test/e5_subquery: 1750 questions missing: musique-test-c3of4-78c2fa: 125, musique-test-c4of4-28dd86: 125, musique-test-ext-c01of12-feea64: 125, musique-test-ext-c02of12-da7c00: 125, musique-test-ext-c03of12-e12cee: 125, musique-test-ext-c04of12-626209: 125, musique-test-ext-c05of12-3cc52b: 125, musique-test-ext-c06of12-e570cc: 125, musique-test-ext-c07of12-bd886b: 125, musique-test-ext-c08of12-572305: 125, musique-test-ext-c09of12-e5096a: 125, musique-test-ext-c10of12-ef63ad: 125, musique-test-ext-c11of12-b7a1ca: 125, musique-test-ext-c12of12-a78d3f: 125
