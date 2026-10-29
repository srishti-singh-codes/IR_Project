# Question chunks

Seeded random split (seed 0) of each split into 4 disjoint chunks, plus a shared overlap slice per test split. Claim a chunk by writing your name in the last column (and commit).

| chunk | dataset | split | n | role | owner |
|---|---|---|---|---|---|
| `hotpotqa-test-c1of4-ac2940` | hotpotqa | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `hotpotqa-test-c2of4-5a94c7` | hotpotqa | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `hotpotqa-test-c3of4-661fac` | hotpotqa | test | 125 | disjoint part; everyone takes one | |
| `hotpotqa-test-c4of4-cb624f` | hotpotqa | test | 125 | disjoint part; everyone takes one | |
| `hotpotqa-test-overlap50-22dd78` | hotpotqa | test | 50 | shared slice, run by everyone (agreement check) | srishti (Mac, vllm-metal x8) |
| `hotpotqa-train-c1of4-ad74d7` | hotpotqa | train | 375 | disjoint part; everyone takes one | |
| `hotpotqa-train-c2of4-cd10b5` | hotpotqa | train | 375 | disjoint part; everyone takes one | |
| `hotpotqa-train-c3of4-86b54c` | hotpotqa | train | 375 | disjoint part; everyone takes one | |
| `hotpotqa-train-c4of4-8106d3` | hotpotqa | train | 375 | disjoint part; everyone takes one | |
| `musique-test-c1of4-d9724c` | musique | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `musique-test-c2of4-b7733f` | musique | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `musique-test-c3of4-78c2fa` | musique | test | 125 | disjoint part; everyone takes one | |
| `musique-test-c4of4-28dd86` | musique | test | 125 | disjoint part; everyone takes one | |
| `musique-test-overlap50-4e7e43` | musique | test | 50 | shared slice, run by everyone (agreement check) | srishti (Mac, vllm-metal x8) |
| `musique-train-c1of4-d2ee68` | musique | train | 375 | disjoint part; everyone takes one | |
| `musique-train-c2of4-e4fe46` | musique | train | 375 | disjoint part; everyone takes one | |
| `musique-train-c3of4-b9e793` | musique | train | 375 | disjoint part; everyone takes one | |
| `musique-train-c4of4-06afdd` | musique | train | 375 | disjoint part; everyone takes one | |

Run one: `uv run er rollout --chunk <chunk> --retriever e5` (dataset and split come from the chunk).
Merge: `uv run python scripts/aggregate_chunks.py`.
