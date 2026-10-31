# Question chunks

Seeded random split (seed 0) of each split into disjoint chunks, plus a shared overlap slice per test split. Extension batches cover the questions added when the data was enlarged. Claim a chunk by writing your name in the last column (and commit).

| chunk | dataset | split | n | role | owner |
|---|---|---|---|---|---|
| `hotpotqa-test-c1of4-ac2940` | hotpotqa | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `hotpotqa-test-c2of4-5a94c7` | hotpotqa | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `hotpotqa-test-c3of4-661fac` | hotpotqa | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `hotpotqa-test-c4of4-cb624f` | hotpotqa | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) — taken from the laptop queue's tail 30 Oct 18:10 while the laptop was idle |
| `hotpotqa-test-ext-c01of12-261132` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) — taken from the laptop queue's tail 30 Oct 18:10 while the laptop was idle |
| `hotpotqa-test-ext-c02of12-32a9fd` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c03of12-828863` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c04of12-5bb475` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c05of12-b629b6` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c06of12-1e73db` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c07of12-ac0e83` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c08of12-e5c918` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c09of12-c0d240` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c10of12-158bf3` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c11of12-316129` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-ext-c12of12-d30262` | hotpotqa | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-test-overlap50-22dd78` | hotpotqa | test | 50 | shared slice, run by everyone (agreement check) | srishti (Mac, vllm-metal x8) + tanush-laptop (WSL2, vLLM-CUDA x8) |
| `hotpotqa-train-c1of4-ad74d7` | hotpotqa | train | 375 | disjoint part; everyone takes one |  |
| `hotpotqa-train-c2of4-cd10b5` | hotpotqa | train | 375 | disjoint part; everyone takes one |  |
| `hotpotqa-train-c3of4-86b54c` | hotpotqa | train | 375 | disjoint part; everyone takes one |  |
| `hotpotqa-train-c4of4-8106d3` | hotpotqa | train | 375 | disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c01of10-7dc90b` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c02of10-255c99` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c03of10-1c3e24` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c04of10-82a1d5` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c05of10-0686bb` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c06of10-bf9cdb` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c07of10-da2fc1` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c08of10-dc60d3` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c09of10-c342c2` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `hotpotqa-train-ext-c10of10-4483c6` | hotpotqa | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-test-c1of4-d9724c` | musique | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `musique-test-c2of4-b7733f` | musique | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `musique-test-c3of4-78c2fa` | musique | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) |
| `musique-test-c4of4-28dd86` | musique | test | 125 | disjoint part; everyone takes one | srishti (Mac, vllm-metal x8) — taken from the laptop queue's tail 30 Oct 18:10 while the laptop was idle |
| `musique-test-ext-c01of12-feea64` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) — handed back 30 Oct 20:04 (laptop queue restarted; Mac never started it) |
| `musique-test-ext-c02of12-da7c00` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c03of12-e12cee` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c04of12-626209` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c05of12-3cc52b` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c06of12-e570cc` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c07of12-bd886b` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c08of12-572305` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c09of12-e5096a` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c10of12-ef63ad` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c11of12-b7a1ca` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-ext-c12of12-a78d3f` | musique | test | 125 | extension batch 1: disjoint part; everyone takes one | tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-test-overlap50-4e7e43` | musique | test | 50 | shared slice, run by everyone (agreement check) | srishti (Mac, vllm-metal x8) + tanush-laptop (WSL2, vLLM-CUDA x8) |
| `musique-train-c1of4-d2ee68` | musique | train | 375 | disjoint part; everyone takes one |  |
| `musique-train-c2of4-e4fe46` | musique | train | 375 | disjoint part; everyone takes one |  |
| `musique-train-c3of4-b9e793` | musique | train | 375 | disjoint part; everyone takes one |  |
| `musique-train-c4of4-06afdd` | musique | train | 375 | disjoint part; everyone takes one |  |
| `musique-train-ext-c01of10-20e940` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-train-ext-c02of10-734366` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-train-ext-c03of10-cef8fe` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-train-ext-c04of10-33e4c3` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-train-ext-c05of10-57518d` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-train-ext-c06of10-aa79cf` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-train-ext-c07of10-5b55ce` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-train-ext-c08of10-86de65` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-train-ext-c09of10-6784bf` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |
| `musique-train-ext-c10of10-9bd9ed` | musique | train | 350 | extension batch 1: disjoint part; everyone takes one |  |

Run: `bash scripts/run_chunk.sh <chunk> [<chunk> …]` or `OWNER=<name> bash scripts/run_chunk.sh` (dataset and split come from the chunk). Merge: `uv run python scripts/aggregate_chunks.py`.
