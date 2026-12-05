# Aggregated chunk results

| dataset | split | run | n / expected | EM ±95% | F1 | Rec. ±95% | Full | Uns.↓ | turns | lucky/correct | s/q per machine | machines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | test | agentic-r_subquery | 2000 / 2000 | 0.455 ± 0.022 | 0.583 | 0.847 ± 0.012 | 0.725 | 0.002 | 1.94 | 0.137 | Srishtis-MacBook-Pro 41.1, tanush-laptop-rtx3070-wsl2 7.8 | 2 |
| hotpotqa | test | bm25_subquery | 2000 / 2000 | 0.436 ± 0.022 | 0.550 | 0.749 ± 0.014 | 0.574 | 0.005 | 2.13 | 0.252 | Srishtis-MacBook-Pro 44.7, tanush-laptop-rtx3070-wsl2 8.7 | 2 |
| hotpotqa | test | critic-embed_subquery | 2000 / 2000 | 0.458 ± 0.022 | 0.579 | 0.822 ± 0.013 | 0.692 | 0.003 | 1.99 | 0.155 | Srishtis-MacBook-Pro 66.4, tanush-laptop-rtx3070-wsl2 10.2 | 2 |
| hotpotqa | test | e5_Qq | 1162 / 2000 | 0.484 ± 0.029 | 0.613 | 0.849 ± 0.015 | 0.734 | 0.002 | 1.94 | 0.135 | tanush-laptop-rtx3070-wsl2 10.6 | 1 |
| hotpotqa | test | e5_subquery | 2000 / 2000 | 0.466 ± 0.022 | 0.586 | 0.842 ± 0.012 | 0.718 | 0.002 | 2.00 | 0.134 | Srishtis-MacBook-Pro 42.3, tanush-laptop-rtx3070-wsl2 8.1 | 2 |
| hotpotqa | train | e5_subquery | 5000 / 5000 | 0.591 ± 0.014 | 0.670 | 0.835 ± 0.007 | 0.706 | 0.003 | 1.91 | 0.165 | tanush-laptop-rtx3070-wsl2 6.8 | 1 |
| musique | test | agentic-r_subquery | 2000 / 2000 | 0.196 ± 0.017 | 0.272 | 0.519 ± 0.015 | 0.242 | 0.005 | 2.53 | 0.407 | Srishtis-MacBook-Pro 58.0, tanush-laptop-rtx3070-wsl2 11.0 | 2 |
| musique | test | bm25_subquery | 2000 / 2000 | 0.176 ± 0.017 | 0.246 | 0.456 ± 0.015 | 0.194 | 0.004 | 2.76 | 0.439 | Srishtis-MacBook-Pro 66.7, tanush-laptop-rtx3070-wsl2 11.7 | 2 |
| musique | test | critic-embed_subquery | 2000 / 2000 | 0.205 ± 0.018 | 0.290 | 0.525 ± 0.015 | 0.253 | 0.003 | 2.54 | 0.441 | Srishtis-MacBook-Pro 59.3, tanush-laptop-rtx3070-wsl2 13.6 | 2 |
| musique | test | e5_subquery | 2000 / 2000 | 0.193 ± 0.017 | 0.271 | 0.527 ± 0.015 | 0.249 | 0.005 | 2.62 | 0.392 | Srishtis-MacBook-Pro 59.8, tanush-laptop-rtx3070-wsl2 11.1 | 2 |
| musique | train | e5_subquery | 5000 / 5000 | 0.290 ± 0.013 | 0.370 | 0.630 ± 0.010 | 0.401 | 0.004 | 2.49 | 0.271 | tanush-laptop-rtx3070-wsl2 9.1 | 1 |

## Overlap slices (cross-machine agreement)

| dataset | run | machines | questions run by ≥2 machines | EM per machine | Rec. per machine | EM agreement | Rec agreement | mean |EM Δ| |
|---|---|---|---|---|---|---|---|---|
| hotpotqa | agentic-r_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.46 / 0.46 | 0.830 / 0.850 | 0.880 | 0.960 | 0.120 |
| hotpotqa | bm25_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.46 / 0.44 | 0.790 / 0.770 | 0.820 | 0.820 | 0.180 |
| hotpotqa | critic-embed_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.46 / 0.52 | 0.790 / 0.850 | 0.900 | 0.860 | 0.100 |
| hotpotqa | e5_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.48 / 0.46 | 0.840 / 0.840 | 0.820 | 0.880 | 0.180 |
| musique | agentic-r_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.30 / 0.26 | 0.622 / 0.645 | 0.840 | 0.680 | 0.160 |
| musique | bm25_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.30 / 0.22 | 0.553 / 0.552 | 0.880 | 0.820 | 0.120 |
| musique | critic-embed_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.22 / 0.24 | 0.610 / 0.575 | 0.900 | 0.780 | 0.100 |
| musique | e5_subquery | Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2 | 50 | 0.24 / 0.30 | 0.660 / 0.625 | 0.740 | 0.760 | 0.260 |

## Problems

- hotpotqa/test/e5_Qq: 838 questions missing: hotpotqa-test-ext-c06of12-1e73db: 88, hotpotqa-test-ext-c07of12-ac0e83: 125, hotpotqa-test-ext-c08of12-e5c918: 125, hotpotqa-test-ext-c09of12-c0d240: 125, hotpotqa-test-ext-c10of12-158bf3: 125, hotpotqa-test-ext-c11of12-316129: 125, hotpotqa-test-ext-c12of12-d30262: 125
