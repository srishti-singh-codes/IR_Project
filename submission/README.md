# Earned, Not Lucky: final submission (CS 646, Fall 2026)

Srishti Singh, Srijan Kumar Dubey, Tanush Mohindra, Vaibhav Kumar, Yuan-Jhe Yin. Built from commit `3e182e3` on 2026-12-05.
Repository: https://github.com/srishti-singh-codes/IR_Project

| folder | contents |
|---|---|
| `report/` | `Earned_Not_Lucky_final_report.pdf` (ACM sigconf) and the sources that rebuild it; every number comes from `generated.tex`, written by `make_tables.py` from the result files |
| `poster/` | `poster_2pages.pdf` (with charts) and `poster_1page.pdf`, with sources and the generated charts |
| `presentation/` | link to the deck, speaker notes timed for the 5-minute video, slide sources |
| `code/` | the code at commit `3e182e3`: package `src/earned_retrieval`, experiment scripts `scripts/experiments/`, `README.md` (how to install and run) |
| `results/` | every table (`ALL_TABLES.md`), per-run metrics, and the result files of E1-E4 and the policy-shift pilot |
| `guide/` | `REPORT_GUIDE.md`: each report section explained, where code and results live, how to read the result files |

## How to run the experiments

See `code/README.md` for installation. One script per experiment, each resumable:

```bash
bash scripts/experiments/e1_attention.sh      # premises: lucky share, attention AUC
bash scripts/experiments/e2_adapter.sh        # RQ1 and RQ3: adapter conditions (Table 2)
bash scripts/experiments/e3_history.sh        # RQ2: retriever-input conditions (Table 3)
bash scripts/experiments/e4_live.sh           # live rollouts (Table 4)
bash scripts/experiments/rq4_policy_shift.sh  # other agents (Table 5)
```

Data and indexes are not in this folder (2.4 GB); `code/README.md` says how to build or download them.

## Before submitting, check

- The member-contributions paragraph of the report still holds the planned roles from Milestone 1 (marked in red).
- The repository must be public.
- The deck has placeholder slides (see `presentation/README.md`).

Work done after this submission (ablations, a third dataset, larger models) is on the `extended-research` branch, folder `extended_research/`.
