# Extended research

Work done after the course submission, on the branch `extended-research`. The submitted state is `main` (folder
`submission/`). Nothing here changes a number of the submitted report; every experiment writes to new files.

- `RESEARCH_NOTES.md`: what the literature says about the methods used here (head selection, evidence blocking,
  the fine-tuning recipes of the cited papers, RLHF, papers and datasets from the last two months), with sources.
- `jobs/`: one script per experiment, run on the laptop by `queue_runner.sh`, in name order.
- `scripts/collect.py`: builds `results/SUMMARY.md` from whatever has finished. `scripts/breakdown.py`: per-hop and
  per-turn breakdown (`results/breakdown.md`).
- `results/`: the generated summaries. The job outputs they are built from (`results/ours/xr/`) are not in git:
  the queue force-syncs this branch between jobs and would revert a tracked output that a later job rewrites.
  They are on the laptop, on the Mac after `bash todo/pull_results.sh`, and on Drive as
  `xr_extended_metrics__<machine>.zip` (metric files only; the per-question arrays stay on the two machines).
- `FINDINGS.md`: what each finished job showed, in the order it finished, and what went wrong on the way.
- `scripts/make_figs.py`: draws the charts in `figs/` from the result files.
- `report/extended.pdf`: a supplement to the final report with the results so far (source `extended.tex`).
- `poster/poster_extended.pdf`: a third poster page with the same results (the two submitted pages are unchanged).
- `deck/project/`: ten backup slides for the presentation, published as a separate private deck. The submitted
  deck (`submission/presentation/`, `report/final/deck/`) is unchanged.

## The queue

| job | what it tests | needs | time on the RTX 3070 |
|---|---|---|---|
| `01_baseline_laptop` | Removes the two-machine mix from the live baseline: the 9 baseline chunks the Mac ran are rerun on the laptop. | agent server | 30 min |
| `02_adapter_ablations` | Is the small adapter the ceiling? Rank 4 / 16 / 64 / 256 / 768 (a full linear map). Do the fixed choices matter? Negatives 4 / 64, from the top 20 / 1,000 / random; 10 / 25 / 50 % of the training trajectories; faithful at 50 % coverage. | GPU | 30 min |
| `03_finetune` | Full fine-tuning of E5 with the Agentic-R recipe under C1 / size-matched C1 / C2 / G1, index frozen (all encoder weights learn through the query side), with 10 / 25 / 50 / 100 % of the training trajectories. | GPU | 15 min |
| `04_replay_ablations` | Read-passage demotion in replay; history budget 32 / 128 / 256. Also writes the per-state scores the breakdown needs. | GPU | 30 min |
| `05_demotion_live` | Read-passage demotion live, with question + sub-query and with the sub-query, both datasets. | agent server | 3.7 h |
| `10_twowiki` | Third dataset, 2WikiMultiHopQA: data, index, 7,000 rollouts, E1, E2, E3, fine-tuning. | internet, both | 5 h |
| `10b_twowiki_attention_variant` | Repairs the attention part of job 10: the rank combination and the RQ3 conditions on 2Wiki, with the attention variant its own development questions chose (all layers, no length normalisation) instead of the layer-24 default. | GPU | 5 min |
| `10c_attention_variant_seeds` | Replication of job 10b's finding (attention-weighted positives help on 2Wiki with its own attention variant): ten seeds, both variants, all three datasets. | GPU | 25 min |
| `11_bigger_encoder` | e5-large-v2 fine-tuned with the same recipe (index frozen). | internet, GPU | 40 min |
| `11b_bigger_encoder_musique` | Repairs job 11: its MuSiQue half went over the memory cap (HotpotQA peaked at 6.25 of the 6.4 GB allowed). Same recipe, cap raised to 92 %. | GPU | 20 min |
| `20_heads` | Attention from heads selected with the QRHead / CoRe scores instead of layer averages, for RQ3 (signal quality, adapter conditions) and RQ2 (history selection). | GPU | 3 h |
| `21_blockgold` | Evidence-blocked rollouts: gold passages can never be retrieved. How much EM survives? | agent server | 1.8 h |
| `30_live_seeds` | Adapter seeds 1 and 2 live on MuSiQue for C1 and C2: does the "+2 EM" survive reseeding? | agent server | 5.0 h (measured; 3.7 estimated) |
| `30b_label_ablations` | Which labels carry the adapter's training signal? (1) Label noise: the gold-passage condition with 10 / 25 / 50 / 100 % of its positives replaced by a wrong passage, a near one or a random one. (2) Wrong-answer trajectories against correct ones at equal size (the comparison of LRAT's Table 3), no filter at all, evidence coverage whatever the answer, and the four cells answer × evidence. (3) Answer-bearing passages as positives. Ten seeds, three datasets, both inputs; also scores answer-hit@3. | GPU | 18 min (measured; 50 estimated) |
| `30c_empty_search` | Closed-book rollouts: every search returns nothing. How much does the agent answer from its own weights? The direct test of the memory explanation for lucky answers (PathRouter). 2,000 questions on each of the three datasets. | agent server | 2.4 h (measured; 3 at most estimated) |
| `30d_modern_embedder` | RQ2 with a modern embedder that follows instructions (Qwen3-Embedding-0.6B, untuned, the family AgentIR, ITER and LRAT build on). The same search states and inputs as RQ2, plus the same history in AgentIR's reasoning format (`B2r` to `B6r`), at 64 and 256 history tokens, on the three datasets. Is "history adds nothing" a property of E5? Builds the Qwen3 index of both corpora first (it stays on the laptop). | GPU | 2.0 h (measured; 1.5 to 3 estimated) |
| `30e_trajectory_embedders` | The same replay with the two released fine-tunes of that embedder trained on agent trajectories: LRAT (its input is the search query) and ITER (its own structured input: question, the turn's reasoning, sub-query, earlier sub-queries, built exactly as ITER's code builds it). For ITER the parts of its input are switched on one at a time (`N0` to `N7`), and its reasoning slot is also filled with random and with attention-selected sentences. 64 history tokens, three datasets. Builds four indexes first (they stay on the laptop). | GPU | 2.6 h (measured; 2 to 4 estimated) |
| `31_retrievers_rerank` | The same search states with BM25, Agentic-R, Critic-Embed; reranking the top 20 after adding history. | internet, GPU | 6.2 h (measured; 3 estimated) |
| `32_adapter_depth20` | Repairs one cell of job 02: negatives from the top 20 (8 of them; 16 cannot be drawn). | GPU | 5 min |
| `32b_bigger_agent` | Search-R1 7B as the agent, 4-bit (it does not fit 8 GB otherwise): E5, question + sub-query, C2 adapter, and E5 with the gold passages blocked, on 500 questions. An attempt; fails cleanly if the server does not start or the 30.5 GB checkpoint has not finished downloading. Was job 12. | internet, agent server | 2.7 h |
| `32c_twowiki_attention_live` | The same finding live: 2,000 2Wiki test questions with the uniform-weight adapter and with the attention-weight adapter. | agent server | 1.8 h (measured; 1.9 estimated) |
| `32d_twowiki_blockgold` | Evidence-blocked rollouts on 2Wiki, where lucky answers sit in two-option questions: how much of the blocked score is a choice between two options? | agent server | 1.1 h (measured; 1.3 estimated) |
| `33_finetune_both` | Fine-tuning in the cited paper's own setting: the passage side learns too and the corpus is re-encoded after every run. Batch of 8 queries (16 do not fit 8 GB), seed 0. | GPU | 5.8 h (measured; 5.5 estimated) |
| `34_bigger_encoder_both` | An attempt: the same with e5-large-v2 on MuSiQue, C1 against C2, batch of 4. | GPU | failed after 90 s (batch 4 does not fit; see job 37) |
| `35_finetune_both_seed1` | Second seed of job 33. | GPU | 4.9 h (measured; 5 estimated) |
| `36_bigger_agent_retry` | FAILED 8 Dec (plugin 0.0.3 does not import under vLLM 0.22.1; removed again). Repair of job 32b: installs vLLM's BitsAndBytes plugin, stops waiting when the server process is gone, keeps each attempt's server log (`logs/xr/36_server_attempt<N>.log`); two attempts, then the runs of job 32b. | internet (one small package), agent server | 4 h, or 10 min if no server starts |
| `37_bigger_encoder_both_b2` | Repair of job 34 (batch 4 did not fit the card): e5-large-v2, both towers, MuSiQue, C1 against C2 with a batch of 2. Not comparable with the batch-8 runs of job 33. | GPU | 2.8 h (measured; 4 to 5 estimated) |
| `38_prev_queries` | RQ2 against the history ITER recommends: the earlier sub-queries of the trajectory (new inputs B7, B7q), with E5 and Qwen3-Embedding-0.6B on three datasets. | GPU | 0.7 h (measured; 1 estimated) |
| `39_twowiki_attention_live_seeds` | Seeds 1 and 2 of the uniform-weight and attention-weight adapters, live on 2Wiki, so that the live RQ3 comparison has three seeds. | agent server | 3.5 h (measured; 3.6 estimated) |
| `40_finetune_both_seeds` | Seeds 2 to 4 of both-tower fine-tuning on MuSiQue (C1, size-matched C1, C2), for an interval over five training seeds. | GPU | 3.7 h (measured; 4 estimated) |

About 34 hours up to job 32d, and 13 more for jobs 33 to 35 (the expensive fine-tuning runs, placed last on purpose).
Jobs are independent: a failed job is recorded and the queue goes on.

**What went wrong on 5 Dec.** The first version of job 03 ran the both-tower fine-tuning with a batch of 16 queries.
That needs about 7 GB; on Windows the driver does not fail but overflows into system memory, and the job crawled at
8.7 s per update for 5.5 hours before it was noticed and stopped. `finetune.py` now caps its GPU memory, prints the
seconds per update, never changes the batch by itself, and `--abort-slower-than` ends a crawling run.

**What went wrong on 6 Dec.** Job 11 lost its MuSiQue half to the memory cap (repaired by job 11b). Job 12 then sat
for three hours downloading the 7B agent (30.5 GB, not the 15 GB the job assumed; the connection stalled at
21.6 GB) while the GPU was idle. It was stopped by hand; the download continues in its own tmux session (`dl`)
and the job runs later as `32b_bigger_agent`, where it can wait at most 30 minutes for the files.

## Running it (from the Mac)

```bash
git push origin extended-research                       # the laptop takes code and jobs from this branch
bash todo/laptop.sh exec "git fetch -q origin extended-research && git checkout -q -f -B extended-research origin/extended-research"
bash todo/laptop.sh run xr "bash extended_research/queue_runner.sh"
```

- **Progress:** `bash todo/laptop.sh exec "cat logs/xr/queue.log; tail -3 logs/xr/*.log | tail -20"`.
- **Results back to the Mac, and the summary:**

```bash
bash todo/pull_results.sh
uv run python scripts/aggregate_chunks.py > /dev/null
uv run python extended_research/scripts/collect.py
uv run python extended_research/scripts/breakdown.py
```

- **Adding or fixing a job:** edit or add a file in `jobs/`, commit, push. The runner picks it up before its next job.
  To run a job again, delete its name from `logs/xr/done.txt` (or `failed.txt`) on the laptop.
- **Stopping:** `bash todo/laptop.sh exec "touch logs/xr/STOP"` stops after the current job;
  `bash todo/laptop.sh stop xr` stops now.
- The laptop only runs while the Mac's keep-alive connection is open (`bash todo/laptop.sh connect`); see `todo/README.md`.

## What was changed in the code for this

All additions are options that default to the submitted behaviour.

| file | addition |
|---|---|
| `src/earned_retrieval/adapter/train.py` | `--conds`, `--train-frac`, `--neg-depth 0` (random negatives), `--attention`, `--out-root`, `--no-save`; any dataset |
| `src/earned_retrieval/adapter/finetune.py` | new: full fine-tuning with the Agentic-R recipe |
| `src/earned_retrieval/history/replay.py` | `--demote`, `--rerank`, `--retriever` (BM25 and other dense retrievers), `--budget` with `--tag`, per-state output |
| `src/earned_retrieval/attention/head_scores.py`, `head_select.py` | new: per-head masses, QRHead / CoRe head selection |
| `src/earned_retrieval/attention/query_attention.py` | `--heads`: seed words from a selected head set |
| `src/earned_retrieval/agent/searchr1.py`, `cli.py`, `scripts/run_chunk.sh` | `--block-gold`, demotion with the question + sub-query input, another corpus |
| `src/earned_retrieval/data/build_corpus.py`, `paths.py` | 2WikiMultiHopQA; one corpus per added dataset |

## Not done, and why

- **A corpus ten times larger.** Would need about a million extra passages encoded and every live run repeated on it;
  not started.
- **A second, larger agent in full precision.** Needs a GPU with at least 16 GB.
- **An RLHF-style reward model for passage usefulness.** No human preference data; see `RESEARCH_NOTES.md` §4.
