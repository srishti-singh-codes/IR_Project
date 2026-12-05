# Ideas and decisions log

Running record of design discussions and the decisions they led to. Newest first. Each entry says what was
asked, what the evidence was, and what we decided (or left open). Post follow-ups on the Notes board; move
settled items into the plan.

---

## 5 Dec 2026 — E3 done (attention-selected history ties current reasoning); E4 live queue started

- **E3 (Table 1c), run on the laptop 3 Dec.** `history/replay.py` was rewritten from `rq_drafts/rq2_draft.pdf` (the old
  version matched 64 stored tokens by string, counted whitespace words, had no sentence reconstruction and no
  NewGoldRecall), with a new extraction pass `attention/query_attention.py` (0.75 s per trajectory, 2,200 per dataset).
  B6 − B2 on NewGoldRecall@3: −0.002 [−0.007, +0.003] (HotpotQA), +0.003 [−0.002, +0.008] (MuSiQue). B6 beats recent and
  random sentences by 2.5–7 points, so the selection is real, but it recovers what the current reasoning already holds.
  No history condition beats the best history-free input in the top 3; Recall@20 gains 3–10 points.
- **The input format decides more than the history does.** Q + q vs q alone: +4.8 points of new-gold recall on HotpotQA,
  −7.1 on MuSiQue (the full question keeps pulling first-hop passages that were already shown). The draft keeps Q in
  every history condition; a no-Q family was added for that reason.
- **Open choices in the draft, settled on development questions or fixed:** entropy direction (both extracted; dev
  picked low on HotpotQA, high on MuSiQue, with differences under half a point), layer 24 on both datasets (same depth as
  E1), no per-head ensemble, a stop-word filter on seed words.
- **E4 started 5 Dec 00:37 on the laptop** (`scripts/experiments/e4_live.sh`, tmux session `e4`, log `logs/e4_live.log`):
  live rollouts on the 2,000 test questions per dataset for Qq, Qq + reasoning, and the C2 / G1 / C1 adapters (seed 0,
  sub-query input); baseline = Table 1a's E5 row. The live loop gained the `Qq` and `Qq_reasoning` history modes
  (`history/live.py`, same 64-token sentence rule as the replay) and now logs the text the retriever actually encoded.
  Attention-selected history is not run live: vLLM does not expose attention and it ties B2 in replay.

---

## 3 Dec 2026 — E2 done: neither evidence filtering nor attention weighting helps in replay

- **Implementation.** `adapter/labels.py` and `adapter/train.py` were rewritten from the team drafts now in
  `research/papers/rq_drafts/` (the old code read pre-chunk paths, had no development split, used the all-layer attention
  instead of E1's layer 24 / eta = 1, and had no weighting, mined-negative or control conditions). The drafts were treated
  as a specification to test, not as ground truth. Run on the RTX 3070 laptop only; numbers in Table 1b (docs/TABLES.md).
- **Result.** With the sub-query input, C2 − C1 is +0.002 (HotpotQA) and −0.003 (MuSiQue) Recall@3; the attention mixture
  minus uniform weights is −0.000 / −0.001; shuffled attention is indistinguishable from real attention. Gold positives
  (G1) are the best row by under a point. Every weak condition gains about 2 points on MuSiQue and nothing on HotpotQA.
- **Problems found in the drafts.** (1) They feed the retriever `Format(Q, q)`, but the trajectories were collected with
  the sub-query alone; under that input the weak positives are another retriever's output, so every condition (C1
  included) gains ~7 points on MuSiQue by re-learning the sub-query retriever, and loses 3–6 points on HotpotQA where
  `<Q> [SEP] <q>` is already the better input (0.782 vs 0.639 Recall@3 frozen). (2) With the sub-query input the weak
  positives are E5's own top-3, so the conditions can differ only through trajectory selection. (3) A raw C2 − C1 gap
  must be read against the size-matched C1: the +2.2 points on HotpotQA under `<Q> [SEP] <q>` are exactly 0.000 against it.
- **Choices the drafts leave open, fixed here and not tuned:** K = 16 negatives from the frozen-E5 top-100, at most 4
  swapped in C4, input template `<Q> [SEP] <q>`, shared (T, lr, updates) selected on C1.
- **Laptop access.** The IR clone lives in the `srishti` Windows user's Ubuntu-24.04 (`/root/IR_Project`); the
  `fta_winlaptop` key logs into that account. `scripts/pull_laptop_results.sh` still expects an ssh host `winbox`.
- Next: E3 (needs an attention pass over the test trajectories), then E4 live rollouts if any adapter is worth it; the
  rank + attention combination test from 2 Nov is still open.

---

## 2 Nov 2026 — E1 done: both gates pass (go)

Teacher-forced attention pass over the 10,000 E5 train trajectories on the RTX 3070 (`--impl rows`, 34 min HotpotQA at
2.44 it/s, 55 min MuSiQue at 1.51 it/s), analysis in 8 s per dataset. Numbers in Table 2 (docs/TABLES.md) come from
`results/ours/attention/e1_{hotpotqa,musique}_e5.json`; the attention files are committed gzipped next to them
(15 + 21 MB) and backed up with everything else (`~/Backups/IR_Project`).

- **Verdict: go on both datasets.** Lucky share 16.5 % / 27.1 % of correct answers (gate ≥ 5 %); within-step AUC of
  the post-read attention mass 0.754 [0.745–0.762] (HotpotQA) and 0.713 [0.704–0.721] (MuSiQue), shuffled control
  0.50. The dev split chooses layer 24 = ⌊2L/3⌋ with η = 1 on both datasets; layer 18 is at or below chance (0.41 /
  0.41 dev), layer 12 barely above it. So the proposal's "middle layer" guess was wrong and the later-third layer is
  the one to use for φ_t in E3 and for the C3/C4 labels in E2.
- **The honest caveat.** The retriever's own rank (−slot) separates gold from non-gold within a step better than
  attention does (0.880 / 0.840 vs 0.754 / 0.713). Attention is not a better gold detector than E5; its value is that
  it needs no gold annotation and that it carries information beyond rank (pooled position-adjusted AUC 0.637 / 0.629,
  CIs far from 0.5). The claim RQ3 can support is "attention adds to rank", not "attention finds gold". Cheap test to
  add before the final report: within-step AUC of rank + attention (logistic combination fitted on the dev split) vs
  rank alone, with the paired bootstrap.
- **Bugs fixed on the way (all before any number was recorded).** (1) The first launch used eager attention and died
  at trajectory 74 with a CUDA illegal address on the 8 GB GPU; `--impl rows` recomputes only the needed rows from Q/K
  under SDPA (agrees with eager to 0.15 % inside one forward). (2) The first analysis recomputed every step AUC inside
  every bootstrap resample and had not finished after 40 min; it now computes step AUCs once and resamples questions
  over them (identical estimator, rank-based AUC equal to sklearn's to 1e-16). (3) Row convention and J_t window
  aligned with proposal §3.4 after the audit against the milestone PDF (rows $u_k-1$, first W = 128 post-read tokens).
- Reproducibility check: the laptop-produced `e1_hotpotqa_e5.json` and a Mac rerun of the analysis on the pulled
  attention file are identical to the last digit (seeds fixed; the attention file itself is the laptop's).
- Headroom note for E2/E4 planning: EM among full-coverage trajectories is 70 % (HotpotQA) and 53 % (MuSiQue) against
  59 % / 29 % overall, and 60 % of MuSiQue trajectories miss evidence, so MuSiQue is where a better retriever can move
  EM; HotpotQA has little retrieval headroom left.
- Next: E2 adapter label conditions (C1/C1p/C2/C3/C4, size-matched, 3 seeds) and E3 replay conditions. The laptop's
  vLLM server is down (E1 did not need it); relaunch it before any rollout.

## 31 Oct 2026 — E5 train-split rollouts done (the E1 pool)

- All 28 train chunks (4 × 375 + 10 × 350 per dataset = 5,000 each) ran on the RTX 3070 laptop between 15:38 and
  18:36 EDT under the WSL keep-alive (vLLM-CUDA bf16, 8 workers; 6.8 s/q HotpotQA, 9.1 s/q MuSiQue). Pulled with
  `scripts/pull_laptop_results.sh`, audited (`results/bench/audit_v2_train_e5.txt`: 298 pass, 48 informational warn,
  0 fail), aggregated (`results/aggregated/<ds>_train_e5_subquery.*`), zipped into `to_export/results/`, and backed
  up to `~/Backups/IR_Project` (`scripts/backup_results.sh`, 1,076 files).
- Train-split E5 numbers: HotpotQA EM 0.591 / Rec 0.835 / Full 0.706, MuSiQue EM 0.290 / Rec 0.630 / Full 0.401,
  within the test-split 95 % intervals, so the pools are not a different population from Table 1a.
- Table 2 label mix filled (docs/TABLES.md): lucky trajectories are 9.7 % (HotpotQA) and 7.9 % (MuSiQue) of all,
  16.5 % / 27.1 % of correct ones, so the RQ1 "lucky ≥ 5 %" gate passes before any attention work. Next is E1's
  attention pass (`scripts/experiments/e1_attention.sh` still addresses pre-chunk paths and must be pointed at
  `results/aggregated/<ds>_train_e5_subquery.jsonl.gz`), then E2–E4.

## 30 Oct 2026 — v2 round running on two machines; audit on the v2 files

- **Pipeline v2 finished 15:29** (data → prefix check → chunks → 4 indexes → pack → chunks 1, 2 + overlap of both
  datasets → audit). The Mac follow-on queue (`QUEUE_mac.txt`: c3 of both datasets, then the two overlap slices again)
  started by itself; the laptop (RTX 3070, WSL2, vLLM-CUDA, same fixed settings) works down `QUEUE_win.txt` from the
  other end and its files are pulled with `scripts/pull_laptop_results.sh` into `results/machines/<machine>/` (verbatim)
  and `results/chunks/` (disjoint chunks only). Measured per the queue-split commit: ~0.86 s per trajectory on the
  laptop against ~6 s effective on the Mac at 8 workers, so the laptop owns 26 of the 32 test chunks.
- **Audit on v2 (25 files): 276 pass, 32 warn, 0 fail**, after one classification change. Two trajectories (one in
  HotpotQA c1 BM25, one in MuSiQue c2 Agentic-R) had the agent write `<information>` itself, with no `<search>` tag
  before it (once inside its think block, once straight after `</think>`). Search-R1's own loop stops only on
  `</search>` variants, so the reference implementation would produce the identical text; the audit now reports this as
  **F7d WARN** (like F7c for `</search]`) and excludes those trajectories from the F4 block check, while **F7** became a
  direct engine test: a well-formed `</search>` followed by anything but the inserted block (0 cases in every file).
  Four F7c and two F7d trajectories out of ~3,000 so far; they stay in the tables as the model's own behaviour.
- **Corpus-size effect** (chunk 1, same 125 questions, 44,666 → 122,003 passages): gold recall −0 to −7 points on
  HotpotQA and −3 to −6 on MuSiQue; EM within the n = 125 noise except MuSiQue BM25 (−10). Ranking unchanged; the v2
  snapshot block is in docs/TABLES.md and is regenerated as chunks land.
- **18:00: both queues ran dry.** Mac finished c3 of both datasets and the overlap reruns at 17:55 (audit over all 38
  files: 419 pass, 46 warn, 0 fail); the laptop finished a 19-item queue at 17:44 with 17 chunks complete (its queue
  runner was started on the first 19 entries of `QUEUE_win.txt`; the remaining 9 chunks and Critic-Embed on both overlap
  slices need a restart there). The Mac took the four chunks at the far end of the laptop's queue (c4of4 and ext-c01 of
  both datasets; noted in CHUNKS.md) so the night is not wasted; if the laptop's queue is restarted it skips nothing
  unless the Mac's files are pulled first, so pull before restarting.
- **Cross-machine agreement (overlap slices, 50 questions × 6 retriever/dataset cells):** per-question EM agreement
  74–88 %, recall agreement 68–96 %; per-machine means within 0–8 EM points in both directions (n = 50 noise ±13) and
  within 3.5 recall points. Greedy decoding on two kernel stacks diverges on about one trajectory in six, without a
  systematic direction, so mixed-machine cells stand and the divergence is the engine-variance line of Table 4
  (docs/TABLES.md). `aggregate_chunks.py` now reads other machines' overlap copies from `results/machines/`.
- `aggregate_chunks.py`: the "machines" column now counts distinct machines (it was counting machine/engine/commit
  combinations, so the Mac alone showed as 2–3); the combinations are kept in each metrics.json as `configs`.

- **21:13: Table 1a test split complete (16,000 / 16,000 trajectories).** The laptop's follow-on tmux session never fired
  after its 17:44 "queue done", so it sat idle until 20:04, when the remaining eight items (Critic-Embed on both overlap
  slices, musique ext-c01, ext-c02/c03 of both datasets, musique ext-c04) were restarted from `QUEUE_win_rest.txt`;
  musique ext-c01 went back to the laptop because the Mac's runner had never started it (CHUNKS.md). Mac finished
  hotpotqa ext-c01 at 20:37. Final split: Mac 8 chunks (c1–c4 of both datasets), laptop 24 (ext c01–c12 of both), both
  machines on both overlap slices. Pull → audit → aggregate: **1,517 pass, 173 warn, 0 fail over 140 files**; every cell
  2,000 / 2,000. Numbers in docs/TABLES.md (Table 1a filled, agreement block) and in the Milestone 1 report.
- **Findings at n = 2,000 (95 % half-width ±2.2 EM / ±1.2–1.5 recall points):** dense retrievers earn 7–10 (HotpotQA) and
  6–7 (MuSiQue) more gold-recall points than BM25 at a 2–3 point EM gap; 25 % of BM25's correct HotpotQA answers and
  39–44 % of every retriever's correct MuSiQue answers are lucky (Rec < 1) while correct-with-no-gold stays < 1 %; the
  released Agentic-R_e5 and Critic-Embed are within two recall points and about one EM point of plain E5 under this agent.
  Cross-machine agreement (overlap slices, 8 cells): EM 74–90 %, recall 68–96 % per question; per-machine means within
  0–8 EM / ≤ 6 recall points, both directions.
- **Numbers never typed by hand.** `aggregate_chunks.py` now also emits Full (Rec = 1), 95 % half-widths (EM, Full, Rec),
  s/q per machine and per-machine means in the agreement table; `scripts/table1a_tex.py` writes the report's Table 1
  (`report/milestone1/table1a.tex`), the agreement rows and a macro file (`numbers.tex`: `\ERemhpe`, `\ERluckymqce`, …)
  from the metrics JSON, and prints the docs/TABLES.md rows. Re-run both after any aggregate; `tectonic main.tex` then
  rebuilds the PDF. Measured cost: ~11 min per 125-question chunk and retriever on the Mac (42 s wall-clock per trajectory
  at 8 in flight) vs ~2 min on the RTX 3070 (8 s); the whole test table ≈ 30 Mac-hours or 6 GPU-hours.

### Still open

- Train-split rollouts (E5 only; 5,000 × 2 questions) for E1/E2 now that the test chunks are through.
- Table 0 retrieval-only rows re-measured on the v2 corpus.
- Teammates with GPUs: claim chunks in `downloadable_files/chunks/CHUNKS.md` (take from the end of the laptop's queue).

---

## 29 Oct 2026 — inference engines, sample sizes, splitting work across the team

### Which inference setup, if the metric is trajectories per hour?

The objective is total wall-clock for a fixed set of questions, i.e. **trajectories per hour**, not decode
tokens/s. A trajectory re-processes its whole growing context every turn (about 160 + 700 + 1,400 prompt tokens
for two searches, against roughly 300 generated tokens), so prefill speed and prefix caching matter more than
decode speed.

| setup | s / trajectory (measured, single stream) | trajectories / hour | notes |
|---|---|---|---|
| Transformers on MPS (current loop) | 46 | ~80 | batching gives nothing on MPS |
| MLX in-process | 14 | ~250 | batching across questions would need our own scheduler |
| vllm-metal server, 1 sequence | 15 | ~240 | |
| vllm-metal server, 8 concurrent | ~8–10 (estimated from throughput run) | ~400 | continuous batching + prefix caching |
| vLLM on a CUDA box | — | several × the above | same settings, same code path |

**Decision:** on Macs, serve the bf16 MLX conversion with vllm-metal and keep several questions in flight. Fix one
batching setting (`--max-num-seqs 8`) and use it for pilots *and* finals, because concurrency makes greedy output
run-dependent. Report a repeat-run delta on a 100-question subset in the cost table (Table 4).

### Quantization?

Not for any reported row. (1) A quantized agent is a different policy from the released bf16 one; RQ2/RQ3 read
attention from that model, so the signals would belong to the approximation. (2) It speeds up decode, which is
memory-bound, but our cost is prefill (compute-bound) and retrieval, so the gain per trajectory is small.
(3) We never use published numbers, so quantizing would not force re-running other papers; it would only make our
numbers harder to relate to theirs qualitatively. Use 4-bit only to debug code paths.

### How many questions, ignoring feasibility?

Test questions decide whether noise dominates. Paired comparison on the same questions, 80 % power, two-sided 0.05:

| detectable difference | EM (disagreement rate ≈ 0.2) | gold recall (paired SD ≈ 0.3) |
|---|---|---|
| 5 points | ~630 questions | ~280 |
| 3 points | ~1,750 | ~780 |
| 2 points | ~3,900 | ~1,760 |

Unbiased answer: **2,000 test questions per dataset** resolves 3-point EM effects and 2-point recall effects;
the course budget's 500 resolves 5-point recall effects comfortably and 5-point EM effects marginally.

Train questions decide whether the smallest label cell is large enough. The adapter (25K parameters) saturates
at a few thousand pairs; the binding cell is evidence-filtered MuSiQue (~15–25 % of trajectories survive full
coverage): 1,500 train questions × 2.3 searches × 0.2 ≈ 700 pairs. **5,000 train questions per dataset** gives
~2,500 such pairs and a comfortable margin for size matching and seed stability; beyond that, returns go to full
encoder fine-tuning (Phase 2), not the adapter.

### Splitting the test (and training) trajectories across five people

Yes, and **split by question, not by retriever**: each person takes a slice of question ids and runs every
retriever on that slice, so every comparison is within-question and within-machine and machine effects cancel in
the paired bootstrap. Two Macs are like two engines (different chips, macOS and MLX versions change bf16 rounding).

Protocol:
1. Same engine, same batching setting, same model files (bf16 MLX conversion, by hash), same corpus (seed 0,
   44,666 passages), same code commit, for everyone.
2. Every trajectory record carries machine, engine and commit (field to add to the loop).
3. A shared 50-question overlap slice is run by everyone; cross-machine EM / recall agreement goes into Table 4.
4. A manifest (question id → person) is committed so nothing is run twice; results merge by question id.
5. Trajectory files are committed gzipped under `results/` (~8 KB per trajectory; Table 1a ≈ 30 MB) so there is
   one source of truth.

5 people × 400 questions = 2,000 trajectories per round: one round = Table 1a for 500 questions × 2 datasets × 2
retrievers; two rounds = all four retrievers, or one round = 1,000 questions per dataset for two retrievers.

### Does training need one machine?

Only the cheap part. Rollouts of the 3,000 training trajectories and the attention pass are inference and split
like the test runs. Label building, size matching, adapter training (minutes on CPU from cached vectors) and
evaluation are central: one person, one script, three seeds.

### Engine parity facts (from the 12-question runs; details in SPEED_ON_MAC.md)

- All engines run the same bf16 weights, greedy; no quantization anywhere (checkpoint is fp32 on disk).
- Outputs still differ: bf16 accumulation order differs across kernels; greedy argmax amplifies last-bit ties.
  First query identical to Transformers on 5/12 (MLX) and 7/12 (vllm-metal); second query 4/7 and 4/9; EM
  identical 12/12 and 11/12. Paths diverge more with context length; outcomes are stable.
- vllm-metal verified: identical tokenization to Transformers, stops at `</search>`, no fabricated passages.
  Earlier fabricated `<information>` text came from timing scripts that sent no stop strings.
- Concurrent requests change greedy output on the same engine: one engine **and** one batching setting per table.

### Decided later the same day (implemented)

- **`downloadable_files/`**: one person builds data + indexes, uploads zips to Drive, everyone else downloads and
  sha256-verifies against the committed `MANIFEST.json`. Index files carry a corpus fingerprint in their name
  (`union-n44666-aa714a82__e5-base-v2__v1.npy`), so a matrix cannot be paired with a different corpus. Formats are
  NumPy / JSON / UTF-8 and load identically on macOS, Windows and Linux.
- **Four chunks, not five**: each dataset's test (500) and train (1,500) questions are split by seed 0 into four
  disjoint named chunks (125 / 375 questions) plus a 50-question test overlap slice; `er rollout --chunk <name>`
  writes to `results/chunks/<name>/` with machine / engine / commit per record; `scripts/aggregate_chunks.py` merges
  and reports coverage and cross-machine agreement.
- **`to_export/`** at the repo root is the staging folder for anything that must go to Drive after a run; Claude
  creates it after every completed run and reminds at the end of each chat (repo `CLAUDE.md`).
- Critic-Embed index: built (encoder fixed to 1.5 s / batch on MPS: SDPA attention swap, fp16, resumable shards).
- **Engine layer done** (`agent/engines.py`): `er rollout --engine transformers | openai | mlx`, same loop, same
  protocol; vllm-metal is served by `scripts/serve_agent_vllm_metal.sh` (fixed `--max-num-seqs 8`) and used with
  `--workers 8`; the MLX bf16 folder comes from `scripts/convert_agent_mlx.sh`. 20-question agreement (SPEED_ON_MAC.md §5.1): recall identical on all engines, EM within 1–3 questions,
  vllm-metal × 8 workers = 5.8 s per trajectory (~620 / hour) vs 42 s for Transformers. Decision stands: vllm-metal + 8 workers for every Mac table; Transformers is the CUDA
  fallback; vLLM on CUDA uses the same `openai` engine.

- **Sleep is the enemy of timing numbers.** The first overlap-slice run on 29 Oct took 109 min for 50 questions
  because the Mac (on battery) cycled through maintenance sleep after the session's keep-awake lapsed; the same
  setup had just done 500 trajectories in 48 min. `scripts/run_chunk.sh` now runs under `caffeinate`; per-record
  `secs` from that one run (hotpotqa-test-overlap50, bm25 and the start of e5) must not be used for Table 4.
  EM / recall are unaffected (greedy, same server settings).

- **First full chunk round audited (29 Oct evening).** 16 runs (2 datasets × chunk 1 + overlap × 4 retrievers,
  1,400 trajectories, vllm-metal × 8): `scripts/audit_baselines.py` passes every leakage and protocol check
  (train/test disjoint; every `<information>` block equals the corpus text of the logged ids; retrieval spans the
  whole union corpus, 40–76 % of retrieved passages come from the question's own candidate set; prompt = Search-R1's;
  one engine / one worker count / released agent per file). Two things learned:
  (1) the agent sometimes writes `</search]` (2 of 1,400 trajectories): no stop string fires and it invents its own
  `<information>` text. Search-R1's own stop rule behaves the same, so it stays as agent behaviour; the audit lists
  these as a warning. (2) vllm-metal's `--max-model-len 4096` was below the loop's worst case (a 4-search MuSiQue
  trajectory reaches ~4,100 tokens); a prompt over 3,584 tokens got HTTP 400 and killed one run (Critic-Embed,
  MuSiQue chunk 1, at 78/125). Transformers has no such cap, so the server now runs at 8192 (capacity only; outputs
  unchanged), a 400 is logged as a `max_tokens` stop instead of an exception, and one failing question no longer
  aborts a chunk. Completed runs were unaffected (the error aborts before anything is written).

### Decision (29 Oct, evening): go to the unbiased sample sizes now

2,000 test / 5,000 train per dataset (the power-analysis answer above), built as a prefix extension of the v1 sample
so the 500 / 1,500 already-run questions keep their ids and chunk names. Cost accepted: the union corpus grows 2.7× (44,666 → 122,003 passages, tag `union-n122003-724357a3`),
so all four indexes are rebuilt (~5 h on the Mac with the fast encoder) and the finished v1 trajectories are rerun on
the new corpus (retrieval over a different corpus is a different experiment; v1 stays archived as the small-corpus
sanity table). Chunk layout: the old 4 chunks per split stay; `make_chunks.py --extend` adds extension chunks
(125 test / 350 train questions each) for the new questions. Full Table 1a is now 2,000 × 2 datasets × 4
retrievers = 16,000 trajectories ≈ 30 Mac-hours at 8 workers, i.e. ~6 h each across five people; training rollouts
(5,000 × 2, E5 only) another ~20 Mac-hours. `scripts/pipeline_v2.sh` does build → verify prefix → chunks → indexes →
manifest → rerun chunks 1–2 + overlap → audit, unattended.

### Still open (29 Oct; both closed the same evening)

- ~~Implement the vllm-metal / MLX engine option in the loop (batched), with machine/engine/commit fields.~~ Done (engine layer).
- ~~Decide the real test size (500 vs 1,000 per dataset) once the per-person throughput is measured.~~ 2,000 / 5,000 (above).

---

## 28 Oct 2026 — freezing, proposal corrections (see tutorial Parts IV–V and research/notes/paper_deep_dives.md)

Agent stays frozen (it is what makes RQ1–3 attributable); adapter grid first, then full E5 fine-tuning for four
cells; nine corrections to the proposal recorded (AgentIR's training-free baseline, the 42 %/47 % definition,
C3 deferred, position calibration, attention cost, novelty claims, EKA budget, compute estimate, label wording).
