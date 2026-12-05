# Guide to the final report: what each section says, why, and where everything lives

Written 5 Dec 2026. Read this next to `report/final/main.pdf`. It explains every section of the report in plain
words, so you can rewrite it yourself, and for each claim it gives the code that produced it and the file on this Mac
that holds the result. All paths start at the repository folder:

```
/Users/srishtisingh/Github/IR_Project
```

Contents

1. The project in one page
2. Vocabulary you need
3. Section by section (Abstract → Member contributions)
4. Where the code is
5. Where the results are
6. How to read each kind of result file
7. How every number in the report is produced, and how to rebuild the PDF
8. What is still missing from the report

---

## 1. The project in one page

A **search agent** answers a hard question by searching several times. Ours is Search-R1 (a 3-billion-parameter
model). In one **turn** it writes some reasoning, writes a search query (the **sub-query**), and reads the three
passages a **retriever** returns. After at most four turns it answers. We never change the agent ("frozen").

We asked whether three things the agent already tells us for free can make the retriever better:

| | signal | idea | answer we found |
|---|---|---|---|
| RQ1 | Did the agent actually retrieve the gold evidence? | Do not train the retriever on "lucky" runs (right answer, evidence missing). | No measurable gain. |
| RQ2 | What does the agent attend to while writing its query? | Give those history sentences to the retriever. | Ties simply giving it the current reasoning. |
| RQ3 | Which passage does the agent attend to after reading? | Use that as a training weight for the passage. | Ties uniform weights (and shuffled weights). |

The honest summary: **the signals are real, the interventions do not help in our setting.** Lucky answers exist
(16.5 % and 27.1 % of correct answers) and attention does point at gold passages (AUC 0.75 and 0.71). But none of
the three ideas beats its matched baseline, and what moved retrieval most was something we did not plan to test:
whether the retriever is given the original question along with the sub-query.

This is a **negative result**. That is a legitimate thing to report. The value of the report is in the *controls*
(size-matched, shuffled, same-input) that show the nulls are real and that two apparent wins were artefacts.

---

## 2. Vocabulary you need

| term | meaning |
|---|---|
| trajectory | one full run of the agent on one question: reasoning, queries, passages read, answer |
| turn / step / state | one search inside a trajectory |
| gold passages | the passages the dataset marks as the supporting evidence for a question |
| EM | exact match: 1 if the agent's answer equals the gold answer after normalisation, else 0 |
| coverage / Rec. | share of a question's gold passages that appeared in any turn of the trajectory |
| faithful | correct answer **and** every gold passage was retrieved |
| lucky | correct answer but at least one gold passage was never retrieved |
| Recall@3 | share of the question's gold passages among the top 3 results of one search |
| NewGoldRecall@3 | same, but counting only gold passages the agent has **not** been shown yet |
| replay | take the logged search steps and re-run only the retrieval with a different retriever/input; the agent is not re-run |
| live rollout | actually run the agent again with the changed retriever and score its answers |
| adapter | a tiny trainable layer (24,576 numbers) applied to the query vector; the only thing we train |
| weak positive | a passage treated as "good" for training only because it was shown in a kept trajectory |
| paired bootstrap, 95 % interval | resample the test questions 2,000 times and recompute the difference between two methods; the middle 95 % of those differences is the interval. **If the interval contains 0, we cannot claim a difference.** |
| development (dev) questions | 200 training questions held out; every setting is chosen on them, never on test |
| AUC | probability that a gold passage gets a higher score than a non-gold one (0.5 = coin flip, 1.0 = perfect) |

Condition names used everywhere:

- **C1** train on all correct trajectories · **C2** only faithful ones · **C3** lucky ones down-weighted by α ·
  **C4** C2 with some negatives taken from lucky runs · **G1** gold passages as positives (a reference, uses gold) ·
  **C1 size-matched** C1 cut down to as many trajectories as C2.
- **C2-matched** uniform weights · **R3-A** attention weights (β = 0.5 mixture or β = 1 full) · **R3-B** weights from
  the retriever's rank · **R3-C** attention weights shuffled within the step.
- **B0** sub-query only · **B1** question + sub-query · **B2** B1 + current reasoning · **B3** B1 + most recent
  sentences · **B4** B1 + random sentences · **B5** B1 + attention keywords · **B6** B1 + attention-selected sentences.
- Input names: `q` = sub-query alone, `Qq` = `<question> [SEP] <sub-query>`.

---

## 3. Section by section

For each section: what the course asks for, what ours says, and the points you must keep if you rewrite it.

### Abstract
**Asked:** the research questions, your contribution or hypothesis, the main insights; no numbers.
**Ours:** three signals from a frozen agent; each tested by a controlled comparison; premises hold, interventions tie
their baselines; input format matters more; we report the controls.
**Keep:** it must say plainly that the hypotheses were *not* confirmed. Do not add numbers here.

### 1 Introduction
**Asked:** why it matters, what is open, your questions, how you investigated, contributions and findings.
**Ours:** agents are trained against a fixed retriever, which is a bottleneck; recent papers train retrievers from
agent trajectories but (a) keep runs because the answer was right, (b) pass whole chunks of history, (c) need a
second LLM to label passages. We test a cheaper signal for each. Four steps: measure the premises, train the
adapter under matched conditions, replay input conditions, live rollouts.
**Contributions to claim (and only these):** the controlled comparisons, the reusable implementation, the two
confounds we identified. Do not claim an improved retriever; we did not get one.

### 2 Related work
**Asked:** organise by idea, name the gap, say how you differ.
**Ours:** three paragraphs, one per gap, taken from Milestone 1 and shortened, plus one sentence on how we differ:
prior work reports end-to-end gains of a whole method; we isolate one signal at a time against a baseline that
differs in that signal only.
**Source text you can expand from:** `report/milestone1/overleaf_main.tex`, section "Motivation and Related Work";
paper notes in `research/notes/`; the PDFs in `research/papers/litreture survey/`.

### 3 Problem statement and research questions
**Asked:** inputs, outputs, precise questions, notation.
**Ours:** a trajectory τ = (Q, r₁, q₁, D₁, …, A); the retriever's **input** is a text built from the sub-query,
the question and the history; its **output** is the top-3 passages. Correctness C, coverage e, faithful/lucky.
Then RQ1–RQ3 as one sentence each.
**Keep:** the sentence that faithful/lucky are *operational labels* (coverage does not prove the agent used the
passage). A grader will ask.

### 4 Approach
**Asked:** components, how they interact, what is original, design choices.
**Ours, in plain words:**

- *Shared retriever.* E5 turns the query into a vector z. The adapter changes it slightly:
  ẑ = normalise(z + U·V·z). U starts at zero, so at the start nothing changes. Passage vectors never change.
- *Loss.* For one search step, every shown passage is a "positive". Each positive is compared against 16 fixed
  "negatives" (passages E5 ranked in its top 100 that were not shown and are not gold). The loss pushes the query
  towards positives and away from negatives. Losses are averaged within a trajectory, then over trajectories, so
  long trajectories do not count more.
- *RQ1* changes **which trajectories count and how much** (C1, C2, C3) or **which negatives** (C4).
- *RQ3* changes only **the weight of each positive inside a step** (uniform vs attention).
- *RQ2* trains nothing; it changes **the text given to the retriever**.

**How attention is read (RQ2 and RQ3).** We feed the finished trajectory text through the agent once
("teacher forcing") and read the attention of the tokens we care about: for RQ3 the first 128 reasoning tokens
written right after the passages (how much they look at each passage); for RQ2 the tokens of the search query (which
history words they look at). For each token we use the attention row that *predicted* it.

**Original vs adopted.** Original: the evidence-coverage conditions for retriever training, attention-selected
history at sentence level for an agent, attention-weighted positives with rank/shuffle controls, all code. Adopted:
the Search-R1 agent and prompt, E5, the released Agentic-R and Critic-Embed retrievers, the contrastive loss.

**Design choices to state:** freeze agent and encoder so every difference is attributable; a tiny adapter so three
seeds and every control are affordable; all settings chosen on 200 dev questions; the shared training settings are
chosen once on C1 and reused (so no condition gets its own tuning advantage, though C1 gets a slight one).

### 5.1 Datasets
HotpotQA (distractor setting) and MuSiQue (answerable subset): both mark gold supporting paragraphs. 5,000 train and
2,000 test questions per dataset (seed 0). One shared corpus of 122,003 passages = every candidate paragraph of every
sampled question, so gold passages and distractors are all in the index. This is much smaller than full Wikipedia;
say so (it is in Limitations).
Files: `downloadable_files/data/{hotpotqa,musique,union}/`, description in `docs/DATA.md`.

### 5.2 Evaluation
Two kinds, and the report must keep them apart:

- **Replay** answers "did the retriever find more evidence?" on fixed logged search steps. Metric for RQ1/RQ3:
  Recall@3. Metric for RQ2: NewGoldRecall@3. Averaged within a question first, then across questions.
- **Live** answers "did the agent's answers change?": EM, F1, coverage, lucky share.

Fairness: same agent, prompt, corpus, top-3, turn limit in every row; every comparison on the same questions.

### 5.3 Setup, code, baselines
Model versions, the hyperparameter search (temperature, learning rate, up to 10 epochs, searched on C1), cost
(about 2 s per condition, 0.4–0.75 s per trajectory for attention). What we implemented. The repository link.
Baselines: BM25, E5, Agentic-R, Critic-Embed as retrievers (Table 1), and for each RQ the condition that differs in
one factor only.

### 5.4 Results (what each table shows)

| report item | what it shows | the one thing to read off it |
|---|---|---|
| Table 1 | four released retrievers under the frozen agent, live | dense ≈ each other; 13–44 % of correct answers are lucky |
| "Premises" paragraph | E1 | lucky share 16.5 / 27.1 %; attention AUC 0.754 / 0.713; rank is better (0.874 / 0.835); rank + attention adds +0.002 / +0.006 |
| Table 2 | RQ1 and RQ3 replay, sub-query input | every row within about half a point of every other row; G1 best by < 1 point |
| Table 3 | RQ2 replay | B6 ≈ B2; B6 > B3 > B4; B0 vs B1 flips between datasets |
| Figure 1 | the six key paired differences | the primary ones sit on zero; only "attention vs random" is clearly positive |
| Table 4 | live rollouts (E4) | question + sub-query: 0 on HotpotQA, −5.3 EM on MuSiQue; adapters: ~+2 EM on MuSiQue only; C2 ≈ C1 |
| Table 5 | two other agents, 500 questions | no retriever separates from E5 under either agent |

### 5.5 Analysis (the argument, RQ by RQ)

**RQ1.** Compare C2 with C1 in Table 2: +0.2 points on HotpotQA, −0.3 on MuSiQue; the sign flips, so there is no
effect. *Why:* with the sub-query input, the "positives" are simply what E5 already returned, so C1 and C2 teach
the same thing on slightly different sets of questions. Even training on gold (G1) gains under a point, so the
small adapter cannot move much. *The trap:* with the `Qq` input, C2 beats C1 by 2.2 points on HotpotQA, which looks
like a win for filtering, but C2 exactly equals a C1 cut to the same size (0.0). The gap was caused by training on
fewer trajectories, not better ones.

**RQ2.** Compare B6 with B2 in Table 3: −0.2 and +0.3 points; intervals include zero. Attention is not random
(B6 beats random sentences by 6–7 points and recent sentences by about 3), but it mostly re-selects what the agent
just wrote in its reasoning. No history condition beats the best plain input in the top 3; history does raise
Recall@20 by 3–10 points. Adding the question helps on HotpotQA (+4.8) and hurts on MuSiQue (−7.1), because on 3-
and 4-hop questions the full question keeps retrieving passages the agent already read.

**RQ3.** Compare R3-A with C2-matched: within ±0.2 points. The shuffled control scores the same, which tells us the
adapter is insensitive to how positives are weighted, rather than the attention signal being bad. Supporting fact
from E1: attention adds at most half an AUC point beyond the retriever's own ranking.

**Limitations to keep:** baselines matched or beat us everywhere; small adapter (full fine-tuning might differ);
replay scored against whole-question gold; small gold-complete corpus; negatives not tuned; layer averages rather
than selected heads; one agent and one encoder; live baseline rows mix two machines (differences under ~2 EM points
are not evidence).

### 5.6 Conclusion
One paragraph: signals real, interventions not useful for this setup; the main condition is the size and position
of the trained part (a query-side adapter trained on the retriever's own outputs).

### Member contributions
**Not written.** The text in the PDF is the *planned* roles from Milestone 1, marked TODO in red. Each member must
replace it with what they actually did.

---

## 4. Where the code is

| what | file | entry point |
|---|---|---|
| Agent loop, live rollouts | `src/earned_retrieval/agent/searchr1.py`, `agent/engines.py` | `uv run er rollout ...` |
| Retrievers and index | `src/earned_retrieval/retrieval/encoders.py`, `index.py` | `er build-index`, `er retrieval-eval` |
| Metrics, faithful/lucky label | `src/earned_retrieval/eval/metrics.py` (`label_trajectory`) | used everywhere |
| Dev split (200 questions) | `src/earned_retrieval/eval/splits.py` | `dev_qids` |
| E1 attention after reading (RQ3 signal) | `src/earned_retrieval/attention/teacher_forced.py` | `scripts/experiments/e1_attention.sh` |
| E1 analysis (AUCs) | `src/earned_retrieval/attention/analysis.py` | same script |
| Rank + attention test | `src/earned_retrieval/attention/rank_combo.py` | `bash todo/03_rank_plus_attention.sh` |
| E2 conditions and teacher weights (RQ1, RQ3) | `src/earned_retrieval/adapter/labels.py` | — |
| E2 adapter, loss, training, replay, bootstrap | `src/earned_retrieval/adapter/train.py`, `adapter/model.py` | `scripts/experiments/e2_adapter.sh` |
| E3 query-token attention (RQ2 signal) | `src/earned_retrieval/attention/query_attention.py` | `scripts/experiments/e3_history.sh` |
| E3 history units (sentences, words) | `src/earned_retrieval/history/sources.py` | — |
| E3 replay of B0–B6 | `src/earned_retrieval/history/replay.py` | same script |
| E4 live input modes | `src/earned_retrieval/history/live.py` | `scripts/experiments/e4_live.sh` |
| Merge live chunks into tables | `scripts/aggregate_chunks.py`, `scripts/compare_live.py` | `bash todo/02_e4_tables.sh` |
| Report numbers and figure | `report/final/make_tables.py` | see section 7 |
| Running things on the laptop | `todo/` (README there) | — |

Each file starts with a comment block that states exactly what it implements; `adapter/train.py` and
`history/replay.py` are the two to read for the method.

## 5. Where the results are

| experiment | report section | result files on this Mac |
|---|---|---|
| Table 1 (released retrievers, live) | 5.3, Table 1 | `results/aggregated/<dataset>_test_<retriever>_subquery.metrics.json`, `results/aggregated/TABLE1a.md` |
| E1 premises | 5.4 "Premises" | `results/ours/attention/e1_hotpotqa_e5.json`, `e1_musique_e5.json` |
| Rank + attention | 5.4 "Premises" | `results/ours/attention/rank_combo_<dataset>_e5.json` |
| E2 (RQ1, RQ3) | Table 2, Figure 1, 5.5 | `results/ours/e2/e2_<dataset>.json`, readable table `results/ours/e2/TABLE1b_<dataset>.md`, adapters `results/ours/e2/<dataset>/<q or Qq>/<condition>_seed<k>.pt` |
| E3 (RQ2) | Table 3, Figure 1, 5.5 | `results/ours/e3/e3_<dataset>.json`, readable table `results/ours/e3/TABLE1c_<dataset>.md` |
| E4 live | Table 4 | `results/aggregated/TABLE_E4.md` (+ `.json`), `TABLE_E4_vsC1.md`, raw `results/chunks/<chunk>/e5_*.jsonl` |
| RQ4 other agents | Table 5 | `results/aggregated/TABLE_RQ4_B1.md`, `TABLE_RQ4_B2.md` (+ `.json`) |
| Raw trajectories | everything | `results/aggregated/<dataset>_<split>_<run>.jsonl.gz` |
| Raw attention | E1, E2, E3 | `results/ours/attention/<dataset>_train_e5.attn.jsonl.gz` (after reading), `<dataset>_{test,dev}_e5.qattn.jsonl.gz` (query tokens) |
| Human-readable tables of all of it | — | `docs/TABLES.md` (Tables 0, 1a, 1b, 1c, 2) |
| Running log of decisions and findings | — | `docs/IDEAS.md` (entries of 2 Nov, 3 Dec, 5 Dec) |

`<dataset>` is `hotpotqa` or `musique`.

## 6. How to read each kind of result file

To look at any JSON file: `python3 -m json.tool <file> | less`.

### 6.1 A trajectory record (`results/aggregated/*_subquery.jsonl.gz`)
One line per question. Look at one with:

```bash
gzcat results/aggregated/hotpotqa_test_e5_subquery.jsonl.gz | head -1 | python3 -m json.tool | less
```

- `question`, `answers` (gold answers), `answer` (what the agent said)
- `gold_ids`: ids of the gold passages
- `turns`: a list; each search turn has `reasoning`, `sub_query`, `retrieved_ids` (the 3 passages shown, best first),
  `retrieval_query` (the exact text the retriever encoded)
- `raw`: the whole text the agent saw and wrote
- `machine`, `engine`, `commit`, `chunk`: where and with which code it was produced

**By hand:** EM = is `answer` one of `answers`; coverage = share of `gold_ids` that appear in any `retrieved_ids`;
faithful = EM and coverage 1; lucky = EM and coverage < 1.

### 6.2 A metrics file (`results/aggregated/*.metrics.json`)
One per run: `n` (questions), `EM`, `F1`, `Rec` (mean coverage), `Full` (share with coverage 1), `Uns`, `turns`, the
lucky share, 95 % half-widths, seconds per question per machine, and which chunks/machines contributed. The same
numbers are in `results/aggregated/TABLE1a.md` as a table.

### 6.3 E1 (`results/ours/attention/e1_<dataset>_e5.json`)
- `label_mix`: shares of the four outcome cells (`EM=1&Rec=1` = faithful, `EM=1&Rec<1` = lucky, …)
- `lucky_share_of_correct`: the 16.5 % / 27.1 % number
- `dev.chosen_variant`: which attention layer and normalisation the dev questions picked (`L24/eta1`)
- `eval.chosen.within_step_auc` and `eval.ci95_chosen`: the 0.754 / 0.713 and its interval
- `eval.baselines`: the retriever-rank AUC and the shuffled control
- `verdict.go`: whether the go/no-go gate passed

`rank_combo_<dataset>_e5.json`: `within_step_auc` for `rank`, `attention`, `rank+attention`, and
`rank+attention_minus_rank` (value and interval): the answer to "does attention add to rank?".

### 6.4 E2 (`results/ours/e2/e2_<dataset>.json`) — the file behind Table 2
Start with the readable version: `results/ours/e2/TABLE1b_<dataset>.md`. The JSON has:

- `modes`: two blocks, `"q"` (sub-query input; the clean one, used in the report) and `"Qq"`.
- Inside a mode:
  - `identity`: frozen E5 with no adapter. `r3`, `r10`, `cov`, `full`, each with `value` and `ci95`.
    `top3_equals_logged` says how often it reproduces what the agent originally got (99 % for `q`: a sanity check).
  - `n`: sizes (how many trajectories are correct / faithful / lucky, steps per condition).
  - `selection.shared`: the temperature, learning rate and number of updates chosen on C1, and the dev scores.
    `selection.C3_alpha`, `C4_mu`, `RQ3_Ta_scale`: the other dev choices.
  - `self_checks`: five unit checks; all must be `true`.
  - `conditions`: one entry per condition (`C1`, `C2`, `C3(alpha=…)`, `G1`, `C2-matched`, `R3-A-mixed`, …):
    - `mean.r3`: Recall@3 averaged over 3 seeds (the number in Table 2, as a fraction)
    - `vs_identity.r3`: difference to frozen E5 with its 95 % interval (the Δ column)
    - `seed_std`: how much the three seeds differ; `runs`: each seed separately
  - `contrasts`: named `"<b> - <a>"`, e.g. `"C2 - C1"`, `"R3-A-mixed - C2-matched"`. **These are the numbers that
    answer the research questions.** Each has `r3`, `r10`, `cov`, `full` with `value` and `ci95`.

**Reading rule:** find the contrast; if `ci95` goes from a negative to a positive number, there is no measurable
difference. Values are fractions: 0.0024 means 0.24 points.

`results/ours/e2/<dataset>/<mode>/per_question.npz` holds the per-question scores of every condition (for anyone who
wants to recompute a comparison); the `.pt` files are the trained adapters.

### 6.5 E3 (`results/ours/e3/e3_<dataset>.json`) — the file behind Table 3
Readable version: `results/ours/e3/TABLE1c_<dataset>.md`.

- `development.B6_by_config`: B6's dev score for each attention layer and entropy direction; `development.chosen` is
  the one used on test.
- `conditions`: `B0` … `B6`, and `B2q` … `B6q` (same history, without the question). Each has
  `ngr3` (NewGoldRecall@3, the primary metric), `ngh3`, `r3`, `r20`, each with `value` and `ci95`, plus
  `mean_added_tokens` (how much history was really added) and `states` / `questions` counts.
- `contrasts`: `"B6 - B2"` is the primary comparison; also `"B6 - B3"`, `"B6 - B4"`, `"B1 - B0"`, …
- `examples`: 12 real states with the exact text each condition gave the retriever. **Read these**: they show what
  attention selected, and they are the easiest way to explain B6 in the presentation.

### 6.6 E4 live and RQ4 (`results/aggregated/TABLE_E4.md`, `TABLE_E4_vsC1.md`, `TABLE_RQ4_B*.md`)
One row per run: `n` paired questions, EM / F1 / Rec. / Full with the paired difference to the E5 baseline and its
interval, lucky share, searches per question. A run with fewer than 2,000 questions is unfinished.
Run names: `e5_subquery` (baseline), `e5_Qq`, `e5_Qq_reasoning`, `e5_subquery_adapter-C1_seed0` (and `C2`, `G1`).

### 6.7 Attention files
`*_train_e5.attn.jsonl.gz` (one line per trajectory): per turn, `doc_ids`, `a_layers` (attention mass on each of the
3 passages at layers 12 / 18 / 24), `doc_tokens` (passage lengths), `has_next_step`. Density = mass ÷ length.
`*_e5.qattn.jsonl.gz`: per turn, `configs["L24/low"].seeds` = list of `[char_start, char_end, score]`, the history
words the query tokens attended to most (positions inside the trajectory's `raw` text).

## 7. How every number in the report is produced, and how to rebuild it

Nothing in the report's tables is typed by hand. `report/final/make_tables.py` reads the result files above and
writes `report/final/generated.tex` (one LaTeX macro per number or table body) and `fig_contrasts.pdf/.png`.
`main.tex` and `poster.tex` only use those macros.

```bash
cd /Users/srishtisingh/Github/IR_Project
uv run --with matplotlib python report/final/make_tables.py
cd report/final && tectonic main.tex && tectonic poster.tex
```

If you prefer Overleaf: upload `main.tex`, `generated.tex`, `refs.bib`, `fig_contrasts.pdf` (and `poster.tex`).
To find where a number in the PDF comes from: look at the macro name in `main.tex` (for example `\cTwoVsOneqH`),
then search for it in `make_tables.py`; the line shows which JSON field it reads.

Red text in the PDF is a `\todo{...}`: search `main.tex` for `\todo` before submitting.

## 8. What is still missing from the report

1. **Live rollouts are in** (Table 4, filled 5 Dec). The files are `results/aggregated/TABLE_E4.md` (every run against the
   baseline), `TABLE_E4_vsC1.md` (C2 and G1 adapters against the C1 adapter) and `TABLE_RQ4_B1.md` / `TABLE_RQ4_B2.md`
   (other agents). What they say: adding the question does nothing on HotpotQA and costs 5.3 EM points on MuSiQue; the
   adapters add about 2 EM points on MuSiQue and nothing on HotpotQA; C2 against C1 is not a measurable difference.
   **RQ4 (Table 5) is complete** (finished 5 Dec 14:17): under agents B1 and B2 no retriever changes EM measurably.
2. **Member contributions.** Planned roles only; each member must write what they did.
3. **Repository link.** Check the repository is public, and that its README explains how to run the experiments
   (the course requires both).
4. **Length.** The draft is about 4.5 pages before contributions and references; the limit is a soft 4 pages.
   Easiest cuts: the "Design choices" paragraph, the last two sentences of Related Work, Table 1 (it repeats
   Milestone 1).
5. **Optional:** RQ4 (other agents) is not in the report. If you run `todo/04_rq4_policy_shift.sh`, add one short
   paragraph and a small table; otherwise "one agent" stays in the limitations.
6. **Read it as a team.** The interpretation paragraphs ("why") are reasoned explanations, not separately tested
   claims, apart from the controls named in them. Keep the wording cautious ("the reason is visible in the design",
   not "we proved").
