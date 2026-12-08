# Extended research: findings so far

Hand-written reading of `results/SUMMARY.md` and `results/breakdown.md`, updated as queue jobs finish. Numbers are
paired differences in points with 95 % bootstrap intervals over 2,000 test questions unless stated.

## 5 Dec, 15:40 — jobs 01 and 02

**1. The two-machine baseline was not a problem.** The mixed-machine baseline of the report differs from the
single-machine one by +0.6 EM [−0.2, +1.5] on HotpotQA and −0.2 [−0.9, +0.5] on MuSiQue. Against the single-machine
baseline every live conclusion of the report stands:
- question + sub-query: +0.5 EM [−1.1, +2.2] on HotpotQA, −5.6 [−7.1, −3.9] on MuSiQue;
- adapters on MuSiQue: C1 +0.8 [−0.7, +2.5], C2 +1.8 [+0.2, +3.5], G1 +1.8 [+0.0, +3.5]; nothing on HotpotQA.
The adapter gain on MuSiQue is therefore real but small, and the lower ends of its intervals sit at zero.

**2. Adapter capacity is not what limits the adapter.** From rank 4 to rank 768 (a full linear map on the query
vector, 1.2M parameters), C2 − C1 stays within ±0.2 points and gold supervision (G1) still moves Recall@3 by at most
+0.4 on HotpotQA and +2.2 to +3.0 on MuSiQue. The report's sentence "the adapter's ceiling, not the label noise, limits
these numbers" should be read as: a linear change of the frozen query vector is the limit, whatever its rank. Whether
the encoder itself can move further is what job 03 (full fine-tuning) tests.

**3. RQ1 is insensitive to the choices that were fixed.** With 4 or 64 negatives, negatives from the top 1,000 or
random ones, 10 / 25 / 50 % of the training trajectories, or "faithful" defined at 50 % coverage, C2 − C1 stays between
−0.6 and +0.3 points, and its sign changes from setting to setting on both datasets. One cell did not run (16
negatives cannot be drawn from the top 20; job 32 repeats it with 8).
*Added 5 Dec, 23:30:* this summary hid one regular pattern. With 10 % and 25 % of the trajectories, C2 − C1 on MuSiQue is
+0.3 [+0.1, +0.6] and +0.3 [+0.1, +0.5], and it is zero or negative from 50 % up. See point 6 below.

**4. No hidden opposite effects by question type** (`results/breakdown.md`): the adapter and live comparisons are
ties in every stratum (HotpotQA bridge / comparison; MuSiQue 2 / 3 / 4-hop). The per-turn breakdown of the retrieval
inputs needs job 04.

## 5 Dec, 23:30 — jobs 03 and 04

**5. Full fine-tuning lifts the ceiling, and the RQ1 tie stays.** All 110M weights of E5 trained with the Agentic-R
recipe, passage index frozen (job 03, two seeds, all trajectories), Recall@3 against the frozen retriever:

| | C1 | size-matched C1 | C2 | G1 (gold) | C2 − C1 | C2 − size-matched C1 |
|---|---|---|---|---|---|---|
| HotpotQA (frozen 63.9) | +0.4 | +0.2 | +0.2 | +1.0 | −0.2 [−0.4, +0.1] | +0.0 [−0.2, +0.3] |
| MuSiQue (frozen 31.5) | +1.8 | +1.9 | +1.9 | +4.1 | +0.1 [−0.2, +0.3] | −0.0 [−0.3, +0.2] |

- Gold supervision now reaches +4.1 on MuSiQue and +1.0 on HotpotQA; the rank-16 adapter reached +2.6 and +0.1. So the
  encoder can move further than a linear change of the query vector allows, which answers the question left open in
  point 2: the adapter was a ceiling for gold labels.
- That extra room does not help the filtered labels. C2 and C1 differ by at most 0.2 points, with intervals that
  include zero, and gold stays 2.3 points ahead of both on MuSiQue (G1 − C1 +2.3 [+1.9, +2.7]). The report's limitation
  "this is not evidence about full retriever fine-tuning" can be dropped for the query side.
- Trajectory labels of any kind (C1, C2) are worth about half of what gold labels are worth on MuSiQue, and almost
  nothing on HotpotQA.
- Not yet run: the cited paper's own setting, in which the passage side learns too and the corpus is re-encoded
  (jobs 33 and 35). A first attempt on MuSiQue with a batch of 16 gave C1 +2.0, size-matched C1 +1.6, C2 +2.1 over two
  seeds (no paired intervals: the run was stopped before they were written), i.e. the same picture. Two seeds of one
  condition differ by up to 0.85 points there, more than any C2 − C1 difference in this file.

**6. More trajectories do not help; whether filtering helps when they are scarce is open.** With 10 / 25 / 50 / 100 % of
the trajectories, fine-tuning gains on MuSiQue are flat: C1 +1.9 / +1.7 / +1.6 / +1.8, G1 +4.8 / +4.6 / +4.6 / +4.1.
Five hundred trajectories already give what five thousand give. On the 10 % and 25 % subsets C2 is ahead of C1 on
MuSiQue with intervals that exclude zero: +0.4 [+0.1, +0.6] and +0.6 [+0.4, +0.8] with fine-tuning, +0.3 and +0.3 with
the adapter. I do not count this as an effect yet, for three reasons: the adapter and the fine-tuning used the same
single random subset; against size-matched C1 the two fine-tuning cells are +0.8 and +0.2, so they do not agree with
each other; and the intervals cover the test questions only, not the draw of the subset or the seed. Job 04b repeats
both cells on four more subsets (table 3b of the summary). Nothing of this appears on HotpotQA.
*Closed 6 Dec:* it does not replicate; see point 11.

**7. Read-passage demotion: large share of repeats, small gain, and it does not explain the MuSiQue loss.** (job 04,
replay; the live run is job 05)
- From the second search on, most of what the retriever returns has been read already: 39 % of the top-3 at turn 2 and
  68 % at turn 3+ on HotpotQA with the sub-query, 60 % and 73 % with question + sub-query; on MuSiQue 30 % / 53 % and
  47 % / 59 %.
- Never returning a shown passage raises NewGoldRecall@3 by +1.7 on both datasets with the sub-query, and by +3.2 /
  +2.4 with question + sub-query. All of it comes from turn 2 on (up to +15 points at turn 3+ on HotpotQA).
- It does not rescue the question + sub-query input on MuSiQue: that input is 7.1 points below the sub-query without
  demotion and 6.4 below with it (turn 2: −11.1 and −9.0). Repeats explain about one point in ten; the rest is the
  question pulling the search away from the current hop. It already costs 2.5 points at the first search, where
  nothing can repeat.
- The attention-selected history still ties the latest-reasoning history under demotion (−0.4 [−0.8, +0.1],
  +0.1 [−0.4, +0.6]).
- *Live, first of four cells (5 Dec, 23:45; MuSiQue, question + sub-query, 2,000 questions).* Demotion against the
  same input without it: EM +0.4 [−1.0, +1.7], trajectory recall +5.8 [+5.0, +6.7], all gold passages found +5.3
  [+4.1, +6.6], lucky share of correct answers 48 % → 43 %. Against the sub-query baseline the input stays 5.2 EM
  points behind [−6.8, −3.5] (5.6 without demotion). The agent finds clearly more evidence and answers no better, so
  the replay reading holds live: repeats are not why this input loses on MuSiQue.
- *Live, second cell (6 Dec, 01:15; MuSiQue, sub-query, 2,000 questions).* Demotion against the laptop-only sub-query
  baseline: EM −1.0 [−2.5, +0.5], F1 −1.1 [−2.6, +0.5], trajectory recall +2.5 [+1.4, +3.4], all gold passages found
  +3.0 [+1.7, +4.5], lucky share 40 % → 34 %, turns 2.62 → 2.72. The same pattern with the project's standard input:
  more evidence reaches the agent and the answers do not improve (the point estimate is slightly negative). With
  demotion on both inputs, question + sub-query is still 4.2 EM points behind the sub-query [−5.9, −2.5]. On MuSiQue
  the extra gold passages are not what the agent is missing. In counts: correct answers 389 → 369, of which earned
  (all gold passages retrieved) 235 → 242 and lucky 154 → 127; the lucky share falls because lucky answers drop, with
  almost no gain in earned ones. All four cells, and why EM does not follow the evidence: point 10.

**8. One place where attention-selected history wins: a very tight budget on MuSiQue.** B6 − B2 on NewGoldRecall@3 per
history budget:

| budget | 32 tokens | 64 (report) | 128 | 256 |
|---|---|---|---|---|
| HotpotQA | −0.2 [−0.8, +0.3] | −0.2 [−0.7, +0.3] | −0.0 [−0.6, +0.5] | −0.7 [−1.3, −0.2] |
| MuSiQue | +2.3 [+1.7, +2.9] | +0.3 [−0.2, +0.8] | −0.3 [−0.7, +0.3] | −0.4 [−0.9, +0.2] |

With 32 tokens the attention-selected sentences do as well (27.4) as the latest reasoning does with 128 (27.1). The
advantage is gone at the report's 64 tokens and turns slightly negative at 256 on HotpotQA. It is of limited practical
use: every history input on MuSiQue is still about 5 points below the sub-query alone (32.2).

**9. Per search turn** (`results/breakdown.md`): adding the question helps HotpotQA mostly at the first search (+8.8;
+2.2 at the second) and hurts MuSiQue mostly at the second (−11.1; −2.5 at the first). The attention-against-recency
tie holds at every turn; single cells that cross zero go in both directions.

## 6 Dec, 11:15 — jobs 05, 04b, 10, 10b, 11 and 11b

**10. Live demotion, all four cells: the agent finds more evidence and does not answer better; on HotpotQA it answers
worse.** Each row is a run with read-passage demotion against the same input without it (2,000 questions, paired).

| | EM | F1 | trajectory recall | all gold found | lucky share of correct | searches |
|---|---|---|---|---|---|---|
| HotpotQA, sub-query | −1.3 [−2.9, +0.4] | −1.8 [−3.4, −0.2] | +2.2 [+1.5, +3.0] | +3.5 [+2.1, +4.8] | 13.7 % → 12.0 % | 2.00 → 2.13 |
| HotpotQA, question + sub-query | −3.4 [−5.1, −1.7] | −5.1 [−6.8, −3.5] | +4.5 [+3.7, +5.3] | +7.3 [+5.9, +8.7] | 13.0 % → 9.0 % | 1.92 → 2.11 |
| MuSiQue, sub-query | −1.0 [−2.5, +0.5] | −1.1 [−2.6, +0.5] | +2.5 [+1.4, +3.4] | +3.0 [+1.7, +4.5] | 39.6 % → 34.4 % | 2.62 → 2.72 |
| MuSiQue, question + sub-query | +0.4 [−1.0, +1.7] | −0.2 [−1.6, +1.1] | +5.8 [+5.0, +6.7] | +5.3 [+4.1, +6.6] | 48.2 % → 42.5 % | 2.63 → 2.78 |

- Evidence coverage rises in every cell and EM rises in none. On HotpotQA with question + sub-query, EM falls by 3.4
  points while 7.3 points more questions have every gold passage retrieved.
- The loss is in the use of the evidence, not in finding it. Among the questions for which *both* runs retrieved every
  gold passage, EM is lower with demotion: −2.6 [−4.5, −0.8] (HotpotQA sub-query, n = 1,369), −5.0 [−7.1, −3.0]
  (HotpotQA question + sub-query, n = 1,396), −3.0 [−6.7, +0.9] (MuSiQue sub-query, n = 431), −6.8 [−11.7, −1.5]
  (MuSiQue question + sub-query, n = 265). Earned answers that turn wrong although all gold passages are still
  retrieved outnumber the reverse in all four cells: 100 against 64, 141 against 71, 43 against 30, 32 against 14.
- What changes for the agent: it reads more distinct passages per question (HotpotQA 4.6 → 6.4 and 3.6 → 6.3; MuSiQue
  5.9 → 8.2 and 4.5 → 8.3), and when it searches again for something it has already been shown, it now gets three
  other passages. The replay table gives the size of that: with demotion the top 3 holds a gold passage 14 points less
  often on HotpotQA (64.2 → 50.4) and 7 points less on MuSiQue (32.2 → 25.0), because a gold passage that was shown
  once cannot come back.
- My reading, not tested directly: for this agent a repeated passage is not pure waste. Seeing a gold passage again
  next to its current reasoning helps it answer, and replacing it with new passages adds distractors. A direct test
  would demote only the non-gold repeats; it is not in the queue.
- For the framing of the project: the lucky share falls in all four cells without any gain in EM. A lower lucky share
  is not by itself an improvement; it has to be read together with EM.
- Demotion does not rescue the question + sub-query input. With demotion on both inputs it is 4.2 EM points behind the
  sub-query on MuSiQue [−5.9, −2.5] and 1.5 behind on HotpotQA [−3.3, +0.3].
- `results/aggregated/hotpotqa_test_e5_Qq_norepeat.jsonl.gz` and the three sister files hold the trajectories; the
  per-question counts above come from a one-off script and are not yet part of `collect.py`.

**11. The small-data advantage of filtered labels does not replicate (job 04b; closes point 6).** The 10 % and 25 %
cells were repeated on four more random subsets of the training trajectories. C2 − C1 in Recall@3 points per subset
(the first value is the subset of jobs 02 and 03), with a 95 % interval over the five subsets:

| MuSiQue | C2 − C1 per subset | mean over subsets | C2 − size-matched C1 per subset | mean over subsets |
|---|---|---|---|---|
| 10 %, adapter | +0.3 +0.4 −0.2 −0.3 −0.2 | +0.01 [−0.41, +0.42] | +0.4 +0.6 −0.1 +0.3 +0.0 | +0.22 [−0.10, +0.55] |
| 10 %, fine-tuning | +0.4 +0.1 +0.1 +0.0 −0.7 | −0.04 [−0.56, +0.48] | +0.8 +0.1 +0.0 +0.5 −0.2 | +0.25 [−0.29, +0.78] |
| 25 %, adapter | +0.3 +0.1 +0.0 −0.5 +0.1 | +0.02 [−0.40, +0.43] | +0.3 −0.2 +0.3 −0.2 +0.1 | +0.08 [−0.22, +0.39] |
| 25 %, fine-tuning | +0.6 +0.1 −0.4 −0.4 +0.3 | +0.02 [−0.54, +0.58] | +0.2 −0.0 −0.5 −0.1 +0.5 | −0.00 [−0.42, +0.41] |

- The mean of C2 − C1 is zero to two decimals in all four rows. The subset used in jobs 02 and 03 was the most
  favourable or second most favourable of the five in each row; what looked like a pattern was that draw.
- Against size-matched C1 the 10 % rows average +0.2, with intervals that include zero. That is the largest hint left
  in favour of filtering and it is not distinguishable from nothing with five subsets.
- On HotpotQA every mean is within ±0.1 points.
- A methods point that affects how every small number in this file and in the report should be read: the per-question
  intervals excluded zero in 13 of the 20 MuSiQue C2 − C1 cells, 6 times on the positive side and 7 on the negative.
  Those intervals cover the test questions, not the draw of the training set, and on MuSiQue that draw alone moves
  C2 − C1 by ±0.3 to ±0.7 points. Differences of that size between two training conditions (the −0.2 [−0.5, −0.0] of
  the report's Table 1b, the −0.6 with 4 negatives in point 3) are inside this noise.

**12. A third dataset, 2WikiMultiHopQA: the three ties replicate, and two results get stronger** (job 10; 5,000 train
and 2,000 test questions, its own corpus of 34,988 passages and its own index, the same pipeline end to end).

- *Premises.* Test EM 45.1 %, every gold passage retrieved for 77.3 % of the questions, lucky share of correct answers
  11.1 % (13.2 % on the training questions). The lucky answers sit almost entirely in one question type:
  bridge-comparison questions (four gold passages, the answer is one of two named entities) have a lucky share of
  47 % on test and 59 % on train; comparison and compositional questions have 1 to 2 %.
- *Attention signal.* Within-step AUC 0.725 with the variant the 2Wiki development questions chose (all layers, no
  length normalisation). The variant chosen on HotpotQA and MuSiQue (layer 24, attention density) reaches only 0.587
  here, so the layer choice does not transfer between datasets. The retriever's own rank is at 0.918 (HotpotQA 0.880,
  MuSiQue 0.841); attention is further below rank than on the other two datasets.
- *RQ1, the tie replicates.* Adapter: C2 − C1 −0.0 [−0.2, +0.2], C2 − size-matched C1 +0.1 [−0.0, +0.3]. Full
  fine-tuning (query side, two seeds): C1 +0.6, size-matched C1 +0.8, C2 +0.8, G1 +1.7 over the frozen 56.5;
  C2 − C1 +0.2 [−0.0, +0.4], C2 − size-matched C1 −0.0 [−0.2, +0.2]. Gold labels are again worth about twice what
  trajectory labels are worth.
- *RQ3.* With the layer-24 variant (the weak one here, 0.587) attention weights are slightly worse than uniform
  weights: −0.2 [−0.3, −0.1]. With the variant the 2Wiki development questions chose they are better. See point 14.
- *RQ2, stronger than in the report.* NewGoldRecall@3: sub-query 68.5, question + sub-query 66.0 (−2.5 [−3.4, −1.6]),
  latest reasoning 63.9, attention-selected history 62.9. The attention-selected history is 1.0 point *below* the
  latest reasoning [−1.5, −0.5] (a tie on the other two datasets), and the sub-query alone is the best input on two
  of the three datasets.
- *Per search turn and per type.* The question helps at the first search (+6.4) and costs 11 points at every later
  one. Unlike MuSiQue, most of that later loss is repeats: with demotion it shrinks to −2.8 at the second search, and
  over all turns question + sub-query is then +1.0 ahead [+0.3, +1.8]. By type the question helps comparison questions
  (+7.5) and hurts the three other types (−4.7 to −7.3).
- *Train against test.* EM is 67.9 % on the training questions and 45.1 % on the test questions. This is how the
  benchmark is built, not a fault of the pipeline: 34 % of the training questions have a yes/no answer against 10 % of
  the development questions, and the same gap is in the other two datasets (HotpotQA 59.1 / 46.6, MuSiQue
  29.0 / 19.2). The adapters and the attention analysis are fitted on training trajectories and evaluated on test
  questions on all three datasets, so they all carry this shift.

**13. A larger encoder (e5-large-v2, 335M parameters): the tie holds, and trajectory labels can hurt** (jobs 11 and
11b; query side fine-tuned with the same recipe, index frozen, two seeds). Recall@3 against the frozen e5-large:

| | frozen | C1 | size-matched C1 | C2 | G1 (gold) | C2 − C1 | C2 − size-matched C1 |
|---|---|---|---|---|---|---|---|
| HotpotQA | 66.0 | −1.2 [−1.7, −0.7] | −0.9 [−1.4, −0.5] | −1.2 [−1.7, −0.7] | +0.3 [−0.2, +0.8] | −0.0 [−0.3, +0.3] | −0.3 [−0.6, +0.1] |
| MuSiQue | 33.1 | +1.6 [+1.1, +2.1] | +1.3 [+0.9, +1.8] | +1.6 [+1.1, +2.1] | +4.6 [+4.0, +5.2] | +0.0 [−0.3, +0.3] | +0.3 [−0.0, +0.6] |

- C2 and C1 are indistinguishable with the larger encoder too, on both datasets. On MuSiQue the larger encoder gains
  what the smaller one gained (+1.6 from trajectory labels, +4.6 from gold; E5-base: +1.8 and +4.1).
- New: on HotpotQA, training on trajectory labels makes the larger encoder *worse* by about one point, whichever
  filter is used, while gold labels leave it where it was.
- A likely reason, which I have not tested: every trajectory was logged with E5-base, so the positives are passages
  E5-base returned. The frozen e5-large agrees with the logged top 3 on only 25 % of the HotpotQA test states (99.5 %
  for E5-base). Training on these labels pulls the larger encoder towards the smaller one's ranking; its 64.8 after
  training is close to where the fine-tuned E5-base sits (64.3). A clean test needs rollouts logged with e5-large,
  which were not run. Until then this cell says "the tie survives a larger encoder", not "trajectory labels hurt large
  encoders".

**14. A first positive sign for RQ3: attention-weighted positives help on 2Wiki, with the right attention variant**
(job 10b, 6 Dec 11:06; rank-16 adapter, sub-query input, replay Recall@3, three seeds, the same 5,899 training steps
in every row).

| training weights on a step's positives | Recall@3 | against uniform | per seed |
|---|---|---|---|
| uniform (C2-matched) | 56.46 | | 55.96, 56.88, 56.55 |
| shuffled attention (R3-C) | 56.46 | −0.00 [−0.11, +0.11] | 56.21, 56.76, 56.42 |
| rank weights (R3-B) | 56.68 | +0.21 [+0.11, +0.32] | 56.44, 57.01, 56.58 |
| half attention, half uniform (R3-A-mixed) | 57.07 | **+0.60 [+0.46, +0.75]** | 56.93, 57.25, 57.03 |
| attention only (R3-A-full) | 57.32 | **+0.85 [+0.65, +1.07]** | 57.28, 57.58, 57.09 |

- Attention beats uniform weights, beats its shuffled control by the same margin (+0.61 [+0.45, +0.76]) and beats
  rank weights (+0.39 [+0.27, +0.51]). More attention in the mixture gives more gain. Every attention seed is above
  every uniform seed for the attention-only row.
- The same conditions with the layer-24 variant give the opposite sign with the same dose pattern: −0.23 [−0.34, −0.11]
  for the mixture and −0.49 [−0.64, −0.34] for attention only. The quality of the attention signal on the dataset at
  hand decides the direction; job 10 used the wrong variant by default, which is how this was found.
- In absolute terms it is small, and it is the largest thing the adapter does on 2Wiki: the attention-only adapter is
  +0.8 [+0.3, +1.3] over the frozen retriever, where plain C1 is +0.2 [−0.2, +0.6] and the gold-label adapter +0.4
  [−0.1, +0.9]. Full fine-tuning with gold labels reaches +1.7.
- Why I do not call it a result yet. (1) Three seeds: paired by seed the differences are +0.97, +0.37, +0.48 (mixture)
  and +1.32, +0.70, +0.54 (attention only), all positive, but an interval over three seeds still includes zero.
  (2) One dataset: on HotpotQA and MuSiQue the variant their development questions chose gave −0.0 and −0.1, with
  *higher* attention AUCs (0.754, 0.713) than 2Wiki's 0.725, so "a good enough signal helps" does not explain all
  three; the other variant was never tried there. (3) Replay only. (4) Point 11 of this file is a warning about
  exactly this kind of small difference, although here the training set is identical across rows and only the
  weights differ.
- Queued: job 10c (ten seeds, both variants, all three datasets, 25 minutes) and job 32c (the uniform-weight and the
  attention-weight adapter live on the 2,000 2Wiki test questions).
- The combination of retriever rank and attention still adds nothing to rank alone on 2Wiki (0.917 both): the fitted
  weights never change the order within a step.

**15. Where this leaves the three research questions.** Unchanged in direction, broader in support:
- RQ1 (filter training labels by evidence): a tie in the adapter at five ranks, in full fine-tuning, with a larger
  encoder, on three datasets, and at 10 / 25 / 50 / 100 % of the data once the subset draw is accounted for.
- RQ2 (attention-selected history): a tie on two datasets, a small loss on the third, one win at a 32-token budget on
  MuSiQue (point 8). The sub-query alone remains the best or near-best input.
- RQ3 (attention as soft labels): a tie on two datasets, and a small gain on 2Wiki that is being replicated (point 14).
- New and not in the report: demotion raises evidence coverage and lowers answer quality (point 10); the per-question
  intervals understate the noise of training-set comparisons (point 11); lucky answers concentrate in bridge-comparison
  questions (point 12).

## 6 Dec, 13:05 — job 20, HotpotQA half (the MuSiQue half is still running)

**16. Selected heads read the evidence far better than a layer average, and on HotpotQA nothing downstream changes**
(job 20, first half; MuSiQue is point 17; heads chosen on the 200 development questions with the published QRHead and CoRe scores, then fixed;
`results/SUMMARY.md` section 8).

| HotpotQA, within-step AUC on the other 4,628 training questions | |
|---|---|
| layer-24 average (the report's signal) | 0.753 [0.743, 0.762] |
| retriever rank | 0.874 [0.867, 0.881] |
| eight selected heads | **0.902 [0.895, 0.907]** |
| rank + selected heads | 0.907 [0.901, 0.913] |

- **The signal.** Eight heads picked with the CoRe score (gold against non-gold), all in layers 27 to 31 and four of
  them in layer 27, beat the layer-24 average by +0.149 [+0.141, +0.157]. This is the first attention signal in the
  project that is ahead of the retriever's own rank, and it adds to rank (+0.033 [+0.027, +0.039]). The report's
  statement that attention carries nothing beyond rank holds for layer averages, not for selected heads. The twelve
  configurations tried on development all land between 0.904 and 0.910, so the gain comes from selecting heads at
  all, not from which score or how many.
- **RQ3 with these weights: no gain.** Same training steps and seeds as the report (the uniform runs are identical:
  63.88, 63.80, 63.23). Against uniform weights: shuffled +0.0 [−0.2, +0.2], rank weights −0.2 [−0.3, −0.0], half
  attention **−0.2 [−0.4, −0.1]**, attention only −0.2 [−0.4, +0.0]. Paired by seed the mixture is −0.16, −0.05, −0.48.
  With the layer average the same rows were −0.0 and +0.1. A signal that went from 0.75 to 0.90 moved the result by
  −0.2.
- **RQ2 with history chosen by selected heads: still a tie.** (Head set chosen on development: QRHead score, eight
  heads.) Attention sentences reach 73.5 NewGoldRecall@3 (73.1 with the layer average). Against the latest reasoning
  +0.3 [−0.3, +0.8] (was −0.2 [−0.7, +0.3]); against question + sub-query alone still **−1.0 [−1.7, −0.2]** (was −1.4).
  Without the question, attention sentences are +0.4 [−0.6, +1.5] over the sub-query alone. Better heads are worth
  about half a point and do not change the order of the inputs.
- **How far this goes.** HotpotQA is where the adapter has the least room: gold labels move it by at most +0.4, and
  every adapter in this table sits at or below the frozen retriever (63.9). No weighting can show a gain where the
  adapter itself cannot, so for RQ3 the MuSiQue half (gold labels +2.6) is the one that counts.
- **What it does to point 14.** On 2Wiki a better attention variant (0.587 → 0.725) turned −0.2 into +0.6. On HotpotQA
  a much larger improvement (0.753 → 0.902) did nothing. "A good enough signal helps" is therefore not what the three
  datasets show so far; the 2Wiki gain may be about 2Wiki. Job 10c runs next and answers the seed question.

## 6 Dec, 15:15 — job 20 complete, job 10c

**17. Selected heads on MuSiQue: the same sharper signal, no gain as weights, and a clear loss as a history selector**
(job 20, second half; completes point 16; `results/SUMMARY.md` section 8, `figs/heads`).

| | HotpotQA | MuSiQue |
|---|---|---|
| AUC, layer-24 average | 0.753 | 0.716 |
| AUC, retriever rank | 0.874 | 0.835 |
| AUC, selected heads | **0.902** | **0.852** [0.844, 0.859] |
| RQ3: half attention − uniform | −0.2 [−0.4, −0.1] | +0.1 [−0.1, +0.3] |
| RQ3: attention only − uniform | −0.2 [−0.4, +0.0] | −0.2 [−0.5, +0.1] |
| RQ2: attention history − latest reasoning | +0.3 [−0.3, +0.8] | **−3.1 [−3.8, −2.5]** |

- **Signal.** Four heads (three in layer 27, one in layer 31; three of them are among HotpotQA's eight) reach 0.852
  on MuSiQue against 0.716 for the layer average, ahead of retriever rank (0.835), and add +0.024 [+0.019, +0.029]
  to rank. So on both datasets the report undersold attention as a *signal*.
- **RQ3.** On the dataset where the adapter has room (C1 is +2.1 over the frozen retriever), head-selected weights
  give +0.1 for the mixture and −0.2 for attention only, both intervals including zero. The shuffled control is
  −0.3 [−0.5, −0.1] here, in all three seeds: these weights are more peaked than the layer average, and a peaked
  weight on a random passage costs something. Against its own shuffled control the mixture is +0.4 [+0.2, +0.6],
  against uniform it is a tie. A better signal does not make better training weights.
- **RQ2: worse, not better.** History sentences chosen by selected heads reach 23.7 NewGoldRecall@3, against 27.1 for
  the layer average of the report and 26.8 for the latest reasoning. The development questions already showed it
  (best head configuration 29.9, layer average 35.1, latest reasoning 33.6); the protocol only chooses among head
  configurations, so it could not fall back. My reading, not tested: the heads were selected for attention mass on
  gold passages the agent has *already read*, so the sentences they pick describe evidence that is already found and
  pull the retriever back to it, which costs most where there are three or four hops. Plain Recall@3 drops by 0.9
  points, NewGoldRecall@3 by 3.4. On HotpotQA, where the second hop is named in the first gold passage, the same
  selection is +0.4 over the layer average.
- **Answer to the question this job asked** (did the report undersell attention by averaging over heads?): as a
  signal yes, by about 0.14 AUC on both datasets; for the two uses the project proposed, no.

**18. The RQ3 gain on 2Wiki survives ten seeds, at two thirds to three quarters of its first size, and it does not generalise**
(job 10c; closes the seed question of point 14; `results/SUMMARY.md` section 9, `figs/seeds10`). Replay Recall@3
against uniform weights on the same steps, mean over ten seeds with a 95 % interval over seeds, each dataset with the
attention variant its own development questions chose.

| | 2Wiki | HotpotQA | MuSiQue |
|---|---|---|---|
| shuffled attention (control) | +0.03 [−0.07, +0.13] | −0.03 [−0.17, +0.10] | −0.05 [−0.20, +0.10] |
| retriever-rank weights | **+0.19 [+0.09, +0.28]** | −0.08 [−0.17, +0.00] | **+0.17 [+0.04, +0.29]** |
| half attention, half uniform | **+0.40 [+0.24, +0.56]**, 10 of 10 seeds | +0.06 [−0.07, +0.18] | −0.01 [−0.14, +0.12] |
| attention only | **+0.65 [+0.45, +0.84]**, 10 of 10 seeds | **+0.24 [+0.08, +0.40]**, 8 of 10 | **−0.17 [−0.29, −0.06]**, 1 of 10 |

- **2Wiki: replicated.** Every one of the ten seeds is positive for both attention rows (mixture +0.21 to +0.97,
  attention only +0.37 to +1.32). The three seeds of job 10b gave +0.60 and +0.85; seed 0 is the largest value in
  both rows, so the first estimate was a third to a half too high. The dose pattern holds (control 0, rank +0.2, mixture
  +0.4, attention only +0.65). The attention-only adapter is +0.7 [+0.3, +1.2] over the frozen retriever.
- **The variant decides the sign on 2Wiki**, now with ten seeds: with the layer-24 variant the same rows are
  −0.21 [−0.30, −0.12] and −0.44 [−0.55, −0.33] (1 and 0 of 10 seeds up).
- **It is not a general effect.** With their own variants HotpotQA gains a little with attention only (+0.24) and
  MuSiQue loses a little (−0.17); with the other variant both are at zero. Three datasets, three answers, all under
  0.7 points. All six shuffled controls are within ±0.05 of zero, so the pipeline itself is not producing the signs.
- **What I now believe about RQ3:** attention-weighted positives can help in replay when the attention variant fits
  the dataset, the effect is small, and we cannot say in advance where. Whether the 2Wiki gain reaches the answers
  is job 32c (live, 2,000 questions).
- **RQ1 as a by-product, ten seeds** (same runs): C2 − C1 is −0.29 [−0.56, −0.03] on 2Wiki, +0.09 [−0.10, +0.27] on
  HotpotQA and −0.00 [−0.36, +0.35] on MuSiQue; against size-matched C1 −0.23, **+0.29 [+0.04, +0.54]** and −0.09.
  Two of six intervals exclude zero, in opposite directions, none beyond 0.3 points: the tie stands, and on 2Wiki
  evidence filtering is if anything slightly worse.
- **A check on point 11.** With three seeds the 2Wiki mixture had a per-question interval of [+0.46, +0.75]; the
  ten-seed mean (+0.40) lies below it. The per-question interval was again too narrow for a training comparison.

## 6 Dec, 17:30 — job 21: rollouts with the gold passages blocked

19. **Without the gold passages the agent keeps a quarter to a third of its exact-match score, and what it keeps is a
    choice between two options or an answer read from another passage, not recall.** (job 21; the 2,000 test questions
    of each dataset, same agent, retriever and machine as the single-machine baseline; the only change is that a
    question's gold passages can never be returned. Check: no blocked run retrieved one. Numbers: SUMMARY section 5.)
    - **EM 46.0 → 14.7 on HotpotQA** (−31.3 [−33.5, −29.2]) and **19.4 → 4.7 on MuSiQue** (−14.8 [−16.7, −13.1]). The
      agent searches more: 2.00 → 2.68 and 2.62 → 2.83 searches per question.
    - **By what the same question was in the normal run:** faithful questions keep 26.1 % EM on HotpotQA and 8.1 % on
      MuSiQue; lucky questions keep 31.7 % and 26.6 %; wrong questions become right in 4.4 % and 2.0 %. Lucky questions
      lose less than faithful ones, clearly so on MuSiQue.
    - **Questions that can be answered by choosing.** HotpotQA has 128 questions with a yes/no answer (blocked EM 57.8,
      normal 72.7) and 202 whose answer is named in the question, "which of A and B …" (blocked 44.1, normal 74.8).
      Together they are 163 of the 294 blocked-correct answers, 55 %. MuSiQue has no yes/no questions and 48 with the
      answer in the question (3 of its 93 blocked-correct answers).
    - **All other questions** (1,670 and 1,952): EM 40.5 → 7.8 and 19.5 → 4.6. Is a gold answer string in any passage
      the agent was shown? When it never is, EM is **0.7 %** (HotpotQA, n = 1,312) and **0.5 %** (MuSiQue, n = 1,634)
      in the blocked run, and 2.4 % and 0.6 % in the normal run. When it is, EM is 34.1 % and 25.8 %. Of the
      blocked-correct answers, 93 % (122 of 131) and 91 % (82 of 90) have the string in a passage that is not annotated
      as evidence.
    - **The lucky answers themselves** (normal run): of 126 on HotpotQA, 15 are of the two-option kinds and 111 are not;
      104 of those 111 (94 %) had the answer string in a passage the agent read. On MuSiQue 142 of 148 (96 %).
    - **Reading (mine).** This agent answers by reading; it almost never answers from memory. So a "lucky" answer, as
      the project defines it (correct, annotated evidence incomplete), is mostly an answer supported by text the
      annotation does not list, or a choice between two options (point 12 for 2Wiki), not a recalled fact. That would
      explain the RQ1 tie: the passages retrieved in lucky trajectories were useful to the agent, so filtering those
      trajectories out removes usable training signal and little noise. This link is not tested. (Tested later, point 24: not
      supported; at equal size lucky trajectories are the weakest training data.)
      **Corrected in point 21:** "supported by text the annotation does not list" was more than the string test
      showed. Read in full, the support sits mostly in the annotated passages the agent did retrieve.
    - **Limits.** The string test is a normalised substring match: it can match by accident and does not show that the
      passage supports the answer. There is no closed-book condition (the agent decides by itself when to search), so
      "EM when the string is never shown" is the nearest thing we have to one. LiveBrowseComp reports the opposite for
      large agents (blocked below closed-book, that is, heavy use of memory); that comparison rests on a summary of the
      paper, not on the paper.
    - **A correction made the same evening.** My first breakdown counted only yes/no questions apart and reported that
      79 % of HotpotQA's surviving answers had the string in a passage read. That figure included the 202 questions
      that name their answer, for which the string test is close to automatic. Planning the 2Wiki run (where such
      questions are common) exposed it. With them counted apart the claim about reading is stronger (0.7 % instead of
      3.3 % when the string is never shown), and the share of HotpotQA's blocked score that is two-option choice is
      larger than I had said (55 % instead of 25 %). Nothing had been committed with the first version.
    - **For the project's title.** "Lucky" was the wrong word for most of these answers on this agent. The label still
      measures something real (annotated evidence was not retrieved), but not what the proposal assumed.
    - **Queued after this** (the user's decision, 6 Dec): the same blocked run on 2Wiki (job `32d_twowiki_blockgold`,
      2,000 questions) and with the 7B agent in 4-bit (a fourth run inside job `32b_bigger_agent`, 500 questions per
      dataset, paired with that agent's own baseline). 2Wiki asks how much is two-option choice where such questions
      are common; the 7B run asks whether a larger agent recalls more.

## 6 Dec, 18:15 — the ten papers of the literature survey, read in full

20. **No paper tests evidence filtering, one leans against our demotion result, and one assumes what job 21 tests.**
    (No experiment; the reading is in RESEARCH_NOTES section 7, with page numbers. Until now the notes on related
    work came from abstracts.)
    - **RQ1.** AgentIR, ITER, LRAT and Critic-R all keep only trajectories with a correct final answer, and none of
      them compares that choice with anything, except LRAT's Table 3: a retriever trained on wrong-answer
      trajectories keeps most of the gain (BrowseComp-Plus success for three agents: base 9.0 / 38.2 / 43.9, wrong
      10.7 / 43.6 / 50.6, correct 11.8 / 45.3 / 52.6). None uses an evidence filter. Our tie is new among these ten
      and agrees with the one neighbouring result.
    - **Job 21.** PathRouter calls correct answers with low evidence overlap "shortcut" or "lucky" successes, finds
      them in 16 to 27 % of its baseline's trajectories, and says they come from parametric memory, from three cases
      and with no condition that removes the evidence. For Search-R1 3B our blocked run says they are read.
    - **Demotion.** ITER trains the retriever to demote documents the agent has already opened and gains 5.8 points
      of task success on BrowseComp-Plus (0.7 on a Wikipedia benchmark). Ours is a hard filter for an agent that
      cannot reopen a passage; the supplement now says so and cites ITER.
    - **RQ2.** The papers rank the inputs as we do (current reasoning best, earlier turns add nothing, retrieved
      documents in the input hurt). But AgentIR's own table has an untuned 4B embedder gaining 3 to 6 points of
      trajectory recall from the reasoning for three of four agents. Our null is a statement about E5-base on
      Wikipedia multi-hop questions, not about reasoning-aware retrieval in general.
    - **RQ3.** No paper uses attention as supervision. The reasoning-length weight of LRAT gives +0.4, +3.5 and −0.7
      in its own ablation.
    - **The submitted report's related-work section** holds against the full papers, with one imprecision: ITER's
      default input has no reasoning.
    - **What I had wrong.** On 6 Dec I predicted, from our E5 numbers, that reasoning added to an untuned encoder
      would not raise the retrieval of new evidence in another team's BrowseComp-Plus study. AgentIR's Table 2 has
      that row for the very backbone they use, and recall rises. I had not read the paper.

    - **Queued after this** (the user's decision, 6 Dec): two jobs that run right after job 30.
      `30b_label_ablations` (replay, ten seeds, three datasets, both inputs): label noise on G1 (10 / 25 / 50 / 100 %
      of the positives replaced by a wrong passage, from ranks 11 to 50 or from the whole corpus), wrong-answer
      trajectories against correct ones at equal size (LRAT's comparison, with our retrieval score and ten seeds),
      no filter, evidence coverage whatever the answer, the four cells answer × evidence at one size, and
      answer-bearing passages as positives. Every condition also gets answer-hit@3 (a top-3 passage contains the
      answer string, whole words), which does not depend on the evidence annotation.
      `30c_empty_search` (2,000 questions per dataset): every search returns nothing, so a correct answer can only
      come from the agent's weights or a guess. That is the run PathRouter's memory explanation lacks.
    - **One fact already, from building the conditions (no training).** The weak positives of C1 and C2 are almost
      the same labels. Share of positive slots that are annotated evidence, sub-query input, 4,800 fit trajectories:
      HotpotQA 45.5 % (C1) against 48.1 % (C2), MuSiQue 33.0 % against 36.5 %, 2Wiki 40.9 % against 41.5 %.
      Trajectories with a wrong answer: 34.5 %, 22.0 %, 35.8 %. Evidence filtering changes which trajectories are
      kept, not what a positive is, so a tie is the expected result; job 30b tests how far the share can fall.
    - **A quirk seen while testing, not fixed.** The answer of a trajectory is the last `<answer>` in the whole
      prompt, and the instruction text holds an example (`<answer> Beijing </answer>`). A trajectory that never
      answers therefore gets "Beijing", and `has_answer` is always 1. In the three baseline test runs that is
      23, 115 and 30 of 2,000 trajectories, and none of them is scored correct, so no reported
      exact match changes. The summaries of the new runs count an answer from the generated text (`stopped == "eos"`).

## 6 Dec, 19:10 — 100 lucky answers read in full by two model judges

21. **Of 100 lucky answers, 93 were read in a passage: 55 are fully supported by what the agent read, 29 rest on a
    step that is not in the passages, 9 lie between, and 7 are not supported. The support is mostly the annotated
    passages the agent did retrieve.** (No job. Script `extended_research/scripts/lucky_sheet.py`; the items, the
    instructions, every label and the seven decisions are in `extended_research/results/lucky_judged/`; tables and
    the sheet in `results/lucky_judged.md`.)
    - **Why.** Point 19 rests on a string test, which can match by accident and does not show support. The plan was
      a sheet for the team to annotate; nobody is free to do it (the user, 6 Dec), so language models judged it.
    - **What was done.** 50 lucky answers of HotpotQA (of 126) and 50 of MuSiQue (of 154), seeded sample of the
      laptop baseline. Two judges, Claude Sonnet and Claude Haiku, each run as separate agents that got the
      instructions and the items and nothing else. An item is the question, the reference answer and the distinct
      passages of the trajectory. A judge did not see the agent's reasoning or answer, the dataset, which passages
      are annotated, or which items are controls. Labels: FULL (every needed fact is in the passages), PARTIAL (the
      fact that gives the answer is there, an earlier step is not), MENTION (the answer text occurs in another
      context), ABSENT. *Read* means FULL or PARTIAL. Each label comes with the passages it rests on and a quote.
    - **Controls, 35 unmarked items.** Both judges: 14 of 15 faithful answers FULL and 15 of 15 read; 10 of 10
      questions shown another question's passages ABSENT; 0 of 10 questions shown another question's passages *that
      contain the answer string* FULL. Quotes found word for word in the passages: 124 of 125 and 125 of 125.
    - **The judges.** Sonnet: 60 FULL, 34 PARTIAL, 6 MENTION, 0 ABSENT (94 read). Haiku: 59, 28, 13, 0 (87 read).
      Same label on 119 of all 135 items (88 %); same side of read / not read on 128 (95 %, Cohen's kappa 0.83).
      All seven disagreements are lucky answers that one judge called PARTIAL and the other MENTION.
    - **Combined.** Both FULL: **55** (HotpotQA 32, MuSiQue 23; 95 % interval for the share 45 to 64 %). One FULL,
      one PARTIAL: 9. PARTIAL: 29 (10 and 19; six of them decided by me). Not read: 7 (3 and 4; one decided by me).
      Read in all: **93** (interval 86 to 97 %). I decided the seven disagreements by reading the items; reasons in
      `adjudicated.json`. Six are PARTIAL by the rubric (the fact that gives the answer is stated, the link to the
      question is not); in item-020 no passage says that the two players are brothers.
    - **Where the support sits.** For Sonnet's 60 FULL labels: annotated passages only 23, annotated and other
      passages 31, other passages only 6 (Haiku: 21, 31, 7). For PARTIAL: 28, 2, 4 (Haiku 21, 6, 1). Every HotpotQA
      trajectory in the sample had retrieved one of its two annotated passages; MuSiQue: none of two in 4 cases, one
      of two in 26, and part of a longer chain in 20.
    - **What this corrects.** Point 19, the supplement and a slide said that lucky answers are mostly "supported by
      text the annotation does not list", and I told the user "another passage that nobody annotated". The string
      test only showed that the string was in *a* passage the agent read. Read in full: of about 60 fully supported
      answers, unannotated text alone carries 6 or 7, an unannotated passage is part of the support in 31, and for
      the rest the annotated passages that were retrieved are enough. What the sheet does confirm is the first half
      of that reading: this agent answers by reading (93 of 100; string test 94 % and 96 %).
    - **What "lucky" then is, for this agent.** Three different things: (a) about half are answers the passages read
      support in full although an annotated passage is missing, so the annotation lists more than the answer needs or
      another passage stands in; (b) about a third rest on a step the agent supplied itself, from what it knows or by
      a guess; (c) choices between two options (points 12 and 19). Unsupported answers are 7 in 100.
    - **PARTIAL is not "earned".** In item-029 the agent placed a show in the wrong Las Vegas hotel; both hotels
      have the same owner, so the answer is right and the sentence it read does give it. The judges did not see the
      agent's reasoning, so the sheet cannot say how often the missing step was a wrong guess.
    - **Limits.** No person checked a label. Judges and adjudicator are language models of one family, the same as
      the assistant that ran the experiments; shared blind spots would not show up as disagreement. The controls show
      the judges can tell a supported answer from a coincidence, not that they grade FULL against PARTIAL well:
      the two judges split 9 answers that way, and both called one faithful answer PARTIAL. The sample is 100 of 280,
      from one seed and one agent. Five of the ten string-coincidence controls were not coincidences (the two
      questions end in the same step); both judges labelled those PARTIAL, which is right, and the other five MENTION.
    - **For RQ1 (reading, mine; not tested).** It fits the tie better than point 19 did: in a lucky trajectory the
      retrieved passages are mostly annotated evidence or enough to answer, so its positives are no worse than a
      faithful trajectory's. Job 30b's four-cell comparison tests this directly.
      **Tested in point 24 (22:20): not supported.** At equal size the lucky cell trains 1.0 to 1.9 points below the
      faithful cell in four of six cells. The tie has another reason: lucky trajectories are too few to matter.

22. **Queued: RQ2 with a modern embedder (job `30d_modern_embedder`, after 30c).** No result yet.
    - **Why.** Every retriever in RQ2 so far (E5, and Agentic-R and Critic-Embed in job 31) is a BERT-size encoder
      that reads its input as one string. The papers that report a gain from the agent's reasoning (AgentIR, ITER,
      LRAT) build on Qwen3-Embedding, and AgentIR's own table has the untuned 4B model gaining from the reasoning
      (point 20). Our "history adds nothing" may be a statement about E5.
    - **What runs.** The same search states replayed with the untuned Qwen/Qwen3-Embedding-0.6B (2025, 1.2 GB,
      downloaded to the laptop on 6 Dec), three datasets, 64 and 256 history tokens. Inputs B0 to B6 and B2q to B6q
      with the embedder's default instruction, and B2r to B6r: the same selected history in the instruction and
      format AgentIR trains with ("Given a user's reasoning followed by a web search query, …", "Reasoning: … Query:
      …"). B2r − B2q isolates the format; B2r − B0 and B6r − B2r are the RQ2 questions for this embedder.
    - **What it cannot show.** The embedder is not fine-tuned on trajectories, so this is not AgentIR; the 4B and 8B
      sizes do not fit the laptop next to anything else; the corpus is still 122,003 passages.
    - **Checked before queuing** (laptop CPU, in a separate clone, so the checkout of the running job was not
      touched): the encoder reproduces the example scores of the model card (0.7646, 0.1414, 0.1355, 0.6000); a query
      that brings its own instruction is not given a second one; a replay of four trajectories on a 191-passage corpus
      ran through all 17 inputs with the model loaded offline. Not checked: speed and memory on the GPU, which job 30
      was using. The estimate of 1.5 to 3 hours is arithmetic (about 80,000 inputs per dataset and budget), not a
      measurement.
    - **Added 19:35 (the user's decision): job `30e_trajectory_embedders`, after 30d.** The two released fine-tunes of
      the same 0.6B embedder that were trained on agent trajectories, now on the laptop (LRAT 1.2 GB, ITER 2.4 GB;
      safetensors weights and tokenizer files only, no custom code). Both are used as released: they were trained on
      other agents' trajectories and other corpora, so this is transfer, not a retriever trained on ours.
      - *LRAT* takes the search query alone at search time (its own code: the generic instruction plus the query).
        It runs the inputs of job 30d.
      - *ITER* was trained on a structured input of its own: main question, the reasoning of the turn, the
        sub-query, the earlier sub-queries, under its own instruction. The replay now builds that input (`N7`) and
        its parts: sub-query only (`N0`), with the question (`N1`), with the reasoning (`N2`), with the earlier
        sub-queries (`N3`). It also fills ITER's reasoning slot with random sentences and with attention-selected
        sentences at the 64-token budget (`N7b4`, `N7b6`, against `N7b2`). That is RQ2 asked of a retriever that was
        trained to use history: which part of the history does it draw on, and does attention selection beat the
        reasoning in its own slot? ITER also gets B0 to B6 with the generic instruction, as every retriever does.
      - 64 history tokens only (ITER's own reasoning field is never cut), three datasets. About 2 to 4 hours, an
        estimate from the number of inputs.
      - *Checked before queuing.* The ITER input built by the replay is identical to the output of ITER's own
        `build_redesign_query` on 1,302 search states (0 differences). On the laptop CPU each encoder ranks the
        relevant passage first for two test queries, with the generic instruction and, for ITER, in its own format.
        The two fine-tunes ship the same tokenizer file and give the same token ids as the base model on three test
        strings; transformers prints a "Mistral regex" warning for ITER's tokenizer, which comes from version
        metadata and changes nothing. The replay's new control flow ran end to end with made-up vectors on the Mac
        (a code check; it produces no result). This time the laptop check loaded one model and a handful of
        sentences. Not checked: speed and memory on the GPU.

## 6 Dec, 22:20 — job 30 (adapter seeds, live) and job 30b (label ablations)

23. **Live, over three training seeds, C1 and C2 give the same exact match; the report's 0.9-point lead of C2 was seed
    noise** (job 30; MuSiQue, 2,000 test questions per run, adapters of seeds 1 and 2 next to seed 0; `SUMMARY.md`
    section 1b).
    - **Against no adapter (EM 19.4).** C1: 20.2, 21.1, 21.3 by seed, mean 20.9, +1.4 [+0.0, +2.8]. C2: 21.2, 21.6,
      20.1, mean 20.9, +1.5 [+0.1, +2.8]. Evidence recall: +2.5 [+1.4, +3.5] and +1.9 [+0.8, +2.9]. So the adapter
      gain is real and about 1.5 points, whichever filter.
    - **C2 minus C1, EM.** +1.0, +0.4, −1.2 by seed; +0.1 [−0.8, +1.0] pooled (per-question mean over the seeds). One
      seed in three has C1 ahead by more than the report had C2 ahead. Which single adapter's interval excludes zero
      against the baseline also changes with the seed: C2 at seeds 0 and 1, C1 at seeds 1 and 2.
    - **A small difference in what the correct answers are.** Per 100 questions C2 gives +0.8 faithful answers
      [+0.0, +1.5] and −0.7 lucky ones [−1.4, +0.0] against C1; the lucky share of correct answers is 35 to 38 % for
      C2 and 39 to 41 % for C1 in every seed (no adapter: 39.6 %). Both intervals touch zero, the faithful one is
      absent in seed 2 (−0.2), and C2 does not retrieve more evidence (evidence complete: −0.1 [−1.0, +0.8]). I report
      it and do not build on it.
    - **Limits.** One dataset, three seeds; the pooled interval covers the choice of questions, not of seeds.
    - **For the report.** Its live table had C2 as the one adapter with a significant EM gain on MuSiQue. With three
      seeds that reads: both adapters gain about 1.5 points and do not differ.

24. **Which labels carry the training signal: plausible wrong positives barely matter, wrong-answer trajectories train
    almost as well as correct ones, and at equal size lucky trajectories are the worst training data** (job 30b;
    replay Recall@3, rank-16 adapter, ten seeds, three datasets, both inputs; settings chosen once on C1's development
    states and shared by every condition; `SUMMARY.md` section 11).
    - **Label noise on gold labels.** A share of G1's positives replaced by a passage from ranks 11 to 50 of the
      frozen retriever (wrong but plausible): at 10, 25 and 50 % replaced the change is between −2.4 and +1.2 points
      over the six cells (HotpotQA sub-query is the most sensitive: −0.6, −1.0, −2.4; MuSiQue and 2Wiki sub-query stay
      within ±0.6). At 100 % it is −3.2 to −8.9, below the frozen retriever. So the adapter tolerates a large share of
      plausible wrong positives.
    - **Why that matters for RQ1 (reading, mine).** Evidence filtering changes the share of positives that are
      annotated evidence by 0.6 to 3.5 points (C1 45.5 / 33.0 / 40.9 %, C2 48.1 / 36.5 / 41.5 % on HotpotQA / MuSiQue /
      2Wiki). The adapter does not react to a change of 25 points. The filter moves label quality by far too little to
      be felt; this is the most direct explanation of the tie so far, and it is measured on gold labels with injected
      noise, not on C1 and C2 themselves.
    - **Wrong positives from the whole corpus destroy the adapter** (−2.5 to −24.4 at 10 %; at 50 % Recall@3 is below 1 point in five cells and
      3.3 in the sixth). This is not ordinary noise tolerance: the negatives are the frozen retriever's top passages, so a random
      positive tells the adapter to move every query away from its own neighbourhood, and because its loss is large it
      dominates the update. There is no per-condition early stopping. I read these rows as a check that the
      replacement works, not as a finding.
    - **Wrong-answer trajectories** (the comparison of LRAT's Table 3). At equal size, training on trajectories with a
      wrong answer is +0.2 / +1.3 on HotpotQA, −0.6 / −0.7 on MuSiQue and +0.3 / −1.1 on 2Wiki against C1 (sub-query
      / question + sub-query; three of the six significantly below). No filter at all against C1: −0.5 to +1.2.
      Answer correctness is worth at most about one point of Recall@3 and often nothing, as in LRAT.
    - **The four cells answer × evidence, each cut to the smallest (380 to 459 trajectories).** Against the faithful
      cell: lucky −1.4, +1.5 (n.s.), −1.0, −0.2 (n.s.), −1.3, −1.9: significantly below in four of six cells. Wrong
      answer with complete evidence: never significantly below (+0.9 on HotpotQA sub-query, the rest within noise).
      Wrong answer with incomplete evidence: below in two of six (−1.3 MuSiQue sub-query, −1.4 2Wiki question +
      sub-query). So, per trajectory, evidence coverage separates good from bad training data better than answer
      correctness does, and lucky trajectories are the weakest cell. **This is the first result in the project that
      goes in the direction of the hypothesis.**
    - **Why it does not rescue RQ1.** Lucky trajectories are 16 %, 27 % and 13 % of the correct ones, so C1 is mostly
      faithful trajectories already, and C2 − C1 at full size stays at +0.1, −0.0 and −0.3 (sub-query). Training on
      complete evidence whatever the answer (`E`) against C1: −0.2 to +0.4. And at about 400 trajectories every cell
      is below the frozen retriever on HotpotQA and 2Wiki (faithful cell 61.3 against 63.9, 54.5 against 56.5), so the
      cells differ in how much they hurt there. The share of annotated positives does not explain the order: the
      wrong-and-incomplete cell has the lowest share (21 / 18 / 26 %) and trains better than the lucky cell on two
      datasets. Eighteen contrasts were tested here.
    - **Answer-bearing labels (`A1`: the newly shown passages that contain a gold answer string; needs the answers
      only, like C1).** 62 to 74 % of these positives are annotated evidence. On Recall@3 of annotated evidence A1 is
      0.2 to 1.6 points below gold labels (five of six significant). On answer-hit@3 (a top-3 passage contains the
      answer string, which does not depend on the annotation, but is the criterion A1 is trained on) A1 is ahead of
      C1 in all six cells, +0.2 to +3.1, four significant, and level with gold labels (−1.0 to +1.8, mixed sign). The
      answer-bearing passages that are *not* annotated are clearly worse positives (−1.4 to −6.3 against A1).
    - **Limits.** Replay only; one adapter size; the answer-hit measure favours A1 by construction; the cells are
      small and the adapter hurts at that size on two datasets; no live run of any of these adapters.
    - **For the three questions.** RQ1's tie now has a measured reason (the filter changes label quality by 1 to 4
      points, the adapter needs tens of points to notice) and a measured exception at equal size (lucky is the worst
      cell). A live test of an A1 adapter would be the natural next step and is not queued.

## 7 Dec, 10:45 — job 30c (closed-book rollouts), jobs 30d and 30e (RQ2 with modern embedders)

25. **With every search empty the agent still gets 15.8 % EM on HotpotQA, 3.4 % on MuSiQue and 18.4 % on 2Wiki; most
    of that is choosing between two options, but 7.2 %, 3.3 % and 3.2 % of the other questions are answered from the
    weights alone. "Not from memory" (points 19 and 21, the supplement) was too strong.** (Job 30c, 2,000 questions
    per dataset, 2 h 25 min; SUMMARY section 12. Check: no passage was returned in any closed-book trajectory.)
    - **Totals.** Normal EM 46.0 / 19.4 / 45.1; closed-book change −30.2 [−32.5, −28.0], −16.1 [−18.1, −14.3],
      −26.6 [−29.1, −24.1]. The agent still searches 2.6 to 2.9 times and writes an answer in 92 to 97 % of cases.
    - **Choices.** Yes/no questions and questions that name their answer: 63.3 % and 56.4 % closed-book on HotpotQA,
      34.1 % and 36.8 % on 2Wiki. They are 195 of the 315 closed-book correct answers on HotpotQA and 334 of 369 on
      2Wiki (2 of 67 on MuSiQue, which has 48 such questions).
    - **Closed-book against gold blocked.** 15.8 against 14.7 on HotpotQA, 3.4 against 4.7 on MuSiQue: passages
      without the annotated evidence are worth about as much as no passages at all.
    - **The correction.** On the other questions the blocked agent had 0.7 % and 0.5 % EM when no shown passage held
      the answer string, and I read that as "no recall". Closed-book, the same questions give 3.2 % and 2.1 %: the
      agent recalls more when it is shown nothing than when it is shown passages without the answer. And where the
      string was shown, closed-book EM is 21.8 % and 9.4 % (blocked: 34.1 % and 25.8 %), so those are questions the
      agent more often knows anyway. Of the blocked-correct answers of this kind, 51 of 131 (39 %) and 26 of 90
      (29 %) are also correct closed-book. For those the string test cannot tell reading from recall.
    - **Lucky answers.** Of the lucky answers of the normal run (other questions only), 22.5 % (25 of 111) and 17.6 %
      (26 of 148) are correct closed-book, against 11.7 % and 4.3 % of the faithful ones. So memory plays a larger
      part in lucky answers than in faithful ones, and about four in five lucky answers still need the passages.
      This fits the judges' count (point 21): about a third rest on a step that is not in the passages.
    - **Limits.** One run per dataset, no seeds. "Correct closed-book" on a single greedy run undercounts what the
      agent could recall on another sampling and counts guesses. 2Wiki has no blocked run yet (job 32d).

26. **A modern embedder does not lose new evidence when the question is added, and attention-selected history still
    does not beat the latest reasoning. The two embedders fine-tuned on agent trajectories (LRAT, ITER) are worse
    than the untuned model they start from, on all three datasets and every input.** (Jobs 30d and 30e, replay of
    the Table 1c search states, 2 h 02 min and 2 h 39 min; SUMMARY section 14. NewGoldRecall@3 unless said.)
    - **Untuned Qwen3-Embedding-0.6B, 64 history tokens.** Sub-query alone: 63.9 / 34.6 / 68.3 (E5: 69.7 / 32.2 /
      68.5). Adding the question: +3.4 [+2.6, +4.2], +0.1 [−0.6, +0.8], +1.1 [+0.4, +1.9]; with E5 it was +4.8,
      −7.0 and −2.5. So the loss on MuSiQue and 2Wiki that the report called the largest effect is a property of
      E5, not of the input. On Recall@3 the question adds 7 to 17 points on every dataset.
    - **History.** The latest reasoning on top of the question: +2.0, −0.6 (n.s.), +1.1. Against random sentences
      of the history it is +7.5, +7.5, +11.3, so the content matters. Attention sentences against the latest
      reasoning: −0.3, +0.2, −0.3 (none significant) at 64 tokens, and −1.0, −0.6, −1.0 (all significant) at 256
      tokens; on Recall@3 they are 0.5 to 1.6 below at 64 tokens. RQ2 is a tie or a small loss with this embedder
      too. AgentIR's instruction format changes NewGoldRecall by −0.4, +1.2, −0.0 and lowers Recall@3 by 1.7 to 3.7.
    - **LRAT and ITER.** Sub-query alone: LRAT 62.7 / 31.0 / 61.5, ITER 58.8 / 28.8 / 52.8, against 63.9 / 34.6 /
      68.3 untuned. With the question LRAT loses 4.8 on MuSiQue and 8.1 on 2Wiki, like E5. ITER in its own trained
      input (reasoning and earlier sub-queries): 62.9 / 27.4 / 51.7; against question + sub-query in the same
      format it is −0.2, −0.4, +0.1 on NewGoldRecall and −4.7, −2.5, −3.9 on Recall@3, and attention sentences in
      its reasoning slot change nothing (+0.1, −0.3, −0.1).
    - **Limits.** Replay on logged search states of one agent, one run per cell, no retraining. LRAT and ITER were
      trained on other agents, other corpora and longer documents, so this is an out-of-domain test of the
      released weights and says nothing about their own benchmarks. Budgets are counted with each embedder's
      tokenizer. No live run with any of these embedders.
    - **For the three questions.** RQ2's conclusion (attention selection adds nothing over the latest reasoning)
      holds with a second, stronger embedder. The report's statement that the input format is the largest effect
      and that its direction depends on the dataset needs "with E5" added.

## 7 Dec, 17:15 — jobs 31 (other retrievers, reranking), 32 (top-20 negatives), 32c and 32d (2Wiki live)

27. **"Attention selection does not beat the latest reasoning" holds for three more retrievers, and a reranker does
    not turn history into a top-3 gain on MuSiQue.** (Job 31, replay of the Table 1c search states of HotpotQA and
    MuSiQue, 6 h 13 min; SUMMARY section 4. NewGoldRecall@3.)
    - **Other retrievers, B6 − B2.** BM25 −1.1 [−1.6, −0.6] / −0.4 (n.s.); Agentic-R −0.5 [−1.0, −0.0] / +0.3
      (n.s.); Critic-Embed −0.5 [−0.9, −0.1] / −0.2 (n.s.). E5 was −0.2 / +0.3, both n.s. So with every retriever
      attention sentences are level with the latest reasoning on MuSiQue and slightly below it on HotpotQA.
    - **Adding the question, B1 − B0.** BM25 +2.7 / −0.7 (n.s.); Critic-Embed +2.9 / −3.3; Agentic-R +19.0 / +11.4.
      Agentic-R was trained with the question in its input, and its sub-query-only score (52.2 / 22.2) is far
      below E5's. The MuSiQue loss from adding the question appears with E5 (−7.0) and Critic-Embed, not with
      BM25, Agentic-R or Qwen3 (point 26).
    - **Reranking** (`BAAI/bge-reranker-base`, top 20 → top 3). Reranking the sub-query's own top 20 with the
      sub-query: +4.8 [+3.9, +5.8] / +3.2 [+2.2, +4.1]. First stage with history, same reranker input: B2 against
      B0 +1.7 / −2.8, B6 against B0 +1.3 / −2.4. Giving the reranker the question as well: 82.7 / 32.7 from B1's
      top 20, 77.1 / 36.3 from B0's top 20. Best MuSiQue pipeline for new evidence: sub-query first stage,
      question + sub-query reranker (36.3, against 32.2 for B0). Best for Recall@3: history first stage and
      question in the reranker (85.6 / 42.2). B6 against B2 after reranking: −0.3 / +0.4, at the edge of
      significance, in opposite directions.
    - **Limits.** Replay only; the states come from the E5 agent, so the other retrievers see states they did not
      produce. One reranker, one run per cell. Job 31 took twice its estimate (6.2 h against 3 h).

28. **Negatives from the top 20 (the cell that had stopped in job 02): C2 = C1 on both datasets.** (Job 32, 2 min;
    SUMMARY section 2. Replay Recall@3, 8 negatives per step.) HotpotQA: frozen 63.9, C1 −0.2, C2 −0.0, C2 − C1
    −0.2 [−0.4, +0.0]: the adapter does not improve on the frozen retriever. MuSiQue: frozen 31.5, C1 +1.5
    [+1.0, +2.1], C2 +2.2 [+1.5, +2.8], C2 − C1 +0.2 [−0.1, +0.5]. The RQ1 tie holds with the hardest negatives.

29. **The attention-weighted adapter on 2Wiki, live: better than no adapter, and not separable from the
    uniform-weight adapter on EM.** (Job 32c, 2,000 test questions per run, 1 h 48 min; SUMMARY section 10.)
    - EM: no adapter 45.1; uniform weights (`C2-matched`) 46.6, +1.5 [−0.5, +3.6]; attention weights (`R3-A-full`)
      48.4, +3.4 [+1.1, +5.5]. All gold passages retrieved: 77.3 / 81.8 / 83.1 %.
    - **Attention against uniform, paired on the same questions:** EM +1.8 [−0.1, +3.6], F1 +1.2 [−0.6, +2.9],
      evidence recall +0.8 [+0.1, +1.5], searches −0.06 [−0.09, −0.03]. The replay gain (point 18, +1.3 on
      Recall@3) carries over to the live agent as more evidence; the EM gain is as large as the adapter's own
      gain and its interval touches zero.
    - **Limits.** One training seed, one live run per adapter, greedy decoding; 2Wiki only. Point 18 showed the
      replay gain does not generalise to HotpotQA or MuSiQue, and no live run tested that there.

30. **Gold passages blocked on 2Wiki: 40 % of EM survives, and 86 % of what survives is a choice between two
    options.** (Job 32d, 2,000 questions, 1 h 05 min; SUMMARY sections 5 and 12.)
    - EM 45.1 → 18.1 (−27.0 [−29.4, −24.6]); closed-book it is 18.4. No gold passage was retrieved in the blocked
      run (checked).
    - By kind of question, normal → blocked → closed-book: yes/no 63.9 → 33.2 → 34.1 (n = 205); answer named in
      the question 57.9 → 33.8 → 36.8 (n = 718); all others 32.9 → 4.6 → 3.2 (n = 1,077). 311 of the 361
      blocked-correct answers are of the first two kinds. Without the evidence the agent does as well with
      searching as without it: on these questions the blocked score is a guess between two options.
    - The other questions: 50 correct with gold blocked, 48 of them with the answer string in a passage shown
      (string test, not a judgement of support); 4 of the 50 are also correct closed-book.
    - **For point 25.** The reading for HotpotQA and MuSiQue (mostly two options or reading another passage; a
      minority recalled) holds on a third dataset, with the two-option share at its largest.
    - **Limits.** One run, no seeds. No model judge read the 2Wiki answers.

**Job 32b (7B agent, 4-bit) failed** after 15 minutes: the vLLM server stopped with "Engine core initialization
failed" before serving a request, and the queue's log does not show the root cause. No 7B number exists.
Likely cause, not proven: current vLLM needs the separate `vllm-bnb-plugin` package for BitsAndBytes, and the job
installed only `bitsandbytes`. The job also waited its full 15 minutes on a server that may have died at once, and
the server log was overwritten by the next job. Job `36_bigger_agent_retry` installs the plugin, stops waiting when
the server process is gone and keeps the log of each attempt; it runs after job 35 and is untested until then.

**The pull of 7 Dec failed once** (connection dropped; a truncated copy, and the summary was then rebuilt from old
files before the error was noticed). `todo/pull_results.sh` now tries each copy three times and exits 1 if one
never succeeded.

## 8 Dec, 02:00 — job 36 failed; a methodological audit; equivalence tests; jobs 38 to 40 queued

**Job 36 (7B agent retry) failed after one minute, and the 7B agent is recorded as not feasible on this setup.**
`vllm-bnb-plugin` 0.0.3 does not import under the laptop's vLLM 0.22.1 (`cannot import name 'hf_api'`), and because
vLLM loads plugins at start-up no agent server could start while it was installed, the 3B one included. The plugin
was removed by hand on 8 Dec (`uv pip uninstall vllm-bnb-plugin`); `vllm serve` starts again. Why job 32b failed
is still unknown. Running the 7B agent would need a newer vLLM, which would change the engine version against
every earlier results table. No larger agent was tested; this stays the main open limit.

31. **C1 and C2 are equivalent within half a point on HotpotQA and MuSiQue; on 2Wiki and in the live comparison the
    data cannot say.** (Analysis of existing runs, no new training; SUMMARY section 15.) An outside audit of the
    project (7 Dec) pointed out that "the interval contains zero" is not "the two are the same". Two one-sided
    tests with its margins, ±0.5 points of Recall@3 in replay and ±1.0 point of exact match live, 90 % intervals:
    - Adapter, ten training seeds, interval over seeds. HotpotQA: C2 − C1 +0.09 [−0.06, +0.23], against
      size-matched C1 +0.29 [+0.09, +0.49]. MuSiQue: −0.00 [−0.29, +0.28] and −0.09 [−0.28, +0.10]. All four inside
      ±0.5: equivalent. 2Wiki: −0.29 [−0.51, −0.08] and −0.23 [−0.50, +0.04]: undecided, the lower ends touch the
      margin (C2 is if anything slightly worse there).
    - Live exact match on MuSiQue, three training seeds, resampling seeds and then questions: +0.05
      [−1.30, +1.38] against ±1.0: undecided. Three seeds resolve about 2.3 points, not one.
    - **Limits.** The margins were fixed before this table was computed but after the results were known, so this
      is not a pre-registered test. One adapter size; replay.
    - **For the report.** "Tie" can be replaced by "equivalent within 0.5 points of Recall@3" for the adapter on
      HotpotQA and MuSiQue, and by nothing stronger than "no difference detected" for 2Wiki and for live EM.

**Queued from the audit (cheap ones only):** job 38, the earlier sub-queries as retrieval history (ITER's
recommendation; new inputs B7 and B7q in `history/replay.py`, smoke-tested on 60 questions); job 39, two more
training seeds of the 2Wiki live comparison of job 32c; job 40, three more seeds of both-tower fine-tuning on
MuSiQue. **Not queued:** a human evidence audit (nobody on the team can annotate), BrowseComp-Plus (another team's
study), a Wikipedia-scale corpus, trajectories regenerated per retriever, MuSiQue-Full, and the 7B agent: each
needs days, new data or other hardware.

## 8 Dec, 13:40 — jobs 33, 35, 40 (both towers), 37 (larger encoder), 38 (earlier sub-queries), 39 (2Wiki live seeds)

32. **Training the passage side too changes nothing for RQ1: over five seeds C2 and C1 differ by 0.1 points.**
    (Jobs 33, 35, 40; E5-base-v2, shared encoder, corpus re-encoded after every run, batch 8; replay Recall@3;
    5.8 h, 4.9 h and 3.7 h; SUMMARY sections 3 and 15.)
    - **MuSiQue, five training seeds** (frozen 31.5). C2 − C1 by seed: −0.1, +0.1, +0.9, −0.4, +0.0; mean +0.10,
      95 % interval over seeds [−0.51, +0.70]. Against size-matched C1: −0.2, +0.7, +0.6, −0.2, +0.1; mean +0.20
      [−0.30, +0.71]. Single seeds have per-question intervals that exclude zero in both directions (+0.9
      [+0.5, +1.3] at seed 2, −0.4 [−0.9, −0.0] at seed 3): the warning of point 11 again.
    - **Equivalence at ±0.5.** The 90 % intervals are [−0.37, +0.56] and [−0.18, +0.59]: undecided by a hair.
      Five seeds resolve about 0.6 points here.
    - **Gold labels** (two seeds): +4.8 and +4.7 over the frozen retriever on MuSiQue, +1.1 and +1.1 on HotpotQA;
      2.7 points ahead of C1 on MuSiQue. With the passage index frozen the same recipe gave +4.1 and +1.0, so
      training the passage side adds about half a point for gold labels and nothing for trajectory labels
      (C1 +1.9 here, +1.8 there).
    - **HotpotQA, two seeds:** C2 − C1 +0.0 and +0.2.
    - **A quarter of the data** (one subset, one seed): C2 − C1 +0.7 [+0.4, +1.1] on MuSiQue, +0.2 on HotpotQA.
      This is the same random subset that was the favourable draw in point 11, so I do not count it.
    - **For the report.** The limitation "the passage side was frozen in every fine-tuning run" is closed for
      E5-base: the tie holds in the cited setting too.

33. **The larger encoder with both towers (batch 2): C2 ahead of C1 by 0.8 points in the one seed that ran.**
    (Job 37, e5-large-v2, MuSiQue, 2.8 h; batch 4 did not fit the 8 GB card, job 34.) C1 +1.4 [+0.7, +2.0], C2
    +2.2 [+1.5, +2.9] over the frozen 33.1; C2 − C1 +0.8 [+0.3, +1.3]. One seed, a batch of 2 (a different
    training setup from every other run), and E5-base seeds differ by up to 0.9 points in the same comparison
    (point 32). I report it as not interpretable without more seeds; it is not evidence for filtering.

34. **The earlier sub-queries as history (ITER's recommendation) do not help an untuned retriever: they are below
    question + sub-query in all six cells.** (Job 38, replay of the Table 1c states, 64-token budget, 41 min;
    SUMMARY section 16. NewGoldRecall@3. B7 = question + sub-query + earlier sub-queries.)
    - **B7 against no history (B1).** E5: −0.9 [−1.2, −0.5], −1.1 [−1.5, −0.8], −2.7 [−3.2, −2.3] on HotpotQA /
      MuSiQue / 2Wiki. Qwen3-Embedding-0.6B: −0.7, −1.8, −2.0, all significant.
    - **B7 against the latest reasoning (B2).** E5: +0.4 (n.s.), −2.8 [−3.6, −2.0], −0.6 (n.s.). Qwen3: −2.7,
      −1.3, −3.2, all significant.
    - **B7 against attention sentences (B6).** E5: +0.5 (n.s.), −3.1, +0.4 (n.s.). Qwen3: −2.4, −1.5, −2.8.
    - Without the question the earlier sub-queries cost 1.1 to 5.7 points against the sub-query alone.
    - On Recall@3 (gold passages whether new or not) B7 is within a point of B1: the earlier sub-queries pull
      the search back to passages already found.
    - **Limits.** Replay; untuned retrievers. ITER trains its retriever on this input and demotes seen passages;
      this test says the input alone, without that training, is not useful here. Earlier sub-queries are short
      (8 to 14 tokens added on average), since trajectories have at most four searches.

35. **The live RQ3 gain on 2Wiki does not hold over three training seeds.** (Job 39, 2,000 questions per run,
    3.5 h; with job 32c; SUMMARY section 10.)
    - Exact match: no adapter 45.1; uniform weights 46.6, 46.6, 46.8 by seed; attention weights 48.4, 47.5, 46.2.
    - **Attention against uniform, paired by seed:** EM +1.8, +0.9, −0.6; mean +0.7, 95 % interval over seeds
      and questions [−1.1, +2.6]. F1 +0.7 [−0.9, +2.3]. Evidence recall +0.8, +0.3, −0.1; mean +0.3
      [−0.4, +1.1]. Seed 0 (job 32c, point 29) was the most favourable of the three on every measure.
    - **Against no adapter** (mean of three seeds, interval over questions): uniform +1.6 EM [−0.1, +3.4],
      attention +2.3 [+0.6, +4.1]; evidence recall +2.3 and +2.6, both clearly above zero.
    - **What I now believe about RQ3.** The replay gain on 2Wiki is real (ten of ten seeds, +0.4 to +0.65 points
      of Recall@3) and too small to show in the agent's answers: live, attention weights and uniform weights
      cannot be told apart. Point 29's "the gain reaches evidence recall" was one seed and is withdrawn.
    - **Limits.** Three seeds; 2Wiki only; greedy decoding.

## What went wrong on 5 Dec (and what it cost)

The first version of job 03 trained both towers with a batch of 16 queries (256 passages per update). That needs about
7 GB. On Windows the NVIDIA driver does not fail at the 8 GB limit but overflows into system memory, so the job ran at
8.7 s per update instead of about 1.8 and would have needed about 20 more hours. It ran for 5.5 hours before I checked
and stopped it; my 3-hour estimate came from a 300-trajectory smoke run that was too small to show it. Changes:
`finetune.py` caps its GPU memory, prints seconds per update, never changes the batch by itself, keeps finished
conditions on a rerun, and can abort a crawling run; both-tower runs use a batch of 8 and moved to the end of the
queue (jobs 33 to 35, about 13 hours), so they no longer block anything.

## What went wrong on 6 Dec (and what it cost)

- **Job 11 lost its MuSiQue half.** The larger encoder peaked at 6.25 GB under a 6.4 GB cap; the second run on MuSiQue
  went over it and the job stopped (HotpotQA finished). Job 11b reran MuSiQue with the cap at 92 % and the same recipe;
  `finetune.py` now also clears the previous run's optimizer state before it starts the next one, and prints the
  memory peak and the seconds per update for every run. Cost: 20 minutes.
- **Job 12 held the queue for three hours with the GPU idle** (07:46 to 10:50). It downloads the 7B agent before it
  starts; the checkpoint is 30.5 GB, not the 15 GB I had written in the job, and the connection crawled and then
  stalled at 21.6 GB. I only saw it at 10:47. The job was stopped by hand, the download was restarted in its own tmux
  session (it then ran at about 30 MB/s), and the job comes back later as `32b_bigger_agent`, where a missing file
  can cost at most 30 minutes. A job that needs a large download should never sit in front of GPU jobs.
- **The Mac went to sleep at 02:30** (on battery) and the keep-alive connection dropped. The queue kept running: the
  laptop does not need the connection once the jobs are inside tmux. Only the watcher that should have told me about
  job 12 was lost with it.
- **The pull script copied about 4 GB it was meant to skip.** `todo/pull_results.sh` excludes cache files by pattern,
  and since I added `nullglob` for the third dataset (commit a68304f) the laptop's shell dropped every unquoted
  `--exclude=*.x` option, because it matched no file name. Each pull since then copied the query caches and one
  encoder index: 4.4 GB instead of 190 MB, one file of 3 GB among them. Found at 13:00 when a pull took minutes
  instead of seconds; the patterns are now quoted. No result was affected. About 3.7 GB of cache files sit
  under `results/ours/` on the Mac (git-untracked) and can be deleted.
- **Job 10 ran its attention conditions with the other datasets' layer choice**, a default I had not overridden for
  the new dataset. Job 10b repeated them with the variant 2Wiki's development questions chose, and the sign of the
  RQ3 result changed (point 14). Had the first cell been reported as it was, it would have read "attention weights
  hurt on a third dataset".
- **I read more into the string test of job 21 than it showed** (point 19, written 17:30, committed and pushed in
  1f3c43a). "The answer string is in a passage the agent read" became "the answer is supported by text the annotation
  does not list" in FINDINGS, in the supplement, in a slide note and in an answer to the user. The second half was
  never measured for the normal run. Found two hours later by the judged sheet (point 21) and corrected in all four
  places. A reading that goes beyond the measurement should say which half is measured.
- **A wrong time in a heading.** The entry for point 20 was headed 19:30; it was written and committed at 18:15.
- **A check of mine took 6.4 GB of the laptop's 11 GB while job 30 was running** (19:00, for a few minutes): the smoke
  test of the new embedder loaded the whole corpus and the training trajectories next to the model, and the queue's
  processes were partly swapped out. The chunk that overlapped took 4.4 minutes, against 3.9 to 4.3 for the twelve
  before it; no result depends on timing. A check on the queue's machine should load only what it needs.
- **Two time estimates of mine were off in opposite directions.** Job 30: I wrote 3.7 hours; it took 5.0 (16:31 to
  21:30), because a run of 2,000 questions takes about 75 minutes with its overhead and not 55. Job 30b: I wrote
  about 50 minutes; it took 18. Neither changed a result; the user was told 20:15 for job 30 and then 21:30.
- **"Not from memory" went further than the blocked run showed** (points 19 and 21, the supplement, a slide note).
  The blocked run had 0.7 % and 0.5 % EM where no shown passage held the answer, and I concluded the agent does not
  recall. That subset is selected (questions whose answer turns up elsewhere in the corpus were removed from it) and
  the agent was reading unhelpful passages. The closed-book run (point 25) gives 3 to 7 % from the weights alone, and
  29 to 39 % of the blocked-correct answers are also correct closed-book. Corrected on 7 Dec in the supplement, the
  poster and the slide note.
