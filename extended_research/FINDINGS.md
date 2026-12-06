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
  almost no gain in earned ones. The two HotpotQA cells are still running.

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

## What went wrong on 5 Dec (and what it cost)

The first version of job 03 trained both towers with a batch of 16 queries (256 passages per update). That needs about
7 GB. On Windows the NVIDIA driver does not fail at the 8 GB limit but overflows into system memory, so the job ran at
8.7 s per update instead of about 1.8 and would have needed about 20 more hours. It ran for 5.5 hours before I checked
and stopped it; my 3-hour estimate came from a 300-trajectory smoke run that was too small to show it. Changes:
`finetune.py` caps its GPU memory, prints seconds per update, never changes the batch by itself, keeps finished
conditions on a rerun, and can abort a crawling run; both-tower runs use a batch of 8 and moved to the end of the
queue (jobs 33 to 35, about 13 hours), so they no longer block anything.

