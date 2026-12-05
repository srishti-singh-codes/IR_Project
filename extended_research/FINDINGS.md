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

**4. No hidden opposite effects by question type** (`results/breakdown.md`): the adapter and live comparisons are
ties in every stratum (HotpotQA bridge / comparison; MuSiQue 2 / 3 / 4-hop). The per-turn breakdown of the retrieval
inputs needs job 04.
