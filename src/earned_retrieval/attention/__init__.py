"""RQ3 / E1 — attention signals from one teacher-forced pass over a logged trajectory (TODO, Phase 1 E1).

Plan: re-tokenise `raw` from a trajectory record with the frozen agent, run a single forward pass with
`attn_implementation="eager"` and `output_attentions=True` (works on CUDA/MPS/CPU), and reduce attention from
(a) the next-step tokens after each <information> block to each passage span  -> a_t(d), the per-passage usefulness
(b) the sub-query tokens q_t to the history span s_t                           -> phi(s_t) token selection (RQ2)
Position bias is removed by subtracting the per-slot mean over the corpus of trajectories.
"""
