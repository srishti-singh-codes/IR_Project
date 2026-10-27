"""RQ3 / E1 — attention signals from one teacher-forced pass over a logged trajectory.

* spans.py           : char -> token spans of question, r_t, q_t, D_t (per doc), next-step tokens, history s_t
* teacher_forced.py  : forward pass with eager attention + per-layer hooks -> a_t(d) (per-passage usefulness)
                       and phi_t (sub-query -> history token attention)
* analysis.py        : E1 go/no-go: position-debiased AUC of a_t vs gold membership, shuffled control, lucky share
"""
