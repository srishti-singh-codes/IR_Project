"""RQ1 / RQ3 / E2 — rank-16 zero-initialised residual adapter on cached E5 query embeddings (TODO, Phase 1 E2).

q' = q + B(A q), A: 768->16, B: 16->768 (B zero-init) ~ 25K params; trained with InfoNCE against cached passage
embeddings under label conditions C1 (correctness-only), C1' (all), C2 (faithful-only), C3 (+lucky negatives),
C4 (attention labels).  CPU is sufficient.
"""
