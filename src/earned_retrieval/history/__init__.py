"""RQ2 / E3 — retriever-input conditions replayed on logged trajectories (TODO, Phase 1 E3).

Conditions of Table 1(c): sub-query only | + past sub-queries | + reasoning (AgentIR-style) | + phi (attention
select) | + phi + M_t penalty | oracle selection (keep a history item only if appending it raises gold recall).
Replays re-embed the (modified) query with the frozen retriever and report retrieval metrics only.
"""
