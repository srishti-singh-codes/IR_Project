#!/usr/bin/env bash
# Evidence-blocked rollouts (the protocol of LiveBrowseComp, arXiv:2605.28721, applied to our corpus): the gold
# passages of each question can never be retrieved, everything else is unchanged.  A correct answer in this run cannot
# come from the annotated evidence, so it measures how much the agent answers from memory or from other passages --
# a causal counterpart of the "lucky" label.  2,000 questions per dataset, about 55 minutes each.
# Output: results/chunks/<chunk>/e5_subquery_blockgold.jsonl
source "${REPO:?}/extended_research/jobs/_env.sh"
for d in musique hotpotqa; do BLOCK_GOLD=1 live $(test_chunks "$d"); done
