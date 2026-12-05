#!/usr/bin/env bash
# Read-passage demotion, live (Milestone 1's "+D" conditions): a passage the agent has already been shown is never
# returned again.  Tests the explanation for the 5.3-point EM loss of "question + sub-query" on MuSiQue (the full
# question keeps retrieving passages already read).  Four runs of 2,000 questions, about 55 minutes each:
#   e5_Qq_norepeat (question + sub-query, demoted) and e5_subquery_norepeat (sub-query, demoted), MuSiQue first.
source "${REPO:?}/extended_research/jobs/_env.sh"
for d in musique hotpotqa; do
  HISTORY_MODE=Qq       EXCLUDE_READ=1 live $(test_chunks "$d")
  HISTORY_MODE=subquery EXCLUDE_READ=1 live $(test_chunks "$d")
done
