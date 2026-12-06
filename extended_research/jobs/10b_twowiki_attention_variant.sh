#!/usr/bin/env bash
# Repairs the attention part of job 10.  On 2WikiMultiHopQA the development questions chose another attention variant
# (all layers, no length normalisation: within-step AUC 0.725) than on the other two datasets (layer 24, density:
# only 0.587 on 2Wiki), but job 10 ran the rank combination and the RQ3 adapter conditions with the layer-24 default.
# Both are rerun here with the variant the 2Wiki development questions selected.  About 5 minutes, GPU.
# The layer-24 results stay where they are (results/ours/xr/twowiki_e2, rank_combo_twowiki_e5.L24eta1.json).
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
D=twowiki
cp -n "results/ours/attention/rank_combo_${D}_e5.json" "results/ours/attention/rank_combo_${D}_e5.L24eta1.json"
$PY -m earned_retrieval.attention.rank_combo --dataset "$D" --variant all/eta0 || exit 1
$PY -m earned_retrieval.adapter.train --dataset "$D" --inputs q --layer all --eta 0 --no-save --out-root "results/ours/xr/${D}_e2_all0"
