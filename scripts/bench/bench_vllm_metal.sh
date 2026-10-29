#!/usr/bin/env bash
# Timing only: requests use ignore_eos / fixed max_tokens, so continuations include made-up <information> text.
# After the engine benchmark has finished and vllm-metal (brew) is installed: serve the bf16 MLX conversion of the
# Search-R1 agent with vllm-metal, then measure single-stream and 8-concurrent throughput and greedy parity.
set -u
M=/private/tmp/claude-501/-Users-srishti-Github-IR-Project/d71f9567-49cd-4a81-b974-e099911e2bb7/scratchpad/mlx
S=/private/tmp/claude-501/-Users-srishti-Github-IR-Project/2ff65470-9bab-487c-90d5-6da5d3834476/scratchpad/bench
while pgrep -f "brew.rb install vllm-project" >/dev/null; do sleep 20; done
command -v vllm >/dev/null || { echo "vllm not on PATH after brew install"; exit 1; }
echo "starting vllm-metal at $(date)"
vllm serve "$M/searchr1-3b-it-bf16" --served-model-name searchr1 --port 8011 --max-model-len 4096 --max-num-seqs 16 > "$S/server.log" 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -fs localhost:8011/v1/models >/dev/null 2>&1 && break; sleep 5; done
curl -fs localhost:8011/v1/models >/dev/null 2>&1 || { echo "server did not come up"; tail -40 "$S/server.log"; kill $SP; exit 1; }
echo "server up after $((i*5))s"
/Users/srishti/Github/IR_Project/.venv/bin/python - <<'EOF'
import json, time, requests, sys, concurrent.futures as cf
sys.path.insert(0, "/Users/srishti/Github/IR_Project/src")
from earned_retrieval.data.build_corpus import SEARCH_R1_PROMPT
qs=[json.loads(l)["question"] for l in open("/Users/srishti/Github/IR_Project/downloadable_files/data/hotpotqa/test.jsonl")][:8]
URL="http://localhost:8011/v1/chat/completions"
def call(q, n=96):
    r=requests.post(URL, json={"model":"searchr1","messages":[{"role":"user","content":SEARCH_R1_PROMPT.format(question=q)}],
                               "max_tokens":n,"temperature":0,"ignore_eos":True}, timeout=600).json()
    return r["choices"][0]["message"]["content"], r["usage"]["completion_tokens"]
call(qs[0], 16)
t0=time.time(); txt,n=call(qs[0]); d=time.time()-t0; print(f"vllm-metal batch=1 wall={d:.1f}s tokens/s={n/d:.1f}")
for bs in (2,4,8):
    t0=time.time()
    with cf.ThreadPoolExecutor(bs) as ex: res=list(ex.map(call, qs[:bs]))
    d=time.time()-t0; n=sum(r[1] for r in res); print(f"vllm-metal concurrent={bs} wall={d:.1f}s tokens/s total={n/d:.1f} per-seq={n/d/bs:.1f}")
long=SEARCH_R1_PROMPT.format(question=qs[0])+("Doc 1(Title: x) " + "lorem ipsum dolor sit amet "*60)*6
t0=time.time(); r=requests.post(URL, json={"model":"searchr1","messages":[{"role":"user","content":long}],"max_tokens":32,"temperature":0,"ignore_eos":True},timeout=600).json()
print(f"vllm-metal long-context prompt_tokens={r['usage']['prompt_tokens']} 32 new tokens wall={time.time()-t0:.1f}s")
for i in range(3):
    r=requests.post(URL, json={"model":"searchr1","messages":[{"role":"user","content":SEARCH_R1_PROMPT.format(question=qs[i])}],"max_tokens":80,"temperature":0},timeout=600).json()
    print(f"vllm greedy[{i}]:", json.dumps(r["choices"][0]["message"]["content"]))
EOF
kill $SP 2>/dev/null; sleep 2
echo "done $(date)"
