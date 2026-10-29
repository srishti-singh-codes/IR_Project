#!/usr/bin/env bash
# Runs after the index chain: does vllm-metal honour the loop's stop strings and tokenize like Transformers?
B="${LOG_DIR:-logs}"
M="${MLX_DIR:-/private/tmp/claude-501/-Users-srishti-Github-IR-Project/d71f9567-49cd-4a81-b974-e099911e2bb7/scratchpad/mlx}"   # folder holding searchr1-3b-it-bf16 (mlx_lm convert --dtype bfloat16)

echo "GPU free at $(date)"
/opt/homebrew/bin/vllm serve $M/searchr1-3b-it-bf16 --served-model-name searchr1 --port 8011 --max-model-len 4096 --max-num-seqs 8 > $B/server_stoptest.log 2>&1 & SP=$!
for i in $(seq 1 120); do curl -fs localhost:8011/v1/models >/dev/null 2>&1 && break; sleep 5; done
curl -fs localhost:8011/v1/models >/dev/null 2>&1 || { echo "server did not come up"; grep -i "error" $B/server_stoptest.log | tail -3; kill $SP; exit 1; }
echo "server up after $((i*5))s"
cd /Users/srishti/Github/IR_Project && HF_HUB_OFFLINE=1 .venv/bin/python - <<'PY' 2>&1 | grep -v -i "warn\|deprecat"
import json, requests, transformers
from earned_retrieval.data.build_corpus import SEARCH_R1_PROMPT
from earned_retrieval.agent.searchr1 import STOP_SEQS
mid="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3"
tok=transformers.AutoTokenizer.from_pretrained(mid)
qs=[json.loads(l)["question"] for l in open("downloadable_files/data/hotpotqa/test.jsonl")][:5]
stops=sorted({s.strip() for s in STOP_SEQS}); print("stop strings sent:", stops)
ok=True
for q in qs:
    q2=q.strip()+("" if q.strip().endswith("?") else "?")
    msg=[{"role":"user","content":SEARCH_R1_PROMPT.format(question=q2)}]
    hf_len=len(tok.encode(tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)))
    r=requests.post("http://localhost:8011/v1/chat/completions", json={"model":"searchr1","messages":msg,"max_tokens":512,"temperature":0,"stop":stops,"include_stop_str_in_output":True}, timeout=600).json()
    c=r["choices"][0]; text=c["message"]["content"]
    checks={"prompt_tokens_match": r["usage"]["prompt_tokens"]==hf_len, "finish_stop": c["finish_reason"]=="stop",
            "ends_with_search_tag": text.rstrip().endswith("</search>") or text.rstrip().endswith("</answer>"), "no_information_tag": "<information>" not in text}
    ok &= all(checks.values())
    print("\nQ:", q); print("  vllm prompt_tokens", r["usage"]["prompt_tokens"], "| HF", hf_len, "|", checks, "| completion_tokens", r["usage"]["completion_tokens"])
    print("  tail:", json.dumps(text[-120:]))
print("\nALL CHECKS PASS" if ok else "\nSOME CHECK FAILED")
PY
kill $SP 2>/dev/null; sleep 2; echo "done $(date)"
