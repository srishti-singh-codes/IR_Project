#!/usr/bin/env bash
# Times (1) Transformers on MPS at batch 1/2/4/8, (2) MLX bf16 single and batched, (3) greedy parity.
# Note: generation is deliberately NOT stopped at </search> here (fixed token budget for timing), so the
# printed continuations contain made-up <information> text; the real agent loop stops and retrieves.
# Waits for the critic-embed encoder to release the GPU, then times (1) Transformers on MPS at batch 1/2/4/8,
# (2) MLX bf16 single-stream and batched, and (3) greedy-output parity HF vs MLX on 3 prompts.
set -u
R=/Users/srishti/Github/IR_Project
S="${MLX_DIR:-/private/tmp/claude-501/-Users-srishti-Github-IR-Project/d71f9567-49cd-4a81-b974-e099911e2bb7/scratchpad/mlx}"   # venv with mlx-lm
export MLX_MODEL="${MLX_MODEL:-$S/searchr1-3b-it-bf16}"           # bf16 conversion: python -m mlx_lm convert --hf-path <agent> --mlx-path ... --dtype bfloat16
while pgrep -f "er build-index --retriever critic-embed" >/dev/null; do sleep 30; done
while pgrep -f "er retrieval-eval" >/dev/null; do sleep 15; done
echo "GPU free at $(date)"
cd "$R"
echo "===== HF / MPS"
HF_HUB_OFFLINE=1 .venv/bin/python - <<'EOF' 2>&1 | grep -v -i "warn\|deprecat\|Loading checkpoint"
import time, torch, transformers, json
from earned_retrieval.device import get_device, get_dtype
from earned_retrieval.data.build_corpus import SEARCH_R1_PROMPT
mid="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3"
dev=get_device(); dt=get_dtype(dev)
tok=transformers.AutoTokenizer.from_pretrained(mid, padding_side="left")
t0=time.time(); model=transformers.AutoModelForCausalLM.from_pretrained(mid, dtype=dt).to(dev).eval(); print(f"load {time.time()-t0:.1f}s dev={dev} dtype={dt}")
qs=[json.loads(l)["question"] for l in open("downloadable_files/data/hotpotqa/test.jsonl")][:8]
prompts=[tok.apply_chat_template([{"role":"user","content":SEARCH_R1_PROMPT.format(question=q)}], add_generation_prompt=True, tokenize=False) for q in qs]
def sync():
    if dev.type=="mps": torch.mps.synchronize()
def run(bs, new=96):
    batch=tok(prompts[:bs], return_tensors="pt", padding=True).to(dev); sync(); t0=time.time()
    with torch.no_grad(): out=model.generate(**batch, max_new_tokens=new, min_new_tokens=new, do_sample=False, pad_token_id=tok.eos_token_id)
    sync(); d=time.time()-t0; return d, new*bs/d, batch["input_ids"].shape[1]
run(1,16)
for bs in (1,2,4,8):
    d,tps,L=run(bs); print(f"HF batch={bs} prompt_len={L} wall={d:.1f}s tokens/s total={tps:.1f} per-seq={tps/bs:.1f} mps_mem={torch.mps.current_allocated_memory()/1e9:.1f}GB")
# prefill cost on a long context (2K tokens) - the agent's later turns look like this
long=tok(prompts[0]+("Doc 1(Title: x) " + "lorem ipsum dolor sit amet "*60)*6, return_tensors="pt").to(dev)
sync(); t0=time.time()
with torch.no_grad(): model.generate(**long, max_new_tokens=32, min_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
sync(); print(f"HF long-context prompt_len={long['input_ids'].shape[1]} 32 new tokens wall={time.time()-t0:.1f}s")
for i in range(3):
    b=tok(prompts[i:i+1], return_tensors="pt").to(dev)
    with torch.no_grad(): o=model.generate(**b, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
    print(f"HF greedy[{i}]:", json.dumps(tok.decode(o[0][b['input_ids'].shape[1]:], skip_special_tokens=True)))
EOF
echo "===== MLX bf16"
cd "$S"
HF_HUB_OFFLINE=1 .venv/bin/python - <<'EOF' 2>&1 | grep -v -i "warn\|deprecat"
import time, json
import mlx.core as mx
from mlx_lm import load, generate, batch_generate
from mlx_lm.sample_utils import make_sampler
# Search-R1 prompt inlined (the MLX venv does not have the project package)
P=("Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. "
   "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. "
   "You can search as many times as your want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. "
   "For example, <answer> Beijing </answer>. Question: {question}\n")
t0=time.time(); model, tok = load(__import__("os").environ["MLX_MODEL"]); print(f"load {time.time()-t0:.1f}s")
qs=[json.loads(l)["question"] for l in open("/Users/srishti/Github/IR_Project/downloadable_files/data/hotpotqa/test.jsonl")][:8]
texts=[tok.apply_chat_template([{"role":"user","content":P.format(question=q)}], add_generation_prompt=True, tokenize=False) for q in qs]
ids=[tok.encode(t) for t in texts]          # batch_generate takes token-id lists
greedy=make_sampler(temp=0.0)
generate(model, tok, prompt=texts[0], max_tokens=16, verbose=False, sampler=greedy)
t0=time.time(); out=generate(model, tok, prompt=texts[0], max_tokens=96, verbose=False, sampler=greedy); d=time.time()-t0
n=len(tok.encode(out)); print(f"MLX batch=1 wall={d:.1f}s tokens/s={n/d:.1f} (generated {n}) peak_mem={mx.get_peak_memory()/1e9:.1f}GB")
for bs in (2,4,8):
    t0=time.time(); res=batch_generate(model, tok, prompts=ids[:bs], max_tokens=96, verbose=False, sampler=greedy); d=time.time()-t0
    n=sum(len(tok.encode(t)) for t in res.texts); print(f"MLX batch={bs} wall={d:.1f}s tokens/s total={n/d:.1f} per-seq={n/d/bs:.1f} peak_mem={mx.get_peak_memory()/1e9:.1f}GB")
long=texts[0]+("Doc 1(Title: x) " + "lorem ipsum dolor sit amet "*60)*6
t0=time.time(); generate(model, tok, prompt=long, max_tokens=32, verbose=False, sampler=greedy); print(f"MLX long-context prompt_len={len(tok.encode(long))} 32 new tokens wall={time.time()-t0:.1f}s")
for i in range(3):
    o=generate(model, tok, prompt=texts[i], max_tokens=80, verbose=False, sampler=greedy); print(f"MLX greedy[{i}]:", json.dumps(o))
EOF
echo "===== done $(date)"
