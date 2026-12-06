"""Full fine-tuning of the dense retriever under the RQ1 conditions, with the recipe of a cited paper only.

Recipe = Agentic-R (Liu et al., 2026), as released in third_party/Agentic-R/tevatron/scripts/train_agentic-R.sh:
e5-base-v2, one shared encoder for queries and passages ("query: " / "passage: " prefixes, mean pooling, L2-normalised),
contrastive loss over [1 positive + 15 sampled negatives] of the query plus every other passage in the batch
(in-batch negatives), temperature 0.01, AdamW lr 2e-5 with linear decay, 2 epochs, fp16, gradient checkpointing.
What differs from their script, and why: one 8 GB GPU instead of eight, so the batch is 16 queries (their effective
batch is 8 x 32) and the maximum length is 256 tokens (the length the index is built with) instead of 512; the
negatives come from the frozen retriever's top-100 (they sample lower-ranked candidates of their 20 labelled ones).
None of these is tuned on our data.  With --tower both, 16 queries x 16 passages need about 7 GB and do not fit an
8 GB card, so those runs are given --batch 8 (128 passages per update); the batch is part of the recorded recipe and
is never changed inside a run.

  --tower both   their setting: the shared encoder changes, so the corpus is re-encoded after training
  --tower query  the passage index stays frozen; only the query side learns (the same data and loss)
  --model intfloat/e5-large-v2   a larger encoder (its frozen index is built first and cached)

Conditions (labels.py): C1 all correct trajectories, C1-size-matched, C2 faithful only (weak positives = shown
passages), G1 newly acquired gold.  Evaluation = the E2 replay (Recall@3 / @10 on held-out search states, averaged
within a question; paired bootstrap over questions).  Trained weights are not kept (440 MB per run).

GPU memory: on Windows / WSL the NVIDIA driver lets a process overflow into shared system memory instead of failing,
and training then runs many times slower with no error (seen on the 8 GB laptop: 8.7 s per update instead of about 1).
So on CUDA the process is capped at ER_GPU_MEM_FRAC of the card (default 0.8) and the cache left by evaluation is
released before every run; the log prints seconds per update and the peak memory of each run.

Both files are rewritten after every condition, and a rerun with the same recipe keeps the conditions that are already
there (--no-resume recomputes everything).

  uv run python -m earned_retrieval.adapter.finetune --dataset musique --tower both --conds C1 C2 --seeds 0 1
Output: results/ours/xr/ft/<tag>/ft_<dataset>.json (+ per_question_<dataset>.npz)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..device import get_device
from ..eval.splits import dev_qids
from ..paths import DATA, INDEX, corpus_name
from ..retrieval.index import index_stem, load_corpus
from .labels import build_steps, load_trajs
from .train import METRICS, States, Steps, bootstrap, evaluate, mine_negatives, provenance

ROOT = Path(__file__).resolve().parents[3]
CONTRASTS = [("C1", "C2"), ("C1-size-matched", "C2"), ("C1", "G1"), ("C2", "G1")]


def cap_gpu_memory(device) -> float | None:
    """CUDA only: cap this process at ER_GPU_MEM_FRAC of the card, so that PyTorch frees its cache (or raises) instead of
    spilling into shared system memory.  Returns the fraction applied."""
    if device.type != "cuda":
        return None
    frac = float(os.environ.get("ER_GPU_MEM_FRAC", "0.8"))
    if 0 < frac < 1:
        torch.cuda.set_per_process_memory_fraction(frac)
        return frac
    return None


def release_gpu(device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()


class Encoder:
    """E5-style bi-encoder side: prefix, mean pooling over the attention mask, L2 normalisation."""

    def __init__(self, model_id: str, device, max_len: int):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device)
        self.device, self.max_len, self.amp = device, max_len, device.type == "cuda"

    def forward(self, texts: list[str], prefix: str) -> torch.Tensor:
        b = self.tok([prefix + t for t in texts], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            h = self.model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        return F.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1)).float(), dim=-1)

    @torch.no_grad()
    def encode(self, texts: list[str], prefix: str, batch: int = 256) -> torch.Tensor:
        self.model.eval()
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        out = torch.empty(len(texts), self.model.config.hidden_size)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            out[idx] = self.forward([texts[j] for j in idx], prefix).cpu()
        return out


def condition_steps(cond: str, st: Steps, n_traj: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """(step indices, positives matrix) of one condition."""
    tC, tF = st.C[st.traj], st.faithful[st.traj]
    if cond == "C1":
        return tC.nonzero().squeeze(1), st.shown
    if cond == "C2":
        return tF.nonzero().squeeze(1), st.shown
    if cond == "C1-size-matched":
        g = torch.Generator().manual_seed(seed)
        cidx = st.C.nonzero().squeeze(1).cpu()
        keep = torch.zeros(n_traj, dtype=torch.bool)
        keep[cidx[torch.randperm(len(cidx), generator=g)[:int(st.faithful.sum())]]] = True
        return keep.to(st.traj.device)[st.traj].nonzero().squeeze(1), st.shown
    if cond == "G1":
        return (st.new_gold >= 0).any(1).nonzero().squeeze(1), st.new_gold
    raise ValueError(cond)


def train_run(enc: Encoder, a, tower: str, steps: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor, texts_q: list[str],
              contents: list[str], P0: torch.Tensor, seed: int, batch: int) -> dict:
    """One fine-tuning run from the released checkpoint; returns the loss curve ends and the number of updates."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = enc.model
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    total = a.epochs * ((len(steps) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / total))
    scaler = torch.amp.GradScaler("cuda", enabled=enc.amp)
    steps_cpu, pos_cpu, neg_cpu = steps.cpu(), pos.cpu(), neg.cpu()
    losses, t0 = [], time.time()
    gc.collect()                                   # the previous run's optimizer state must be gone before this one allocates its own
    release_gpu(enc.device)
    if enc.amp:
        torch.cuda.reset_peak_memory_stats()
    for _ in range(a.epochs):
        perm = steps_cpu[torch.randperm(len(steps_cpu), generator=gen)]
        for b in range(0, len(perm), batch):
            idx = perm[b:b + batch]
            rows = []
            for i in idx.tolist():
                p = pos_cpu[i][pos_cpu[i] >= 0]
                rows.append([int(p[torch.randint(len(p), (1,), generator=gen)])] + neg_cpu[i][:a.group - 1].tolist())
            rows_t = torch.tensor(rows)                                            # [B, group]: positive first
            q = enc.forward([texts_q[i] for i in idx.tolist()], "query: ")
            if tower == "both":
                pe = enc.forward([contents[r] for r in rows_t.flatten().tolist()], "passage: ")
            else:
                pe = P0[rows_t.flatten()].to(q.device)
            logits = q @ pe.T / a.temp                                             # every passage in the batch is a candidate
            target = torch.arange(len(idx), device=q.device) * a.group
            loss = F.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach()))
            if len(losses) in (10, 50) or len(losses) % 200 == 0:
                rate = (time.time() - t0) / len(losses)
                if tower == "both":
                    print(f"[ft]   update {len(losses)}/{total}  loss {np.mean(losses[-10:]):.3f}  {rate:.2f} s/update", flush=True)
                if a.abort_slower_than and len(losses) >= 50 and rate > a.abort_slower_than:
                    raise RuntimeError(f"{rate:.1f} s per update, above --abort-slower-than {a.abort_slower_than}: the GPU is very likely "
                                       f"overflowing into system memory; lower --batch or ER_GPU_MEM_FRAC")
    info = {"loss_first": float(np.mean(losses[:10])), "loss_last": float(np.mean(losses[-10:])), "updates": len(losses),
            "secs_per_update": round((time.time() - t0) / max(1, len(losses)), 3)}
    if enc.amp:
        info["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    del opt, scaler
    release_gpu(enc.device)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="intfloat/e5-base-v2")
    ap.add_argument("--tower", default="both", choices=["both", "query"])
    ap.add_argument("--conds", nargs="+", default=["C1", "C1-size-matched", "C2", "G1"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--input", default="q", choices=["q", "Qq"], help="q = sub-query (as collected); Qq = Agentic-R's '<Q> [SEP] <q>'")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--frac-seed", type=int, default=0, help="which random subset --train-frac draws (0 = the one used so far)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--group", type=int, default=16, help="1 positive + (group - 1) sampled negatives per query")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--neg-depth", type=int, default=100)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first n fit trajectories and n test trajectories")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--abort-slower-than", type=float, default=0.0, help="stop if training runs slower than this many seconds per update (0 = never)")
    ap.add_argument("--no-resume", action="store_true", help="recompute conditions that an earlier run with the same recipe already wrote")
    a = ap.parse_args(argv)
    d, device, t_start = a.dataset, get_device(), time.time()
    mem_frac = cap_gpu_memory(device)
    slug = a.model.split("/")[-1]
    tag = a.tag or (f"{slug}_{a.tower}_{a.input}" + (f"_frac{a.train_frac:g}" if a.train_frac < 1 else "")
                    + (f"_sub{a.frac_seed}" if a.frac_seed else "") + ("_smoke" if a.limit else ""))
    out = ROOT / "results/ours/xr/ft" / tag
    out.mkdir(parents=True, exist_ok=True)
    agg = ROOT / "results/aggregated"
    train_trajs, test_trajs = load_trajs(agg / f"{d}_train_e5_subquery.jsonl.gz"), load_trajs(agg / f"{d}_test_e5_subquery.jsonl.gz")
    dev_ids = dev_qids(r["qid"] for r in train_trajs)
    fit = [r for r in train_trajs if r["qid"] not in dev_ids]
    if a.train_frac < 1.0:
        idx = sorted(random.Random(a.frac_seed).sample(range(len(fit)), max(1, int(round(a.train_frac * len(fit))))))
        fit = [fit[i] for i in idx]
    if a.limit:
        fit, test_trajs = fit[:a.limit], test_trajs[:a.limit]
    Tf, Sf = build_steps(fit, None, a.input, a.delta)
    Tt, St = build_steps(test_trajs, None, a.input, a.delta)

    cn = corpus_name(d)
    corpus = load_corpus(DATA / cn / "corpus.jsonl")
    pid2row = {c["id"]: i for i, c in enumerate(corpus)}
    contents = [c["contents"] for c in corpus]
    enc = Encoder(a.model, device, a.max_len)
    init_state = {k: v.detach().cpu().clone() for k, v in enc.model.state_dict().items()}     # kept off the GPU

    # ---- frozen index of the base model (the released index for e5-base-v2; built once and cached for any other model)
    if a.model == "intfloat/e5-base-v2":
        P0 = torch.from_numpy(np.load(INDEX / cn / (index_stem(cn, corpus, "e5") + ".npy"))).float()
    else:
        cache = ROOT / "results/ours/xr/ft" / f"index_{slug}_{cn}.npy"
        if cache.exists():
            P0 = torch.from_numpy(np.load(cache)).float()
        else:
            t0 = time.time()
            P0 = enc.encode(contents, "passage: ")
            np.save(cache, P0.numpy())
            print(f"[ft] built the frozen {slug} index over {len(contents)} passages in {time.time() - t0:.0f}s", flush=True)
    del corpus

    def queries(S: list[dict]) -> tuple[dict, torch.Tensor]:
        texts = sorted({s["x"] for s in S})
        return {t: i for i, t in enumerate(texts)}, enc.encode(texts, "query: ")

    def evaluate_now(P: torch.Tensor) -> dict:
        qrow, X = queries(St)
        rs = States(Tt, St, qrow, pid2row, device)
        ev = evaluate(rs, None, X.to(device), P.to(device))
        return {k: ev[k] for k in METRICS}, float((ev["top3"].sort(1).values == rs.logged.sort(1).values).all(1).float().mean())

    ident, same = evaluate_now(P0)
    qrow_f, X0 = queries(Sf)
    st = Steps(Tf, Sf, qrow_f, pid2row, device)
    neg = mine_negatives(X0.to(device), P0.to(device), st, a.group - 1, a.neg_depth, seed=0)
    texts_q = [s["x"] for s in Sf]
    res = {"dataset": d, "model": a.model, "tower": a.tower, "input": a.input, "provenance": provenance(device),
           "recipe": {"source": "Agentic-R, third_party/Agentic-R/tevatron/scripts/train_agentic-R.sh", "temperature": a.temp, "lr": a.lr,
                      "epochs": a.epochs, "batch": a.batch, "group": a.group, "max_len": a.max_len, "neg_depth": a.neg_depth,
                      "train_frac": a.train_frac, "seeds": a.seeds, **({"frac_seed": a.frac_seed} if a.frac_seed else {})},
           "identity": {**bootstrap(ident, n_boot=a.n_boot), "top3_equals_logged": same},
           "n": {"fit_trajectories": len(Tf), "fit_steps": st.n, "test_questions": len(ident["r3"]), "passages": len(contents)},
           "conditions": {}, "contrasts": {}}
    print(f"[ft] {d} {slug} tower={a.tower} input={a.input}: {len(Tf)} fit trajectories, {st.n} steps; frozen R@3 {ident['r3'].mean():.4f} "
          f"R@10 {ident['r10'].mean():.4f}; frozen top-3 == logged on {same:.1%} of test states", flush=True)

    pq = {"identity": ident}
    jf, nf = out / f"ft_{d}.json", out / f"per_question_{d}.npz"
    kept = {}
    if not a.no_resume and jf.exists() and nf.exists():                          # conditions an identical earlier run finished
        old, z = json.loads(jf.read_text(encoding="utf-8")), np.load(nf)
        if all(old.get(k) == res[k] for k in ("dataset", "model", "tower", "input", "recipe", "n")):
            kept = {c: v for c, v in old.get("conditions", {}).items() if all(f"{c}::{k}" in z.files for k in METRICS)}
            for c in kept:
                pq[c] = {k: z[f"{c}::{k}"] for k in METRICS}

    def save():
        np.savez_compressed(nf, **{f"{n}::{k}": v for n, p in pq.items() for k, v in p.items()})
        jf.write_text(json.dumps(res, indent=2), encoding="utf-8")

    if mem_frac:
        print(f"[ft] GPU memory capped at {mem_frac:.0%} of the card", flush=True)
    for cond in a.conds:
        if cond in kept:
            res["conditions"][cond] = kept[cond]
            print(f"[ft] {d} {cond:16s} kept from the earlier run (R@3 {kept[cond]['mean']['r3']:.4f})", flush=True)
            continue
        steps, pos = condition_steps(cond, st, len(Tf))
        runs, per_seed, t0 = [], [], time.time()
        for seed in a.seeds:
            batch = a.batch
            enc.model.load_state_dict(init_state)
            try:
                info = train_run(enc, a, a.tower, steps, pos, neg, texts_q, contents, P0, seed, batch)
            except torch.cuda.OutOfMemoryError:       # the batch is never shrunk silently: all conditions share one recipe
                raise SystemExit(f"[ft] batch {batch} does not fit the GPU under the memory cap ({cond}, seed {seed}); "
                                 f"rerun with --batch {batch // 2}")
            P = enc.encode(contents, "passage: ") if a.tower == "both" else P0
            ev, _ = evaluate_now(P)
            del P
            release_gpu(device)
            runs.append({"seed": seed, "batch": batch, **info, **{k: float(ev[k].mean()) for k in METRICS}})
            per_seed.append(ev)
        pq[cond] = {k: np.mean([p[k] for p in per_seed], axis=0) for k in METRICS}
        c = {"steps": int(len(steps)), "runs": runs, "mean": {k: float(np.mean([r[k] for r in runs])) for k in METRICS},
             "seed_std": {k: float(np.std([r[k] for r in runs])) for k in METRICS},
             "vs_identity": bootstrap(ident, pq[cond], a.n_boot), "secs": round(time.time() - t0, 1)}
        res["conditions"][cond] = c
        v = c["vs_identity"]["r3"]
        print(f"[ft] {d} {cond:16s} steps {len(steps):5d}  R@3 {c['mean']['r3']:.4f} (Δ {v['value']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]) "
              f"R@10 {c['mean']['r10']:.4f} cov {c['mean']['cov']:.4f}  {c['secs']}s"
              f"  {runs[-1]['secs_per_update']} s/update, peak {runs[-1].get('peak_gpu_gb', '-')} GB, batch {runs[-1]['batch']}", flush=True)
        save()
    for ca, cb in CONTRASTS:
        if ca in pq and cb in pq:
            res["contrasts"][f"{cb} - {ca}"] = bootstrap(pq[ca], pq[cb], a.n_boot)
    res["secs_total"] = round(time.time() - t_start, 1)
    save()
    print(json.dumps({k: {m: round(v[m]["value"], 4) for m in ("r3", "r10")} for k, v in res["contrasts"].items()}, indent=1))
    print(f"[ft] done in {res['secs_total']}s -> {out}", flush=True)
    return res


if __name__ == "__main__":
    main()
