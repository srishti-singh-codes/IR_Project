"""E2 -> Table 1(b): the RQ1 conditions (C1, C2, C3, C4, G1) and the RQ3 attention-weighted conditions for one
dataset, implemented from the vetted drafts in research/papers/rq_drafts/ (equation numbers refer to them).

  uv run python -m earned_retrieval.adapter.train --dataset hotpotqa            # full run
  uv run python -m earned_retrieval.adapter.train --dataset hotpotqa --smoke    # about a minute

Model      ẑ = normalize(z + U V z), U in R^{768x16} zero-init, V in R^{16x768} small random (RQ1 eq. 9-10).
Positives  P_it = Unique(D_it^shown) for the weak conditions (eq. 3); newly acquired gold for G1 (eq. 28).
Negatives  explicit set N_it only, no in-batch negatives (eq. 12-13).  Fixed sampling procedure: K passages drawn
           once, with a recorded seed, from the frozen-E5 top-M of x_it after removing the step's weak positives and
           every gold passage of the question.  C4 swaps up to V of them for E5-ranked, margin-eligible passages
           from the Lucky pool D_L, keeping |N_it| constant (eq. 22-27).
Loss       l_itp = -log( e^{s_p/T} / (e^{s_p/T} + sum_{n in N_it} e^{s_n/T}) ),  l_it = sum_p y_it(p) l_itp with
           y uniform (eq. 13) or attention / rank / shuffled mixtures (RQ3 eq. 11, 16, 21, 22);
           L = sum_i w_i (1/|T_i|) sum_t l_it / sum_i w_i  (eq. 14, 16, 18, 20; RQ3 eq. 19).
           Minibatches draw steps uniformly and scale each by omega_it = N w_i / (|T_i| sum_j w_j), whose mean is 1,
           so the minibatch loss is an unbiased estimate of L and C3's weights act exactly as written.
Controls   every condition shares the encoder, input template, adapter, contrastive temperature T, learning rate,
           batch size and update budget (RQ1 §3.3).  (T, lr, budget) are chosen once, on C1, by development
           Recall@3; alpha (C3), mu (C4) and the teacher temperature T_a (RQ3, at beta = 0.5) are chosen the same way.
           The 200 development questions never enter training.  Same seeds across matched conditions.
Evaluation fixed held-out search states (every logged test turn): annotated-evidence Recall@3 / Recall@10, averaged
           within a question and then across questions; trajectory coverage; paired bootstrap over questions.
Outputs    results/ours/e2/<dataset>/<input>/{<condition>_seed<k>.pt, per_question.npz}, results/ours/e2/e2_<dataset>.json,
           results/ours/e2/TABLE1b_<dataset>.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import platform
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from ..device import get_device
from ..eval.splits import dev_qids
from ..paths import DATA, INDEX, corpus_name
from ..retrieval.index import index_stem, load_corpus
from .labels import build_steps, fixed_permutation, load_attention, load_trajs, mix, reciprocal_rank, teacher
from .model import ResidualAdapter

ROOT = Path(__file__).resolve().parents[3]
METRICS = ("r3", "r10", "cov", "full")


# ----------------------------------------------------------------------------- caches and tensors
def encode_queries(texts: list[str], cache: Path, retriever: str) -> tuple[dict[str, int], np.ndarray]:
    """Encode each distinct text once with the frozen retriever (fp32); cached as texts + matrix."""
    texts = sorted(set(texts))
    known, mat = [], np.zeros((0, 0), dtype=np.float32)
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        known, mat = [str(t) for t in z["texts"]], z["emb"]
    row = {t: i for i, t in enumerate(known)}
    missing = [t for t in texts if t not in row]
    if missing:
        from ..retrieval.encoders import DenseEncoder
        t0 = time.time()
        enc = DenseEncoder(retriever, dtype="fp32", batch_size=256)
        new = np.asarray(enc.encode_queries(missing), dtype=np.float32)
        del enc
        mat = new if not known else np.concatenate([mat, new])
        known += missing
        row = {t: i for i, t in enumerate(known)}
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, texts=np.array(known, dtype=np.str_), emb=mat)
        print(f"[e2] encoded {len(missing)} queries in {time.time() - t0:.0f}s -> {cache.name}", flush=True)
    return row, mat


def pad(lists, width: int | None = None, fill=-1, dtype=torch.long) -> torch.Tensor:
    w = width or max(1, max((len(x) for x in lists), default=1))
    out = torch.full((len(lists), w), fill, dtype=dtype)
    for i, x in enumerate(lists):
        if len(x):
            out[i, :len(x)] = torch.tensor(list(x)[:w], dtype=dtype)
    return out


@torch.no_grad()
def topk_rows(q: torch.Tensor, P: torch.Tensor, k: int, chunk: int = 2048) -> torch.Tensor:
    return torch.cat([torch.topk(q[i:i + chunk] @ P.T, k, dim=-1).indices for i in range(0, len(q), chunk)])


def isin_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[N, A] bool: a[n, i] occurs in b[n, :] (padding -1 in b never matches a valid row id)."""
    return (a[:, :, None] == b[:, None, :]).any(-1)


class Steps:
    """Search steps as tensors on the device."""

    def __init__(self, T: list[dict], S: list[dict], qrow: dict, pid2row: dict, device):
        self.T, self.S, self.n = T, S, len(S)
        self.x = torch.tensor([qrow[s["x"]] for s in S], dtype=torch.long, device=device)
        self.traj = torch.tensor([s["traj"] for s in S], dtype=torch.long, device=device)
        self.shown = pad([[pid2row[d] for d in s["shown"]] for s in S]).to(device)
        self.gold = pad([[pid2row[d] for d in s["gold"]] for s in S]).to(device)
        self.new_gold = pad([[pid2row[d] for d in s["new_gold"]] for s in S], self.shown.shape[1]).to(device)
        self.has_att = torch.tensor([s["att"] is not None for s in S], dtype=torch.bool, device=device)
        self.C = torch.tensor([t["C"] for t in T], dtype=torch.bool, device=device)
        self.faithful = torch.tensor([t["faithful"] for t in T], dtype=torch.bool, device=device)
        self.lucky = torch.tensor([t["lucky"] for t in T], dtype=torch.bool, device=device)


class Inst:
    """A training condition: step rows, positives with their coefficients y (sum 1 per step), explicit negatives,
    and the per-step scale omega that realises the trajectory-level objective."""

    def __init__(self, st: Steps, sel: torch.Tensor, pos: torch.Tensor, y: torch.Tensor, neg: torch.Tensor,
                 traj_w: torch.Tensor | None = None):
        idx = sel.nonzero().squeeze(1)
        self.n = len(idx)
        self.x, self.pos, self.y, self.neg = st.x[idx], pos[idx], y[idx].detach(), neg[idx]
        tr = st.traj[idx]
        w = torch.ones(len(st.T), device=tr.device) if traj_w is None else traj_w.float()
        n_i = torch.zeros(len(st.T), device=tr.device).index_add_(0, tr, torch.ones(self.n, device=tr.device))
        W = w[n_i > 0].sum()
        self.omega = self.n * w[tr] / (n_i[tr] * W)
        self.n_traj = int((n_i > 0).sum())


def uniform_y(pos: torch.Tensor) -> torch.Tensor:
    v = (pos >= 0).float()
    return v / v.sum(1, keepdim=True).clamp(min=1)


@torch.no_grad()
def mine_negatives(X, P, st: Steps, K: int, M: int, seed: int) -> torch.Tensor:
    """K explicit negatives per step, drawn once from the frozen-E5 top-M of x_it, never a weak positive of the
    step and never a gold passage of the question."""
    if M <= 0:                                             # ablation: random corpus passages instead of top-M hard negatives
        g = torch.Generator().manual_seed(seed)
        top = torch.randint(0, P.shape[0], (st.n, K + 16), generator=g).to(X.device)
    else:
        top = topk_rows(X[st.x], P, M)
    bad = isin_rows(top, st.shown) | isin_rows(top, st.gold)
    key = torch.rand(top.shape, generator=torch.Generator().manual_seed(seed)).to(top.device)
    key[bad] = 2.0
    order = key.argsort(1)[:, :K]
    assert not bad.gather(1, order).any(), "fewer than K eligible negatives in the top-M"
    return top.gather(1, order)


@torch.no_grad()
def lucky_negatives(X, P, st: Steps, sel: torch.Tensor, neg: torch.Tensor, pool: torch.Tensor, mu: float, V: int):
    """C4 (RQ1 eq. 22-27): for each selected step replace up to V baseline negatives by the highest-E5-scoring
    passages of the Lucky pool that are not gold for the question, not weak positives, not already negatives, and
    at least mu below the step's best positive score.  Returns the new negative matrix and replacements per step."""
    out, counts = neg.clone(), torch.zeros(st.n, device=neg.device)
    K = neg.shape[1]
    for idx in sel.nonzero().squeeze(1).split(1024):
        z = X[st.x[idx]]
        s = z @ P[pool].T                                                          # [b, |D_L|]
        sp = torch.einsum("bd,bkd->bk", z, P[st.shown[idx].clamp(min=0)]).masked_fill(st.shown[idx] < 0, -1e4).max(1).values
        cand = pool[None, :].expand(len(idx), -1)
        bad = isin_rows(cand, st.shown[idx]) | isin_rows(cand, st.gold[idx]) | isin_rows(cand, neg[idx]) | (s > sp[:, None] - mu)
        val, j = s.masked_fill(bad, -1e4).topk(V, dim=1)
        ok = val > -1e3
        out[idx, K - V:] = torch.where(ok, pool[j], neg[idx, K - V:])
        counts[idx] = ok.sum(1).float()
    return out, counts


# ----------------------------------------------------------------------------- loss and training
def step_losses(adapter, X, P, inst: Inst, idx: torch.Tensor, T: float) -> torch.Tensor:
    """l_it = sum_p y_it(p) * -log( e^{s_p/T} / (e^{s_p/T} + sum_{n in N_it} e^{s_n/T}) ) for each step in idx."""
    z = adapter(X[inst.x[idx]])
    sp = torch.einsum("bd,bkd->bk", z, P[inst.pos[idx].clamp(min=0)]) / T
    sn = torch.einsum("bd,bkd->bk", z, P[inst.neg[idx]]) / T
    lp = torch.logaddexp(sp, torch.logsumexp(sn, dim=1, keepdim=True)) - sp     # l_itp >= 0
    return (inst.y[idx] * lp).sum(1)                                              # y = 0 on padded positives


def train(inst: Inst, X, P, seed: int, T: float, lr: float, steps: int, batch_size: int, rank: int,
          checkpoints: dict | None = None) -> tuple[ResidualAdapter, list[float]]:
    """`steps` AdamW updates on minibatches of uniformly drawn steps (reshuffled epochs).  `checkpoints` maps an
    update count to a callback(adapter), used only when the shared budget is being selected."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    adapter = ResidualAdapter(P.shape[1], rank).to(X.device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.0)
    losses, done = [], 0
    while done < steps:
        perm = torch.randperm(inst.n, generator=gen).to(X.device)
        for b in range(0, inst.n, batch_size):
            idx = perm[b:b + batch_size]
            loss = (inst.omega[idx] * step_losses(adapter, X, P, inst, idx, T)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            done += 1
            if checkpoints and done in checkpoints:
                checkpoints[done](adapter)
            if done == steps:
                break
    return adapter, [float(x) for x in torch.stack(losses)[[0, -1]]]


# ----------------------------------------------------------------------------- evaluation
class States:
    """Held-out search states: one row per logged turn, grouped by question."""

    def __init__(self, T: list[dict], S: list[dict], qrow: dict, pid2row: dict, device):
        self.qids = [t["qid"] for t in T]
        self.nq = len(T)
        self.x = torch.tensor([qrow[s["x"]] for s in S], dtype=torch.long, device=device)
        self.q = torch.tensor([s["traj"] for s in S], dtype=torch.long, device=device)
        self.gold = pad([[pid2row[d] for d in s["gold"]] for s in S]).to(device)
        self.n_gold = (self.gold >= 0).sum(1).float()
        self.logged = pad([[pid2row[d] for d in s["shown"]] for s in S], 3).to(device)
        self.n_states = torch.zeros(self.nq, device=device).index_add_(0, self.q, torch.ones(len(S), device=device))
        self.keep = (self.n_states > 0).cpu().numpy()
        qgold = pad([[pid2row[d] for d in t["gold"]] for t in T]).to(device)
        self.qgold, self.q_n_gold = qgold, (qgold >= 0).sum(1).float().clamp(min=1)


@torch.no_grad()
def evaluate(rs: States, adapter, X, P) -> dict:
    """Per-question numpy vectors: Recall@3 and Recall@10 averaged over the question's states, and coverage =
    share of the question's gold passages retrieved in the top-3 of at least one state."""
    z = X[rs.x] if adapter is None else adapter(X[rs.x])
    top = topk_rows(z, P, 10)
    out = {"top3": top[:, :3]}
    for k in (3, 10):
        hit = (isin_rows(rs.gold, top[:, :k]) & (rs.gold >= 0)).float().sum(1) / rs.n_gold
        out[f"r{k}"] = (torch.zeros(rs.nq, device=X.device).index_add_(0, rs.q, hit) / rs.n_states.clamp(min=1)).cpu().numpy()[rs.keep]
    hit3 = (isin_rows(rs.qgold[rs.q], top[:, :3]) & (rs.qgold[rs.q] >= 0)).float()
    seen = (torch.zeros(rs.nq, rs.qgold.shape[1], device=X.device).index_add_(0, rs.q, hit3) > 0).float()
    cov = (seen.sum(1) / rs.q_n_gold).cpu().numpy()[rs.keep]
    out["cov"], out["full"] = cov, (cov >= 1 - 1e-9).astype(np.float32)
    return out


def bootstrap(a: dict, b: dict | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Question-level bootstrap of the means of `a`, or of the paired differences b - a."""
    n = len(a["r3"])
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    out = {}
    for k in METRICS:
        v = a[k] if b is None else b[k] - a[k]
        d = v[idx].mean(1)
        out[k] = {"value": float(v.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def provenance(device) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = "unknown", False
    return {"machine": os.environ.get("ER_MACHINE") or socket.gethostname(), "platform": f"{platform.system()}-{platform.machine()}",
            "device": str(device), "engine": f"torch-{torch.__version__}", "commit": commit + ("+dirty" if dirty else ""),
            "chunk": None, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


# ----------------------------------------------------------------------------- unit checks (RQ3 §1.3.3)
def self_checks(X, P, st: Steps, neg: torch.Tensor, c2m: Inst, att_y: dict, T: float, rank: int) -> dict:
    res = {}
    ys = {"uniform": c2m.y, **att_y}
    res["weights_finite_nonneg_sum1"] = all(bool(torch.isfinite(y).all() and (y >= 0).all() and
                                                 torch.allclose(y.sum(1), torch.ones(len(y), device=y.device), atol=1e-5))
                                            for y in ys.values())
    res["equal_scores_uniform"] = teacher([0.3, 0.3, 0.3], 0.01) == [1 / 3] * 3 and mix(teacher([0.3, 0.3], 1.0), 1.0) == [0.5, 0.5]
    torch.manual_seed(0)
    ad = ResidualAdapter(P.shape[1], rank).to(X.device)
    torch.nn.init.normal_(ad.B.weight, std=0.02)                                  # away from the zero init, so every gradient is live
    idx = torch.arange(min(256, c2m.n), device=X.device)
    grads = []
    for y in (c2m.y, att_y["beta0"]):
        inst = Inst.__new__(Inst)
        inst.x, inst.pos, inst.neg, inst.y, inst.omega = c2m.x, c2m.pos, c2m.neg, y, c2m.omega
        ad.zero_grad()
        loss = (inst.omega[idx] * step_losses(ad, X, P, inst, idx, T)).mean()
        loss.backward()
        grads.append((loss.item(), torch.cat([p.grad.flatten() for p in ad.parameters()]).clone()))
    res["beta0_equals_c2_matched"] = abs(grads[0][0] - grads[1][0]) < 1e-6 and torch.allclose(grads[0][1], grads[1][1], atol=1e-7)
    res["positives_and_gold_not_in_negatives"] = not bool(isin_rows(neg, st.shown).any() or isin_rows(neg, st.gold).any())
    res["weights_detached_only_adapter_trains"] = not any(y.requires_grad for y in ys.values()) and \
        not X.requires_grad and not P.requires_grad and all(p.grad is not None for p in ad.parameters())
    assert all(res.values()), f"self-checks failed: {res}"
    return res


# ----------------------------------------------------------------------------- one input mode
def run_mode(a, mode: str, d: str, train_trajs, test_trajs, attention, pid2row, P, device, out: Path) -> dict:
    t_start = time.time()
    dev_ids = dev_qids(r["qid"] for r in train_trajs)
    fit_trajs = [r for r in train_trajs if r["qid"] not in dev_ids]
    if a.train_frac < 1.0:                                                        # data-size ablation: a seeded subset of the fit pool
        idx = sorted(random.Random(a.frac_seed).sample(range(len(fit_trajs)), max(1, int(round(a.train_frac * len(fit_trajs))))))
        fit_trajs = [fit_trajs[i] for i in idx]
    Tf, Sf = build_steps(fit_trajs, attention, mode, a.delta, a.layer, a.eta)
    Td, Sd = build_steps([r for r in train_trajs if r["qid"] in dev_ids], attention, mode, a.delta, a.layer, a.eta)
    Tt, St = build_steps(test_trajs, None, mode, a.delta)
    qrow, qemb = encode_queries([s["x"] for s in Sf + Sd + St], ROOT / "results/ours/e2" / f"qcache_{a.retriever}.npz", a.retriever)
    X = torch.from_numpy(qemb).float().to(device)
    st = Steps(Tf, Sf, qrow, pid2row, device)
    dev, test = States(Td, Sd, qrow, pid2row, device), States(Tt, St, qrow, pid2row, device)
    neg = mine_negatives(X, P, st, a.n_neg, a.neg_depth, seed=0)
    dev_r3 = lambda ad: float(evaluate(dev, ad, X, P)["r3"].mean())  # noqa: E731

    ident = evaluate(test, None, X, P)
    same = float((ident["top3"].sort(1).values == test.logged.sort(1).values).all(1).float().mean())
    res = {"input": mode, "identity": {**bootstrap(ident, n_boot=a.n_boot), "dev_r3": dev_r3(None), "top3_equals_logged": same},
           "n": {"fit_trajectories": len(Tf), "fit_steps": st.n, "dev_questions": dev.nq, "test_questions": int(test.keep.sum()),
                 "test_states": len(St), "correct": int(st.C.sum()), "faithful": int(st.faithful.sum()), "lucky": int(st.lucky.sum())},
           "conditions": {}, "contrasts": {}, "selection": {}}
    print(f"[e2] {d}/{mode} on {device}: {len(Tf)} fit trajectories ({int(st.C.sum())} correct, {int(st.faithful.sum())} faithful, "
          f"{int(st.lucky.sum())} lucky), {st.n} steps; identity R@3 {ident['r3'].mean():.4f} R@10 {ident['r10'].mean():.4f} "
          f"cov {ident['cov'].mean():.4f}; identity top-3 == logged on {same:.1%} of test states", flush=True)

    # ---- conditions (RQ1 §2.4-2.8)
    want = set(a.conds) if a.conds else None                                      # --conds: train only these (ablations)
    need_extra = want is None or bool(want & {"C3", "C4", "C2-matched", "R3-A-mixed", "R3-A-full", "R3-B", "R3-C"})
    tC, tF, tL = st.C[st.traj], st.faithful[st.traj], st.lucky[st.traj]
    U = uniform_y(st.shown)
    c1 = Inst(st, tC, st.shown, U, neg)
    c2 = Inst(st, tF, st.shown, U, neg)
    g = torch.Generator().manual_seed(0)                                          # size-matched C1: as many trajectories as C2
    cidx = st.C.nonzero().squeeze(1).cpu()
    keep = torch.zeros(len(Tf), dtype=torch.bool)
    keep[cidx[torch.randperm(len(cidx), generator=g)[:c2.n_traj]]] = True
    c1sm = Inst(st, keep.to(device)[st.traj], st.shown, U, neg)
    g1 = Inst(st, (st.new_gold >= 0).any(1), st.new_gold, uniform_y(st.new_gold), neg)
    res["n"].update({"C1_steps": c1.n, "C1_trajectories": c1.n_traj, "C2_steps": c2.n, "C2_trajectories": c2.n_traj,
                     "C1_size_matched_steps": c1sm.n, "G1_steps": g1.n, "G1_trajectories": g1.n_traj})

    # ---- shared (T, lr, update budget), chosen once on C1 by development Recall@3 (seed 0)
    per_epoch = math.ceil(c1.n / a.batch_size)
    grid = []
    for T, lr in itertools.product(a.taus, a.lrs):
        curve = {}
        train(c1, X, P, a.seeds[0], T, lr, per_epoch * a.max_epochs, a.batch_size, a.rank,
              {per_epoch * e: (lambda ad, e=e: curve.__setitem__(e, dev_r3(ad))) for e in range(1, a.max_epochs + 1)})
        e_best = max(curve, key=lambda e: (curve[e], -e))
        grid.append({"T": T, "lr": lr, "epochs": e_best, "dev_r3": curve[e_best], "curve": curve})
    pick = max(grid, key=lambda r: r["dev_r3"])
    T, lr, budget = pick["T"], pick["lr"], pick["epochs"] * per_epoch
    res["selection"]["shared"] = {"T": T, "lr": lr, "updates": budget, "C1_epochs": pick["epochs"], "dev_r3": pick["dev_r3"],
                                  "identity_dev_r3": res["identity"]["dev_r3"], "grid": grid}
    print(f"[e2] shared settings from C1 dev: T={T} lr={lr} updates={budget} ({pick['epochs']} C1 epochs), "
          f"dev R@3 {res['identity']['dev_r3']:.4f} -> {pick['dev_r3']:.4f}", flush=True)

    def fit(inst: Inst, seed: int):
        return train(inst, X, P, seed, T, lr, budget, a.batch_size, a.rank)

    def choose(label: str, options: dict):
        """Development selection of one extra hyper-parameter (seed 0, shared T / lr / budget)."""
        scores = {k: dev_r3(fit(v, a.seeds[0])[0]) for k, v in options.items()}
        best = max(scores, key=lambda k: scores[k])
        res["selection"][label] = {"chosen": best, "dev_r3": {str(k): v for k, v in scores.items()}}
        return best

    conds, extra, c3n, c4n = {"C1": c1, "C1-size-matched": c1sm, "C2": c2}, {}, "C3", "C4"
    if need_extra:
        c3 = {al: Inst(st, tC, st.shown, U, neg, torch.where(st.faithful, 1.0, al)) for al in a.alphas}
        pool = torch.unique(st.shown[tL][st.shown[tL] >= 0])
        c4, c4_n = {}, {}
        for mu in a.mus:
            n4, cnt = lucky_negatives(X, P, st, tF, neg, pool, mu, a.n_lucky)
            c4[mu], c4_n[mu] = Inst(st, tF, st.shown, U, n4), float(cnt[tF].mean())
        # ---- RQ3 conditions on the C2-matched pool (RQ3 §1.2.1, 1.2.5-1.2.7, 1.3.1)
        m_att = tF & st.has_att
        att = pad([s["att"] or [] for s in Sf], st.shown.shape[1], fill=0.0, dtype=torch.float)
        spreads = [max(s["att"]) - min(s["att"]) for s in Sd if s["att"] is not None and len(s["att"]) >= 2]
        delta_dev = float(np.median(spreads)) if spreads else 0.0
        assert delta_dev > 0, "development attention scale is zero: inspect the attention extraction"

        def weights(fn) -> torch.Tensor:
            return pad([fn(s) if s["att"] is not None else [1 / len(s["shown"])] * len(s["shown"]) for s in Sf],
                       st.shown.shape[1], fill=0.0, dtype=torch.float).to(device)
        y_att = {(Ta, b): weights(lambda s, Ta=Ta, b=b: mix(teacher(s["att"], Ta * delta_dev), b))
                 for Ta in a.ta_scales for b in (0.0, 0.5, 1.0)}
        c2m = Inst(st, m_att, st.shown, U, neg)
        res["n"].update({"lucky_pool_passages": len(pool), "C4_mean_replaced": c4_n, "C2_matched_steps": c2m.n,
                         "C2_matched_trajectories": c2m.n_traj, "C2_steps_without_attention": c2.n - c2m.n, "delta_dev": delta_dev})
        res["self_checks"] = self_checks(X, P, st, neg, c2m, {"beta0": y_att[(a.ta_scales[0], 0.0)][m_att],
                                         **{f"Ta{k[0]}_b{k[1]}": v[m_att] for k, v in y_att.items()}}, T, a.rank)
        al = choose("C3_alpha", c3)
        mu = choose("C4_mu", c4)
        ta = choose("RQ3_Ta_scale", {s: Inst(st, m_att, st.shown, y_att[(s, 0.5)], neg) for s in a.ta_scales})
        y_mixed, y_full = y_att[(ta, 0.5)], y_att[(ta, 1.0)]
        y_rank = weights(lambda s: mix(reciprocal_rank(len(s["shown"])), 0.5))
        y_shuf = weights(lambda s: fixed_permutation(mix(teacher(s["att"], ta * delta_dev), 0.5), s["qid"], s["t"], seed=0))
        ent = lambda y: float(-(y[m_att].clamp(min=1e-12).log() * y[m_att]).sum(1).mean())  # noqa: E731
        res["teacher"] = {name: {"entropy": ent(y), "max_weight": float(y[m_att].max(1).values.mean())}
                          for name, y in (("uniform", U), ("R3-A-mixed", y_mixed), ("R3-A-full", y_full), ("R3-B", y_rank))}
        c3n, c4n = f"C3(alpha={al})", f"C4(mu={mu})"
        conds.update({c3n: c3[al], c4n: c4[mu]})
        extra = {"C2-matched": c2m, "R3-A-mixed": Inst(st, m_att, st.shown, y_mixed, neg), "R3-A-full": Inst(st, m_att, st.shown, y_full, neg),
                 "R3-B": Inst(st, m_att, st.shown, y_rank, neg), "R3-C": Inst(st, m_att, st.shown, y_shuf, neg)}
    conds["G1"] = g1
    conds.update(extra)
    if a.smoke:
        conds = {k: conds[k] for k in ("C1", "C2", "C2-matched", "R3-A-mixed")}
    if want is not None:
        conds = {k: v for k, v in conds.items() if k.split("(")[0] in want}

    # ---- train every condition with the same seeds, evaluate on the held-out states
    pq = {"identity": {k: ident[k] for k in METRICS}}
    for name, inst in conds.items():
        t0, runs, per_seed = time.time(), [], []
        for seed in a.seeds:
            ad, (l0, l1) = fit(inst, seed)
            ev = evaluate(test, ad, X, P)
            if not a.no_save:
                torch.save({k: v.cpu() for k, v in ad.state_dict().items()}, out / f"{name}_seed{seed}.pt")
            runs.append({"seed": seed, "loss_first": l0, "loss_last": l1, "dev_r3": dev_r3(ad), **{k: float(ev[k].mean()) for k in METRICS}})
            per_seed.append({k: ev[k] for k in METRICS})
        pq[name] = {k: np.mean([p[k] for p in per_seed], axis=0) for k in METRICS}
        res["conditions"][name] = {"steps": inst.n, "trajectories": inst.n_traj, "runs": runs,
                                   "mean": {k: float(np.mean([r[k] for r in runs])) for k in METRICS},
                                   "seed_std": {k: float(np.std([r[k] for r in runs])) for k in METRICS},
                                   "vs_identity": bootstrap(pq["identity"], pq[name], a.n_boot), "secs": round(time.time() - t0, 1)}
        c = res["conditions"][name]
        print(f"[e2] {d}/{mode} {name:18s} steps {inst.n:5d} traj {inst.n_traj:4d}  R@3 {c['mean']['r3']:.4f} "
              f"(Δ {c['vs_identity']['r3']['value']:+.4f} [{c['vs_identity']['r3']['ci95'][0]:+.4f}, {c['vs_identity']['r3']['ci95'][1]:+.4f}]) "
              f"R@10 {c['mean']['r10']:.4f} cov {c['mean']['cov']:.4f}  {c['secs']}s", flush=True)

    for ca, cb in [("C1", "C2"), ("C1-size-matched", "C2"), ("C1", c3n), ("C2", c3n), ("C2", c4n), ("C1", "G1"), ("C2", "G1"),
                   (c3n, "G1"), (c4n, "G1"), ("C2-matched", "R3-A-mixed"), ("C2-matched", "R3-A-full"), ("C2-matched", "R3-B"),
                   ("C2-matched", "R3-C"), ("R3-B", "R3-A-mixed"), ("R3-C", "R3-A-mixed"), ("C2", "C2-matched")]:
        if ca in pq and cb in pq:
            res["contrasts"][f"{cb} - {ca}"] = bootstrap(pq[ca], pq[cb], a.n_boot)
    np.savez_compressed(out / "per_question.npz", qids=np.array(test.qids)[test.keep],
                        **{f"{n}::{k}": v for n, p in pq.items() for k, v in p.items()})
    res["secs"] = round(time.time() - t_start, 1)
    return res


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--retriever", default="e5")
    ap.add_argument("--inputs", nargs="+", default=["Qq", "q"], help="Qq = Format(Q, q) of the drafts; q = sub-query only (as collected)")
    ap.add_argument("--layer", default="24", help="attention depth selected in E1")
    ap.add_argument("--eta", type=float, default=1.0, help="1 = attention density, selected in E1")
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--n-neg", type=int, default=16, help="K explicit negatives per step")
    ap.add_argument("--neg-depth", type=int, default=100, help="M: negatives are drawn from the frozen-E5 top-M")
    ap.add_argument("--n-lucky", type=int, default=4, help="V: at most this many negatives are replaced in C4")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--mus", type=float, nargs="+", default=[0.0, 0.02, 0.05])
    ap.add_argument("--ta-scales", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1])
    ap.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    ap.add_argument("--max-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--conds", nargs="*", default=None, help="train only these conditions (name before any parenthesis), e.g. C1 C2 G1")
    ap.add_argument("--train-frac", type=float, default=1.0, help="share of the fit trajectories to use (seeded subset)")
    ap.add_argument("--frac-seed", type=int, default=0, help="which random subset --train-frac draws (0 = the one used so far)")
    ap.add_argument("--attention", default=None, help="attention jsonl(.gz) to use instead of the E1 file (e.g. head-selected scores)")
    ap.add_argument("--out-root", default=None, help="output folder (default results/ours/e2)")
    ap.add_argument("--no-save", action="store_true", help="do not keep the trained adapters (ablation sweeps)")
    a = ap.parse_args(argv)
    d, device = a.dataset, get_device()
    if a.smoke:
        a.inputs, a.seeds, a.taus, a.lrs, a.max_epochs, a.n_boot = a.inputs[:1], [0], [0.02], [1e-3], 2, 200
        a.alphas, a.mus, a.ta_scales = a.alphas[:1], a.mus[:1], a.ta_scales[:1]
    agg = ROOT / "results" / "aggregated"
    train_path, test_path = agg / f"{d}_train_{a.retriever}_subquery.jsonl.gz", agg / f"{d}_test_{a.retriever}_subquery.jsonl.gz"
    attn_path = Path(a.attention) if a.attention else ROOT / "results/ours/attention" / f"{d}_train_{a.retriever}.attn.jsonl"
    if not attn_path.is_absolute():
        attn_path = ROOT / attn_path
    if not attn_path.exists():
        attn_path = Path(str(attn_path) + ".gz")
    root = (ROOT / a.out_root) if a.out_root else ROOT / "results/ours" / ("e2_smoke" if a.smoke else "e2")
    cn = corpus_name(d)
    corpus = load_corpus(DATA / cn / "corpus.jsonl")
    emb_path = INDEX / cn / (index_stem(cn, corpus, a.retriever) + ".npy")
    pid2row = {c["id"]: i for i, c in enumerate(corpus)}
    del corpus
    pemb = np.load(emb_path)
    assert pemb.shape[0] == len(pid2row), f"{emb_path}: {pemb.shape[0]} rows != {len(pid2row)} passages"
    P = torch.from_numpy(pemb).float().to(device)
    train_trajs, test_trajs = load_trajs(train_path), load_trajs(test_path)
    assert not ({r["qid"] for r in test_trajs} & {r["qid"] for r in train_trajs}), "train/test question overlap"
    attention = load_attention(attn_path)
    result = {"dataset": d, "retriever": a.retriever, "provenance": provenance(device),
              "inputs": {"train": str(train_path.relative_to(ROOT)), "test": str(test_path.relative_to(ROOT)),
                         "attention": str(attn_path.relative_to(ROOT)), "index": emb_path.name},
              "protocol": {k: v for k, v in vars(a).items() if k not in ("dataset", "smoke")}, "corpus": cn, "modes": {}}
    for mode in a.inputs:
        out = root / d / mode
        out.mkdir(parents=True, exist_ok=True)
        result["modes"][mode] = run_mode(a, mode, d, train_trajs, test_trajs, attention, pid2row, P, device, out)
        (root / f"e2_{d}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (root / f"TABLE1b_{d}.md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))
    print(f"[e2] done -> {root}", flush=True)
    return result


def markdown(res: dict) -> str:
    f = lambda x: f"{x['value']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"  # noqa: E731
    p = res["provenance"]
    L = [f"### Table 1b — {res['dataset']} ({p['machine']}, {p['device']}, {p['engine']}, commit {p['commit']})", ""]
    for mode, m in res["modes"].items():
        i, s, n = m["identity"], m["selection"], m["n"]
        L += [f"**Retrieval input `{mode}`.** {n['test_questions']} test questions, {n['test_states']} held-out states; identity top-3 equals the "
              f"logged top-3 on {i['top3_equals_logged']:.1%} of states. Shared settings from C1 development Recall@3: T = {s['shared']['T']}, "
              f"lr = {s['shared']['lr']}, {s['shared']['updates']} updates. Δ = paired bootstrap vs identity over questions (95 %); three seeds.", "",
              "| condition | steps | trajectories | R@3 | Δ R@3 | R@10 | Δ R@10 | coverage | Δ coverage | full | seed sd R@3 |", "|---|---|---|---|---|---|---|---|---|---|---|",
              f"| identity (frozen E5) | 0 | 0 | {i['r3']['value']:.3f} | — | {i['r10']['value']:.3f} | — | {i['cov']['value']:.3f} | — | {i['full']['value']:.3f} | — |"]
        for name, c in m["conditions"].items():
            v, mm = c["vs_identity"], c["mean"]
            L.append(f"| {name} | {c['steps']} | {c['trajectories']} | {mm['r3']:.3f} | {f(v['r3'])} | {mm['r10']:.3f} | {f(v['r10'])} | "
                     f"{mm['cov']:.3f} | {f(v['cov'])} | {mm['full']:.3f} | {c['seed_std']['r3']:.4f} |")
        L += ["", "| contrast (b − a) | Δ R@3 | Δ R@10 | Δ coverage |", "|---|---|---|---|"]
        L += [f"| {k} | {f(v['r3'])} | {f(v['r10'])} | {f(v['cov'])} |" for k, v in m["contrasts"].items()]
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
