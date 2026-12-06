"""Charts for the extended-research report, poster page and slides, all read from the result files.

    uv run --with matplotlib python extended_research/scripts/make_figs.py     # writes extended_research/figs/*.pdf and *.png

Re-run after `collect.py` / `breakdown.py` whenever new results were pulled; a chart whose inputs are missing is skipped.
Same palette as report/final/make_poster_figs.py.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from earned_retrieval.eval.metrics import label_trajectory  # noqa: E402

XR = ROOT / "results/ours/xr"
OUT = ROOT / "extended_research/figs"
OUT.mkdir(exist_ok=True)
NAME = {"hotpotqa": "HotpotQA", "musique": "MuSiQue", "twowiki": "2Wiki"}
NAVY, TEAL, RUST, SAND, GREY, LIGHT = "#14213D", "#1F6F8B", "#C8553D", "#F0B67F", "#8A93A3", "#D9DDE5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "xtick.color": NAVY, "ytick.color": NAVY, "text.color": NAVY, "axes.labelcolor": NAVY})


def J(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"[figs] {name}")


def boot(v: np.ndarray, n_boot: int = 2000):
    b = v[np.random.default_rng(0).integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def whisker(ax, y, c, color, marker="o", size=9, label=None):
    """c = (value, low, high) in points"""
    ax.plot([c[1], c[2]], [y, y], color=color, lw=2.6, solid_capstyle="round", zorder=2)
    ax.plot([c[0]], [y], marker, color=color, ms=size, mec="white", mew=1.2, zorder=3, label=label)


# ---------------------------------------------------------------- 1. live demotion: evidence up, answers not
def live(d: str, run: str) -> dict | None:
    f = ROOT / f"results/aggregated/{d}_test_{run}.jsonl.gz"
    if not f.exists():
        return None
    out = {}
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                lab = label_trajectory(r, 1.0)
                out[r["qid"]] = (lab["em"], float(lab["recall_traj"] >= 1.0))
    return out


cells = [("hotpotqa", "e5_subquery_laptop", "e5_subquery_norepeat", "HotpotQA, sub-query"),
         ("hotpotqa", "e5_Qq", "e5_Qq_norepeat", "HotpotQA, question + sub-query"),
         ("musique", "e5_subquery_laptop", "e5_subquery_norepeat", "MuSiQue, sub-query"),
         ("musique", "e5_Qq", "e5_Qq_norepeat", "MuSiQue, question + sub-query")]
rows = []
for d, a, b, lab in cells:
    A, B = live(d, a), live(d, b)
    if A and B:
        q = sorted(set(A) & set(B))
        rows.append((lab, [tuple(100 * x for x in boot(np.array([B[k][i] - A[k][i] for k in q]))) for i in (0, 1)]))
if rows:
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    for i, (lab, (em, full)) in enumerate(rows):
        y = len(rows) - 1 - i
        whisker(ax, y + 0.16, full, TEAL, label="all gold passages retrieved" if i == 0 else None)
        whisker(ax, y - 0.16, em, RUST, marker="s", label="exact match (EM)" if i == 0 else None)
        ax.text(full[2] + 0.25, y + 0.16, f"{full[0]:+.1f}", va="center", fontsize=11.5, color=TEAL)
        ax.text(em[1] - 0.25, y - 0.16, f"{em[0]:+.1f}", va="center", ha="right", fontsize=11.5, color=RUST)
    ax.axvline(0, color=GREY, lw=1.2, zorder=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xlim(-7.2, 10)
    ax.set_xlabel("change with read-passage demotion (points, 95 % interval over 2,000 questions)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.42, 1.2), ncol=2, fontsize=12)
    save(fig, "demotion")

# ---------------------------------------------------------------- 2. full fine-tuning: gold moves the retriever, the filter does not
FT = [("hotpotqa", "e5-base-v2", "HotpotQA\nE5-base"), ("musique", "e5-base-v2", "MuSiQue\nE5-base"), ("twowiki", "e5-base-v2", "2Wiki\nE5-base"),
      ("hotpotqa", "e5-large-v2", "HotpotQA\ne5-large"), ("musique", "e5-large-v2", "MuSiQue\ne5-large")]
CONDS = [("C1", "C1: correct answer", NAVY, "o"), ("C1-size-matched", "C1, size-matched", GREY, "D"), ("C2", "C2: correct and all gold found", TEAL, "s"),
         ("G1", "G1: gold passages", RUST, "^")]
panels = [(lab, J(XR / "ft" / f"{enc}_query_q" / f"ft_{d}.json")) for d, enc, lab in FT]
panels = [(lab, r) for lab, r in panels if r and all(c in r["conditions"] for c, *_ in CONDS)]
if panels:
    fig, ax = plt.subplots(figsize=(8.6, 0.72 * len(panels) + 1.3))
    for i, (lab, r) in enumerate(panels):
        y0 = len(panels) - 1 - i
        for k, (c, clab, col, mk) in enumerate(CONDS):
            v = r["conditions"][c]["vs_identity"]["r3"]
            whisker(ax, y0 + 0.27 - 0.18 * k, (100 * v["value"], 100 * v["ci95"][0], 100 * v["ci95"][1]), col, marker=mk, size=8, label=clab if i == 0 else None)
    ax.axvline(0, color=GREY, lw=1.2, zorder=1)
    ax.set_yticks(range(len(panels))); ax.set_yticklabels([p[0] for p in panels][::-1])
    ax.set_ylim(-0.6, len(panels) - 0.4)
    ax.set_xlabel("Recall@3 after fine-tuning, against the frozen retriever (points)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.0 + 0.9 / (0.72 * len(panels) + 1.3)), ncol=2, fontsize=11.5)
    save(fig, "finetune")

# ---------------------------------------------------------------- 3. small data: the sign of C2 - C1 follows the subset draw
srows = []
for f in ("0.1", "0.25"):
    for method, lab in (("adapter", "adapter"), ("fine-tuning", "fine-tuning")):
        vals = []
        for k in range(5):
            sub = f"_sub{k}" if k else ""
            if method == "adapter":
                r = J(XR / "e2" / f"frac{f}{sub}" / "e2_musique.json")
                con = r["modes"]["q"]["contrasts"] if r else None
            else:
                r = J(XR / "ft" / f"e5-base-v2_query_q_frac{f}{sub}" / "ft_musique.json")
                con = r["contrasts"] if r else None
            c = (con or {}).get("C2 - C1")
            if c:
                c = c.get("r3", c)
                vals.append((100 * c["value"], 100 * c["ci95"][0], 100 * c["ci95"][1]))
        if len(vals) >= 2:
            srows.append((f"{float(f):.0%} of the data\n{lab}", vals))
if srows:
    fig, ax = plt.subplots(figsize=(8.6, 0.95 * len(srows) + 1.1))
    for i, (lab, vals) in enumerate(srows):
        y0 = len(srows) - 1 - i
        for k, v in enumerate(vals):
            whisker(ax, y0 + 0.3 - 0.15 * k, v, RUST if k == 0 else NAVY, size=7.5,
                    label=("the subset first used" if k == 0 else "four other random subsets") if i == 0 and k < 2 else None)
        ax.plot([np.mean([v[0] for v in vals])], [y0 - 0.42], "|", color=TEAL, ms=16, mew=3)
    ax.plot([], [], "|", color=TEAL, ms=12, mew=3, label="mean of the five")
    ax.axvline(0, color=GREY, lw=1.2, zorder=1)
    ax.set_yticks(range(len(srows))); ax.set_yticklabels([r[0] for r in srows][::-1])
    ax.set_ylim(-0.7, len(srows) - 0.4)
    ax.set_xlabel("MuSiQue: C2 − C1 in Recall@3 (points, interval over test questions)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.0 + 0.19), ncol=3, fontsize=11.5)
    save(fig, "subsets")

# ---------------------------------------------------------------- 4. retriever inputs on three datasets
e3 = {"hotpotqa": J(ROOT / "results/ours/e3/e3_hotpotqa.json"), "musique": J(ROOT / "results/ours/e3/e3_musique.json"),
      "twowiki": J(XR / "e3_twowiki" / "e3_twowiki.json")}
e3 = {d: r for d, r in e3.items() if r}
INPUTS = [("B0", "sub-query only", NAVY), ("B1", "question + sub-query", SAND), ("B2", "+ latest reasoning", GREY), ("B6", "+ attention-selected history", TEAL)]
if e3:
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    w = 0.2
    for j, (b, lab, col) in enumerate(INPUTS):
        xs, vs = [], []
        for i, d in enumerate(e3):
            c = e3[d]["conditions"].get(b)
            if c:
                xs.append(i + (j - 1.5) * w); vs.append(100 * c["ngr3"]["value"])
        ax.bar(xs, vs, w * 0.92, color=col, label=lab)
        for x, v in zip(xs, vs):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=10.5, color=NAVY)
    ax.set_xticks(range(len(e3))); ax.set_xticklabels([NAME[d] for d in e3], fontsize=13.5)
    ax.set_ylabel("NewGoldRecall@3 (%)"); ax.set_ylim(0, 92)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.27), fontsize=11.5)
    save(fig, "inputs")

# ---------------------------------------------------------------- 5. the question helps at the first search and costs later
bd = J(ROOT / "extended_research/results/breakdown.json")
if bd:
    ds = [d for d in ("hotpotqa", "musique", "twowiki") if "inputs_replay_ngr3" in bd.get(d, {})]
    turns = ["turn 1", "turn 2", "turn 3+"]
    fig, axes = plt.subplots(1, len(ds), figsize=(8.6, 3.1), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), ds):
        t = bd[d]["inputs_replay_ngr3"]
        for key, col, mk, lab, off in (("B1 − B0", RUST, "s", "as logged", -0.09), ("B1+D − B0+D", TEAL, "o", "with demotion", 0.09)):
            if key not in t:
                continue
            for i, tn in enumerate(turns):
                c = t[key][tn]
                v, lo, hi = 100 * c["value"], 100 * c["ci95"][0], 100 * c["ci95"][1]
                ax.plot([i + off, i + off], [lo, hi], color=col, lw=2.6, solid_capstyle="round")
                ax.plot([i + off], [v], mk, color=col, ms=8.5, mec="white", mew=1.2, label=lab if i == 0 else None)
        ax.axhline(0, color=GREY, lw=1.2, zorder=1)
        ax.set_xticks(range(3)); ax.set_xticklabels(["1st", "2nd", "3rd+"]); ax.set_xlim(-0.45, 2.45)
        ax.set_title(NAME[d], fontsize=13.5, color=NAVY); ax.set_xlabel("search")
    np.atleast_1d(axes)[0].set_ylabel("question + sub-query\nminus sub-query (points)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=11, loc="lower left")
    save(fig, "turns")

# ---------------------------------------------------------------- 6. RQ3 with ten seeds: each dataset with the attention variant its development questions chose
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
OWN = (("twowiki", "e2_seeds10_all0"), ("hotpotqa", "e2_seeds10_L24"), ("musique", "e2_seeds10_L24"))
R3 = (("R3-C", "shuffled attention", GREY), ("R3-B", "rank weights", SAND), ("R3-A-mixed", "half attention", TEAL), ("R3-A-full", "attention only", NAVY))
s10 = [(d, J(XR / sub / f"e2_{d}.json")) for d, sub in OWN]
s10 = [(d, r["modes"]["q"]["conditions"]) for d, r in s10 if r]
if s10:
    fig, axes = plt.subplots(1, len(s10), figsize=(9.6, 3.0), sharey=True, sharex=True)
    for ax, (d, c) in zip(np.atleast_1d(axes), s10):
        b0 = {r["seed"]: r["r3"] for r in c["C2-matched"]["runs"]}
        for y, (k, lab, col) in enumerate(R3[::-1]):
            df = np.array([100 * (r["r3"] - b0[r["seed"]]) for r in c[k]["runs"] if r["seed"] in b0])
            half = T95.get(len(df), 1.96) * df.std(ddof=1) / np.sqrt(len(df))
            ax.plot(df, np.full(len(df), y) + np.linspace(-0.16, 0.16, len(df)), "o", color=col, ms=4.2, alpha=0.45, mew=0, zorder=2)
            ax.plot([df.mean() - half, df.mean() + half], [y, y], color=col, lw=2.8, solid_capstyle="round", zorder=3)
            ax.plot([df.mean()], [y], "D", color=col, ms=8, mec="white", mew=1.2, zorder=4)
        ax.axvline(0, color=GREY, lw=1.2, zorder=1)
        ax.set_title(NAME[d], fontsize=13.5, color=NAVY)
        ax.set_yticks(range(len(R3))); ax.set_yticklabels([lab for _, lab, _ in R3[::-1]]); ax.set_ylim(-0.6, len(R3) - 0.4)
    fig.supxlabel("Recall@3 against uniform weights (points); dots = seeds, bar = 95 % over seeds", fontsize=12.5, y=-0.08)
    save(fig, "seeds10")

# ---------------------------------------------------------------- 7. selected heads: a sharper signal than the layer average and than retriever rank
hs = [(d, J(ROOT / f"results/ours/attention/e1_heads_{d}_e5.json")) for d in ("hotpotqa", "musique")]
hs = [(d, r["eval"]) for d, r in hs if r]
if hs:
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    series = (("layer24", "layer-24 average (report)", GREY), ("rank", "retriever rank", SAND), ("heads", "selected heads", TEAL), ("rank+heads", "rank + selected heads", NAVY))
    w = 0.2
    for j, (k, lab, col) in enumerate(series):
        xs = np.arange(len(hs)) + (j - 1.5) * w
        vs = [e[k]["value"] for _, e in hs]
        ax.bar(xs, vs, w * 0.92, color=col, label=lab)
        for x, (_, e) in zip(xs, hs):
            ax.plot([x, x], e[k]["ci95"], color="white" if col == NAVY else NAVY, lw=1.4)
            ax.text(x, e[k]["ci95"][1] + 0.008, f"{e[k]['value']:.2f}", ha="center", fontsize=10.5, color=NAVY)
    ax.axhline(0.5, color=GREY, lw=1, ls=":")
    ax.set_xticks(range(len(hs))); ax.set_xticklabels([NAME[d] for d, _ in hs], fontsize=13.5)
    ax.set_ylabel("gold above non-gold\nwithin a step (AUC)"); ax.set_ylim(0.45, 1.0)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.3), fontsize=11)
    save(fig, "heads")
