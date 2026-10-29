"""Collect results/**/*.metrics.json into results/summary.md (agent rows + retrieval-only rows)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
agent, retr = [], []
for p in sorted(root.rglob("*.metrics.json")):
    m = json.loads(p.read_text(encoding="utf-8"))
    name = p.relative_to(root).as_posix().replace(".metrics.json", "")
    if "EM" in m and m.get("n", 0):
        agent.append(f"| {name} | {m['n']} | {m['EM']:.3f} | {m['F1']:.3f} | {m['Rec']:.3f} | {m['Uns']:.3f} | "
                     f"{m['turns']:.2f} | {m['lucky_share_of_correct']:.3f} |")
    elif "recall@3" in m:
        retr.append(f"| {m['retriever']} | {m['dataset']} | {m['n']} | {m['recall@1']:.3f} | {m['recall@3']:.3f} | "
                    f"{m.get('recall@5', float('nan')):.3f} | {m.get('recall@10', float('nan')):.3f} | {m['all_gold@3']:.3f} |")
out = ["## Agent rollouts (Table 1a layout)", "", "| run | n | EM | F1 | Rec. | Uns.↓ | turns | lucky/correct |",
       "|---|---|---|---|---|---|---|---|", *agent, "",
       "## Retrieval-only (raw question as query)", "",
       "| retriever | dataset | n | R@1 | R@3 | R@5 | R@10 | all-gold@3 |", "|---|---|---|---|---|---|---|---|", *retr]
(root / "summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
