"""Collect results/**/*.metrics.json into results/summary.md (Table 1 layout)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
rows = []
for p in sorted(root.rglob("*.metrics.json")):
    m = json.loads(p.read_text())
    rows.append((p.relative_to(root).with_suffix("").with_suffix("").as_posix(), m))
lines = ["| run | n | EM | F1 | Rec. | Uns.↓ | turns | lucky/correct |", "|---|---|---|---|---|---|---|---|"]
for name, m in rows:
    if m.get("n", 0) == 0:
        continue
    lines.append(f"| {name} | {m['n']} | {m['EM']:.3f} | {m['F1']:.3f} | {m['Rec']:.3f} | {m['Uns']:.3f} | "
                 f"{m['turns']:.2f} | {m['lucky_share_of_correct']:.3f} |")
(root / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
