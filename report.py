"""Turn results/base.json + tuned.json into results/RESULTS.md.

Run after both eval passes:  python report.py
"""
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
b = json.load(open(os.path.join(R, "base.json"), encoding="utf-8"))
t = json.load(open(os.path.join(R, "tuned.json"), encoding="utf-8"))


def exact(x):
    return bool(x["pred"]) and x["pred"].get("from") == x["gold"]["from"] and x["pred"].get("to") == x["gold"]["to"]


def frm(x):
    return bool(x["pred"]) and x["pred"].get("from") == x["gold"]["from"]


def to(x):
    return bool(x["pred"]) and x["pred"].get("to") == x["gold"]["to"]


def stats(rs):
    n = len(rs) or 1
    return (
        len(rs),
        sum(bool(x["pred"]) for x in rs) / n,
        sum(exact(x) for x in rs) / n,
        sum(frm(x) for x in rs) / n,
        sum(to(x) for x in rs) / n,
    )


L = [
    "# Results — held-out test set (never trained on)\n",
    "Same 0.5B model before and after LoRA fine-tuning.\n",
    "| Group | N | Valid JSON | Exact match | From correct | To correct |",
    "|---|---|---|---|---|---|",
]
groups = defaultdict(list)
for i, x in enumerate(b):
    groups[x["kind"]].append(i)
    groups["ALL"].append(i)
for g in ["ALL"] + [k for k in groups if k != "ALL"]:
    ix = groups[g]
    sb, st = stats([b[i] for i in ix]), stats([t[i] for i in ix])
    L.append(
        f"| {g} | {sb[0]} | {sb[1]:.0%} → {st[1]:.0%} | {sb[2]:.0%} → {st[2]:.0%} "
        f"| {sb[3]:.0%} → {st[3]:.0%} | {sb[4]:.0%} → {st[4]:.0%} |"
    )

L.append("\n## Answers fine-tuning fixed\n")
fixed = [i for i in range(len(b)) if not exact(b[i]) and exact(t[i])][:8]
if not fixed:
    L.append("_None — inspect the failures below._")
for i in fixed:
    L.append(
        f"- Query: `{b[i]['query']}`\n"
        f"  - Base: `{b[i]['raw'][:120]}`\n"
        f"  - Tuned: `{t[i]['raw']}`"
    )

L.append("\n## What still fails\n")
still = [i for i in range(len(t)) if not exact(t[i])][:10]
if not still:
    L.append("_Nothing on this test set._")
for i in still:
    L.append(
        f"- Query: `{t[i]['query']}`\n"
        f"  - Expected: `{json.dumps(t[i]['gold'], ensure_ascii=False)}`\n"
        f"  - Got: `{t[i]['raw']}`"
    )

path = os.path.join(R, "RESULTS.md")
open(path, "w", encoding="utf-8").write("\n".join(L))
print("wrote", path)
