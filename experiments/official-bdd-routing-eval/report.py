"""Aggregate bdd_eval.py results per task, arm and model: `report.py results/*.jsonl`."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

CHECKS = ("steps_only", "feature_meta", "feature_tag", "rule_tag", "template")


def main(paths: list[str]) -> None:
    rows = [json.loads(line) for p in paths for line in Path(p).read_text(encoding="utf-8").splitlines() if line]
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["task"], r["arm"], r["model"].split("/")[-1])].append(r)
        groups[(r["task"], r["arm"], "ALL")].append(r)
    print(f"{'task':5} {'arm':3} {'model':26} {'n':>2}  read_bdd  read_lang  strict  score  "
          + "  ".join(f"{c[:8]:>8}" for c in CHECKS) + "  docs  turns    cost  unfinished")
    for (task, arm, model), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] == "ALL",
                                                                         kv[0][2])):
        n = len(rs)
        scored = [r for r in rs if r.get("bdd_score") is not None]

        def share(key: str, pool: list[dict] = scored) -> str:
            return f"{sum(1 for r in pool if r.get(key)) / len(pool):.0%}" if pool else "-"

        score = sum(r["bdd_score"] for r in scored) / len(scored) if scored else 0.0
        docs = sum(r.get("step_docs") or 0 for r in scored) / len(scored) if scored else 0.0
        unfinished = sum(1 for r in rs if r["stop"] in ("timeout", "max_turns", "error"))
        print(f"{task:5} {arm:3} {model:26} {n:2}  {sum(r['read_bdd'] for r in rs):>3}/{n:<4} "
              f"{sum(r['read_language'] for r in rs):>4}/{n:<4} {sum(r['strict_pass'] for r in rs):>3}/{n:<2} "
              f"{score:5.2f}  " + "  ".join(f"{share(c):>8}" for c in CHECKS)
              + f"  {docs:4.2f}  {sum(r['turns'] for r in rs) / n:5.1f}  ${sum(r['cost'] for r in rs):6.3f}  {unfinished}")
    stops = [r for r in rows if r["stop"] in ("timeout", "max_turns", "error")]
    if stops:
        print("\nunfinished runs:")
        for r in sorted(stops, key=lambda r: (r["task"], r["arm"], r["model"], r["rep"])):
            print(f"  {r['task']:5} {r['arm']} {r['model']} r{r['rep']}: {r['stop']}, {r['turns']} turns, "
                  f"{r['seconds']:.0f} s, strict pass {r['strict_pass']}")


if __name__ == "__main__":
    main(sys.argv[1:])
