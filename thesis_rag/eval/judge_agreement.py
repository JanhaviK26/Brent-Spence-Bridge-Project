#!/usr/bin/env python3
"""Cohen's kappa and raw agreement between judge_label and human_label.

Fill the human_label column in eval/judge_audit.csv, then run:
  python eval/judge_agreement.py
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

AUDIT = Path(__file__).resolve().parent / "judge_audit.csv"


def cohen_kappa(pairs):
    labels = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    n = len(pairs) or 1
    matrix = {(a, b): 0 for a in labels for b in labels}
    for a, b in pairs:
        matrix[(a, b)] += 1
    po = sum(matrix[(a, a)] for a in labels) / n
    row = {a: sum(matrix[(a, b)] for b in labels) / n for a in labels}
    col = {b: sum(matrix[(a, b)] for a in labels) / n for b in labels}
    pe = sum(row[a] * col[a] for a in labels)
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def main() -> None:
    if not AUDIT.exists():
        raise SystemExit(f"No audit file at {AUDIT}. Run eval/run_eval.py --generate first.")
    rows = list(csv.DictReader(AUDIT.open(encoding="utf-8")))
    filled = [r for r in rows if (r.get("human_label") or "").strip()]
    print(f"rows {len(rows)}  human labels filled {len(filled)}")
    if not filled:
        print("human_label is empty. Fill it, then run this script again.")
        return
    pairs = [((r.get("judge_label") or "").strip(), (r.get("human_label") or "").strip()) for r in filled]
    agree = sum(a == b for a, b in pairs) / len(pairs)
    print(f"raw agreement {agree:.0%}")
    print(f"cohen_kappa {cohen_kappa(pairs):.3f}")
    print("confusion", Counter(pairs))


if __name__ == "__main__":
    main()
