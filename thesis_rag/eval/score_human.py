#!/usr/bin/env python3
"""Score eval/human_grading.csv after the correct column is filled in by hand.

Blank correct cells are skipped. Abstention uses the abstained column, which
run_eval.py prefills from the phrase list in config.ABSTAIN_PHRASES.

  python eval/score_human.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

PATH = Path(__file__).resolve().parent / "human_grading.csv"
YES = {"yes", "y", "true", "1"}
NO = {"no", "n", "false", "0"}


def _yes(value: str) -> bool:
    return (value or "").strip().lower() in YES


def _filled(value: str) -> bool:
    return (value or "").strip().lower() in YES | NO


def _rate(rows) -> str:
    if not rows:
        return "n/a"
    return f"{sum(1 for row in rows if _yes(row['correct'])) / len(rows):.0%} ({len(rows)})"


def main() -> None:
    if not PATH.exists():
        raise SystemExit(f"No grading sheet at {PATH}. Run with --generate --grading-sheet first.")
    rows = list(csv.DictReader(PATH.open(encoding="utf-8")))
    graded = [row for row in rows if _filled(row.get("correct") or "")]
    skipped = len(rows) - len(graded)
    print(f"rows {len(rows)}  graded {len(graded)}  skipped {skipped} (blank correct)")
    if not graded:
        print("No filled correct cells yet.")
        return
    answerable = [row for row in graded if (row.get("answerable") or "").strip().lower() == "true"]
    print(f"correct overall {_rate(graded)}")
    print(f"correct on answerable {_rate(answerable)}")
    by_cat = defaultdict(list)
    for row in graded:
        by_cat[row.get("category") or "(none)"].append(row)
    for category in sorted(by_cat):
        print(f"correct {category} {_rate(by_cat[category])}")

    oos = [row for row in rows if (row.get("answerable") or "").strip().lower() == "false"]
    ans = [row for row in rows if (row.get("answerable") or "").strip().lower() == "true"]
    if oos:
        correct_abs = sum(1 for row in oos if _yes(row.get("abstained") or "")) / len(oos)
        print(f"correct abstention {correct_abs:.0%} on {len(oos)} out-of-scope")
    if ans:
        false_abs = sum(1 for row in ans if _yes(row.get("abstained") or "")) / len(ans)
        print(f"false abstention {false_abs:.0%} on {len(ans)} answerable")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
