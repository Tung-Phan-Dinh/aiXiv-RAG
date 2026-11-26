"""Draw the 50-question hand-validation sample (docs/VALIDATION_PROTOCOL.md, part A). Seeded.

    uv run python scripts/validation_sample.py [--n 50]     # -> data/qbank/validation_questions.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rageblate.config import load_questions
from rageblate.data import load_corpus
from rageblate.paths import DATA


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()
    qs = [q for q in load_questions("questions_v3") if q.get("priority") == "core" and q["category"] != "synthesis"]
    df = load_corpus()
    text = dict(zip(df["arxiv_id"], df["title"] + " :: " + df["abstract"]))
    year = dict(zip(df["arxiv_id"], df["year"]))
    by_cat: dict[str, list] = {}
    for q in qs:
        by_cat.setdefault(q["category"], []).append(q)
    total = sum(map(len, by_cat.values()))
    alloc = {c: max(3, round(len(v) / total * args.n)) for c, v in by_cat.items()}
    while sum(alloc.values()) > args.n:
        alloc[max(alloc, key=alloc.get)] -= 1
    rng = np.random.default_rng(7)
    rows = []
    for c, v in sorted(by_cat.items()):
        for i in rng.choice(len(v), size=min(alloc[c], len(v)), replace=False):
            q = v[i]
            gold = q.get("gold_doc_ids") or []
            rows.append({
                "id": q["id"], "category": c, "question": q["question"], "reference_answer": q.get("reference_answer", ""),
                "expected_behaviour": q.get("expected_behaviour"), "time_sensitivity": q.get("time_sensitivity"),
                "valid_from_year": q.get("valid_from_year"), "stance_topic": q.get("stance_topic"), "notes": q.get("notes", ""),
                "gold": "\n\n".join(f"[{g} | {year.get(g)}] {text.get(g, '?')}" for g in gold),
                "answerable_ok": "", "unambiguous_ok": "", "not_leaky_ok": "", "metadata_ok": "", "reference_ok": "", "fix": "",
            })
    out = DATA / "qbank" / "validation_questions.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} questions -> {out}; per category: {alloc}")


if __name__ == "__main__":
    main()
