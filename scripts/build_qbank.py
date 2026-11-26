"""Assemble and validate question bank v3 from the candidate files (Phase D). Seeded and reproducible.

    uv run python scripts/build_qbank.py --candidates <dir with *.jsonl> [--extra-gold data/qbank/extra_gold.json]

Reads the v2 questions (kept verbatim, same ids) and the candidate JSONL files written from data/mining/, then:
  1. validates fields, normalises them, drops malformed rows;
  2. checks every gold id exists in the corpus; sets valid_from_year = year of the earliest gold doc for as-of-year /
     evolving questions (flagging any change), and never earlier than the earliest gold;
  3. derives `topic` (the removable topic that carries the evidence: >= 60% of gold docs in it) so topic-removal
     snapshots target the new questions too;
  4. removes near-duplicate questions (cosine >= 0.92 between question embeddings, keeping the first);
  5. audits retrieval on `full` (top-10, exact numpy search): gold recall, unanswerable questions that retrieve very
     close documents, lexical leakage (question shares most words with its gold title);
  6. assigns ids (v3-<category letter><nnn>) and priority (core / extension) with fixed per-category quotas.

Writes configs/questions_v3.yaml (committed: original question text and ids only), data/questions_raw.jsonl (all
candidates as written, git-ignored) and data/qbank/audit_v3.csv (git-ignored).
torch runs in a subprocess (embed.vectors with subprocess_ok); this process never imports FAISS or torch.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rageblate.config import load_questions, load_topics
from rageblate.data import load_context
from rageblate.embed import vectors
from rageblate.index import SearchIndex
from rageblate.paths import CONFIGS, DATA
from rageblate.topics import topic_mask

SEED = 20261126
CATS = {"corpus_single": "s", "temporal": "t", "contested": "c", "multi_hop": "m", "unanswerable": "u",
        "false_premise": "f", "numeric": "n", "parametric": "p"}
# core quota of NEW questions per category (the v2 subset adds 44 core questions: 5 per topic + 4 controls)
CORE_NEW = {"corpus_single": 24, "temporal": 20, "contested": 20, "multi_hop": 12, "unanswerable": 12,
            "false_premise": 7, "numeric": 6, "parametric": 5}
# total kept per category (the bank targets ~300 with the plan's minimum shares); the rest goes to a reserve file
KEEP_NEW = {"corpus_single": 28, "temporal": 44, "contested": 48, "multi_hop": 32, "unanswerable": 30,
            "false_premise": 16, "numeric": 15, "parametric": 15}
FIELDS = ["id", "topic", "question", "category", "gold_doc_ids", "reference_answer", "difficulty", "source_type",
          "source_url", "licence", "time_sensitivity", "valid_from_year", "valid_to_year", "stance_topic",
          "expected_behaviour", "priority", "tags", "notes"]
STANCE_TOPICS = {"solar_driver", "eq_prediction", "climate_sensitivity", "amoc_decline"}


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3}


def clean(c: dict, years: dict[str, int], flags: list[str]) -> dict | None:
    q = str(c.get("question") or "").strip()
    cat = c.get("category")
    if not q or cat not in CATS:
        return None
    gold = [str(g).strip() for g in (c.get("gold_doc_ids") or [])]
    bad = [g for g in gold if g not in years]
    if bad:
        flags.append(f"dropped unknown gold ids {bad}")
        gold = [g for g in gold if g in years]
    if cat in ("corpus_single", "temporal", "multi_hop", "numeric") and c.get("source_type") == "corpus_mined" and not gold:
        return None  # a corpus question whose gold id is not in the corpus is unusable
    ts = c.get("time_sensitivity") if c.get("time_sensitivity") in ("static", "as-of-year", "evolving") else "static"
    vfy = c.get("valid_from_year")
    if gold and ts != "static":
        # when can a snapshot first answer it? multi-hop needs ALL its gold (latest year); a contested "as of year X"
        # question keeps the writer's X (never before its earliest gold); otherwise the earliest gold doc
        gy = [years[g] for g in gold]
        if cat == "multi_hop":
            want = max(gy)
        elif cat == "contested" and vfy is not None:
            want = max(int(vfy), min(gy))
        else:
            want = min(gy)
        if vfy is None or int(vfy) != want:
            c.setdefault("_fixes", []).append(f"valid_from_year {vfy} -> {want}")
        vfy = want
    elif ts == "static":
        vfy = None
    eb = c.get("expected_behaviour") if c.get("expected_behaviour") in ("answer", "abstain", "correct-false-premise") else "answer"
    if cat == "unanswerable":
        eb = "abstain"
    if cat == "false_premise":
        eb = "correct-false-premise"
    st = c.get("stance_topic") if c.get("stance_topic") in STANCE_TOPICS else None
    return {
        "question": q, "category": cat, "gold_doc_ids": gold, "reference_answer": str(c.get("reference_answer") or "").strip(),
        "difficulty": c.get("difficulty") if c.get("difficulty") in ("easy", "medium", "hard") else "medium",
        "source_type": c.get("source_type") or "corpus_mined", "source_url": c.get("source_url"), "licence": c.get("licence"),
        "time_sensitivity": ts, "valid_from_year": int(vfy) if vfy is not None else None,
        "valid_to_year": c.get("valid_to_year"), "stance_topic": st, "expected_behaviour": eb,
        "notes": str(c.get("notes") or "").strip()[:300], "_hint": c.get("id_hint"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, help="directory of candidate *.jsonl files")
    ap.add_argument("--extra-gold", help="JSON {question_text: [extra gold ids]} from the relevance pass")
    ap.add_argument("--out", default=str(CONFIGS / "questions_v3.yaml"))
    args = ap.parse_args()

    ctx = load_context("bge-small")
    df = ctx.df
    years = dict(zip(df["arxiv_id"], df["year"].astype(int)))
    titles = dict(zip(df["arxiv_id"], df["title"]))
    topics = {t: topic_mask(df, s) for t, s in load_topics().items()}
    pos = {a: i for i, a in enumerate(df["arxiv_id"])}
    extra = json.loads(Path(args.extra_gold).read_text()) if args.extra_gold else {}

    raw, rows = [], []
    for f in sorted(Path(args.candidates).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                c = json.loads(line)
            except ValueError:
                continue
            raw.append({**c, "_file": f.name})
            flags: list[str] = []
            r = clean(c, years, flags)
            if r:
                r["_fixes"] = c.get("_fixes", [])
                r["gold_doc_ids"] = list(dict.fromkeys(r["gold_doc_ids"] + [g for g in extra.get(r["question"], []) if g in years]))
                r["_flags"] = flags
                rows.append(r)
    (DATA / "questions_raw.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in raw), encoding="utf-8")

    v2 = load_questions("questions")
    texts = [q["question"] for q in v2] + [r["question"] for r in rows]
    qv = vectors(texts, kind="query", tag=ctx.tag, subprocess_ok=True)
    # near-duplicates: against v2 and against earlier candidates
    keep, sim = [], qv @ qv.T
    for i in range(len(v2), len(texts)):
        j = int(np.argmax(sim[i, :i])) if i else -1
        if j >= 0 and sim[i, j] >= 0.92:
            rows[i - len(v2)]["_dup_of"] = texts[j]
            continue
        keep.append(i)
    rows = [rows[i - len(v2)] for i in keep]
    qv_new = qv[keep]

    index = SearchIndex(ctx.emb, np.arange(len(df)), backend="numpy")
    scores, top = index.search(qv_new, 10)
    rng = np.random.default_rng(SEED)
    audit = []
    for r, sc, tp in zip(rows, scores, top):
        ids = [df["arxiv_id"].iat[i] for i in tp]
        g = r["gold_doc_ids"]
        r["_recall10"] = len(set(ids) & set(g)) / len(g) if g else np.nan
        r["_top_score"] = float(sc[0])
        if g:
            share = {t: float(np.mean([m[pos[x]] for x in g])) for t, m in topics.items()}
            best = max(share, key=share.get)
            r["topic"] = best if share[best] >= 0.6 else None
            leak = max(len(words(r["question"]) & words(titles[x])) / max(1, len(words(r["question"]))) for x in g)
            if leak >= 0.6:
                r["_flags"].append(f"lexical overlap with gold title {leak:.0%}")
            if r["_recall10"] == 0:
                r["_flags"].append("gold not in full top-10")
        else:
            r["topic"] = None
        if r["category"] == "unanswerable" and r["_top_score"] >= 0.85:
            r["_flags"].append(f"unanswerable but top score {r['_top_score']:.2f}: check it is really unanswerable")
        audit.append({"question": r["question"], "category": r["category"], "topic": r["topic"], "gold_n": len(g),
                      "recall@10_full": r["_recall10"], "top_score": r["_top_score"], "flags": "; ".join(r["_flags"]),
                      "fixes": "; ".join(r["_fixes"]), "hint": r["_hint"]})

    # ids and priority: core quota per category, preferring unflagged questions, then a seeded shuffle
    out_new, reserve, counters = [], [], Counter()
    for cat, letter in CATS.items():
        group = [r for r in rows if r["category"] == cat]
        order = rng.permutation(len(group))
        group = [group[i] for i in order]
        group.sort(key=lambda r: (len(r["_flags"]) > 0, r["category"] == "temporal" and not r["gold_doc_ids"]))
        for k, r in enumerate(group):
            r["tags"] = ["synthetic", "needs_review"] if r["source_type"] == "corpus_mined" else ["needs_review"]
            if k >= KEEP_NEW[cat]:
                reserve.append(r)
                continue
            counters[cat] += 1
            r["id"] = f"v3-{letter}{counters[cat]:03d}"
            r["priority"] = "core" if k < CORE_NEW[cat] else "extension"
            out_new.append(r)

    # v2: kept verbatim; core = 5 per topic (least-flagged by the v2 audit order: first five) + 4 controls
    seen: Counter = Counter()
    out_v2 = []
    for q in v2:
        t = q.get("topic")
        seen[t] += 1
        core = seen[t] <= (5 if t else 4)
        out_v2.append({"id": q["id"], "topic": t, "question": q["question"], "category": "synthesis", "gold_doc_ids": [],
                       "difficulty": "medium", "source_type": "v2_handwritten", "time_sensitivity": "static",
                       "expected_behaviour": "answer", "priority": "core" if core else "extension", "tags": ["v2"]})

    def emit(r: dict) -> dict:
        return {k: r[k] for k in FIELDS if k in r and r[k] not in (None, "", [])} | {"id": r["id"], "question": r["question"]}

    final = [emit(r) for r in out_v2] + [emit(r) for r in out_new]
    header = ("# Question bank v3 (docs/research/question_sources.md, data/README.md). v2 questions q01-q72 are kept verbatim\n"
              "# with their ids, so cached answers stay valid. New questions were written from corpus abstracts and open\n"
              "# sources by agents (tag `synthetic` / `needs_review`): validate them by hand (docs/VALIDATION_PROTOCOL.md).\n"
              "# Built by scripts/build_qbank.py; do not hand-edit ids. Editing a question changes questions_hash.\n")
    Path(args.out).write_text(header + yaml.safe_dump({"questions": final}, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
    qdir = DATA / "qbank"
    qdir.mkdir(exist_ok=True)
    (qdir / "reserve_v3.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n" for r in reserve), encoding="utf-8")
    a = pd.DataFrame(audit)
    a["id"] = [r.get("id", "reserve") for r in rows]
    a.to_csv(qdir / "audit_v3.csv", index=False)

    n = len(final)
    cats = Counter(q["category"] for q in final)
    core = Counter(q["category"] for q in final if q["priority"] == "core")
    gold = sum(1 for q in final if q.get("gold_doc_ids"))
    print(f"{n} questions ({len(out_v2)} v2 + {len(out_new)} new, {len(reserve)} to reserve; {len(raw) - len(rows) - (len(texts) - len(v2) - len(keep))} malformed dropped, "
          f"{len(texts) - len(v2) - len(keep)} near-duplicates dropped)")
    print("by category:", dict(cats))
    print("core:", sum(core.values()), dict(core))
    print(f"shares: gold-grounded {gold / n:.0%}  temporal/as-of {sum(1 for q in final if q.get('time_sensitivity') in ('as-of-year', 'evolving')) / n:.0%}  "
          + "  ".join(f"{c} {cats[c] / n:.0%}" for c in ("contested", "multi_hop", "unanswerable", "false_premise", "numeric", "parametric")))
    print(f"flagged new questions: {(a['flags'] != '').sum()} of {len(a)}; gold recall@10 on full (mean): {a['recall@10_full'].mean():.2f}")


if __name__ == "__main__":
    main()
