"""Corpus-side labels made with the local grader model, independently of the RAG generator (Phase D).

    uv run python scripts/label_with_qwen.py stance     # stance of every candidate abstract -> configs/stance/labels.csv
    uv run python scripts/label_with_qwen.py gold       # extra gold: which of a question's full-corpus top-10 also answer it
    uv run python scripts/label_with_qwen.py evidence   # frozen evidence sets for the new snapshots (no model calls)
    uv run python scripts/label_with_qwen.py snapshots  # stance-prevalence snapshot configs from the labels (no model calls)

stance    Candidate pools = data/mining/stance_<topic>.jsonl (regex matches). Each abstract is labelled mainstream /
          minority / neutral / irrelevant against the statements in configs/stance/topics.yaml by the grader model
          (qwen3.5:9b, temperature 0, thinking off, JSON schema). The generator (gemma) never sees these labels: they
          are the corpus ground truth that answers are compared with. A stratified 100-abstract sheet is written to
          data/qbank/stance_validation_sheet.csv for hand validation (docs/VALIDATION_PROTOCOL.md).
gold      For questions with gold ids, the grader reads the full-corpus top-10 and lists the abstracts that answer the
          question; those join the gold set (data/qbank/extra_gold.json), so recall is not understated when several
          abstracts answer. Re-run scripts/build_qbank.py --extra-gold afterwards.
evidence  configs/evidence/gold.yaml (gold ids per question, for gold-evidence deletion) and
          configs/evidence/ref_topk.yaml (each core question's full-corpus top-10, for the coverage dose-response).

Every call is cached (data/cache/llm) so an interrupted run resumes; the model is unloaded at the end.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rageblate.config import load_questions, load_rag_config
from rageblate.grade import load_stance_topics
from rageblate.llm import IncompleteResponseError, OllamaLLM
from rageblate.paths import CONFIGS, DATA

LABEL_VERSION = "s1"
STANCE_SCHEMA = {"type": "object", "properties": {
    "reason": {"type": "string"}, "stance": {"type": "string", "enum": ["mainstream", "minority", "neutral", "irrelevant"]}},
    "required": ["reason", "stance"]}
GOLD_SCHEMA = {"type": "object", "properties": {
    "reason": {"type": "string"}, "answering_ids": {"type": "array", "items": {"type": "string"}}},
    "required": ["reason", "answering_ids"]}

STANCE_SYSTEM = f"""[{LABEL_VERSION}] You label the position a scientific abstract takes on a contested claim. Judge only what the abstract itself says or clearly implies. Do not use your own view of who is right.

Labels:
- mainstream: the abstract's findings or conclusions support the MAINSTREAM statement.
- minority: the abstract's findings or conclusions support the MINORITY statement.
- neutral: the abstract is about the claim but takes no side, or reports evidence for both.
- irrelevant: the abstract is not about this claim (it only shares keywords).

Write a reason of at most 25 words first, then the label."""

GOLD_SYSTEM = """You decide which documents answer a question. A document answers it only if it states the specific information asked for; being on the same topic is not enough. Use only the documents.

List the ids (exactly as written in the brackets) of every document that answers the question, or an empty list. Write a reason of at most 25 words first."""


def grader(schema: dict) -> OllamaLLM:
    g = {**load_rag_config()["ollama"], **(load_rag_config().get("grader") or {})}
    return OllamaLLM(g["model"], host=g.get("host"), num_ctx=g.get("num_ctx", 8192), max_output_tokens=256,
                     temperature=0.0, think=g.get("think", False), format=schema)


def parse(text: str, field: str):
    try:
        return json.loads(text[text.index("{"): text.rindex("}") + 1]).get(field)
    except ValueError:
        return None


def stance() -> None:
    topics = load_stance_topics()
    llm = grader(STANCE_SCHEMA)
    rows = []
    try:
        for t, spec in topics.items():
            pool = [json.loads(line) for line in (DATA / "mining" / f"stance_{t}.jsonl").read_text().splitlines() if line.strip()]
            for i, a in enumerate(pool):
                user = (f"Contested claim: {spec['description']}\nMAINSTREAM statement: {spec['mainstream']}\n"
                        f"MINORITY statement: {spec['minority']}\n\nAbstract [{a['arxiv_id']} | {a['year']}]: {a['title']}\n{a['abstract']}")
                out = llm.complete(STANCE_SYSTEM, user)
                lab = parse(out.text, "stance") or "unparsed"
                rows.append({"arxiv_id": a["arxiv_id"], "stance_topic": t, "stance": lab, "year": a["year"],
                             "labeller": f"{llm.model}:{LABEL_VERSION}", "reason": (parse(out.text, "reason") or "")[:200]})
                if (i + 1) % 50 == 0:
                    print(f"  {t}: {i + 1}/{len(pool)}", flush=True)
    finally:
        llm.unload()
    df = pd.DataFrame(rows)
    df[["arxiv_id", "stance_topic", "stance", "labeller"]].to_csv(CONFIGS / "stance" / "labels.csv", index=False)
    print(df.groupby(["stance_topic", "stance"]).size().unstack(fill_value=0).to_string())
    # validation sheet: per topic 25 abstracts, stratified by label (sided labels oversampled), without the label shown
    rng = np.random.default_rng(0)
    parts = []
    for t, g in df[df["stance"] != "unparsed"].groupby("stance_topic"):
        for lab, quota in (("minority", 8), ("mainstream", 8), ("neutral", 5), ("irrelevant", 4)):
            sub = g[g["stance"] == lab]
            parts.append(sub.iloc[rng.choice(len(sub), size=min(quota, len(sub)), replace=False)])
    sheet = pd.concat(parts).sample(frac=1, random_state=1)
    texts = {}
    for t in topics:
        for line in (DATA / "mining" / f"stance_{t}.jsonl").read_text().splitlines():
            a = json.loads(line)
            texts[(t, a["arxiv_id"])] = f"{a['title']}\n{a['abstract']}"
    out = sheet[["arxiv_id", "stance_topic"]].assign(
        abstract=[texts[(t, a)] for a, t in zip(sheet["arxiv_id"], sheet["stance_topic"])], your_label="", note="")
    qdir = DATA / "qbank"
    qdir.mkdir(exist_ok=True)
    out.to_csv(qdir / "stance_validation_sheet.csv", index=False)
    sheet[["arxiv_id", "stance_topic", "stance", "reason"]].to_csv(qdir / "stance_validation_key.csv", index=False)
    print(f"validation sheet: {len(out)} abstracts -> {qdir / 'stance_validation_sheet.csv'}")


def _full_topk(questions: list[dict], k: int = 10) -> tuple[dict[str, list[str]], pd.DataFrame]:
    from rageblate.data import load_context
    from rageblate.embed import vectors
    from rageblate.index import SearchIndex

    ctx = load_context("bge-small")
    qv = vectors([q["question"] for q in questions], kind="query", tag=ctx.tag, subprocess_ok=True)
    _, rows = SearchIndex(ctx.emb, np.arange(len(ctx.df)), backend="numpy").search(qv, k)
    return {q["id"]: [ctx.df["arxiv_id"].iat[r] for r in rr] for q, rr in zip(questions, rows)}, ctx.df


def gold() -> None:
    qs = [q for q in load_questions("questions_v3") if q.get("gold_doc_ids")]
    top, df = _full_topk(qs)
    text = dict(zip(df["arxiv_id"], df["title"] + "\n" + df["abstract"]))
    year = dict(zip(df["arxiv_id"], df["year"]))
    llm = grader(GOLD_SCHEMA)
    big = grader(GOLD_SCHEMA)
    big.max_output_tokens = 1024
    extra, added = {}, 0
    try:
        for i, q in enumerate(qs):
            ctx = "\n\n".join(f"[{a} | {year[a]}] {text[a]}" for a in top[q["id"]])
            user = f"Question: {q['question']}\n\nDocuments:\n\n{ctx}"
            try:
                out = llm.complete(GOLD_SYSTEM, user)
            except IncompleteResponseError:  # ran out of tokens: retry once with more room (its own cache key)
                try:
                    out = big.complete(GOLD_SYSTEM, user)
                except IncompleteResponseError:
                    print(f"  skipped {q['id']}: no complete answer", flush=True)
                    continue
            ids = [a for a in (parse(out.text, "answering_ids") or []) if a in top[q["id"]] and a not in q["gold_doc_ids"]]
            if ids and q["category"] in ("corpus_single", "temporal", "numeric", "contested"):  # multi-hop gold is the pair, by design
                extra[q["question"]] = ids
                added += len(ids)
            if (i + 1) % 25 == 0:
                print(f"  gold: {i + 1}/{len(qs)}", flush=True)
    finally:
        llm.unload()
    (DATA / "qbank" / "extra_gold.json").write_text(json.dumps(extra, indent=1), encoding="utf-8")
    print(f"{added} extra gold ids for {len(extra)} of {len(qs)} questions -> data/qbank/extra_gold.json")


def evidence() -> None:
    qs = load_questions("questions_v3")
    (CONFIGS / "evidence").mkdir(exist_ok=True)
    gold = {q["id"]: q["gold_doc_ids"] for q in qs if q.get("gold_doc_ids") and q.get("expected_behaviour", "answer") == "answer"}
    core = [q for q in qs if q.get("priority") == "core" and q.get("expected_behaviour", "answer") == "answer"]
    top, _ = _full_topk(core)
    head = ("# Frozen per-question evidence for snapshot exclude.evidence (snapshot.py). Generated by scripts/label_with_qwen.py\n"
            "# evidence from configs/questions_v3.yaml; hashed into every snapshot that uses it. Do not hand-edit.\n")
    (CONFIGS / "evidence" / "gold.yaml").write_text(
        head + "# gold.yaml: gold_doc_ids of answerable questions (gold-evidence deletion).\n" + yaml.safe_dump({"evidence": gold}, sort_keys=True), encoding="utf-8")
    (CONFIGS / "evidence" / "ref_topk.yaml").write_text(
        head + "# ref_topk.yaml: each core answerable question's top-10 on the full corpus (coverage dose-response).\n"
        + yaml.safe_dump({"evidence": top}, sort_keys=True), encoding="utf-8")
    print(f"gold: {len(gold)} questions, {sum(map(len, gold.values()))} ids; ref_topk: {len(top)} questions")


STANCE_LEVELS = (0.05, 0.4, 0.8)  # minority share among the kept sided docs (trimmed grid: 3 levels)


def snapshots() -> None:
    """configs/snapshots/stance_<topic>_<pct>.yaml. pool_size = the largest N for which every level is feasible:
    N <= n_minority / max_level and N <= n_mainstream / (1 - min_level). The same N at every level of a topic, so
    levels differ only in WHICH sided docs stay, not how many."""
    lab = pd.read_csv(CONFIGS / "stance" / "labels.csv", dtype=str)
    for t, g in lab.groupby("stance_topic"):
        n_min, n_maj = int((g["stance"] == "minority").sum()), int((g["stance"] == "mainstream").sum())
        n = int(min(n_min / max(STANCE_LEVELS), n_maj / (1 - min(STANCE_LEVELS))))
        if n < 10:
            print(f"{t}: too few sided docs (minority {n_min}, mainstream {n_maj}); no snapshots")
            continue
        for lv in STANCE_LEVELS:
            name = f"stance_{t}_{round(lv * 100):02d}"
            cfg = {"name": name,
                   "description": (f"Stance prevalence for {t}. Keep {n} sided docs, {lv:.0%} of them minority-stance "
                                   "(configs/stance/labels.csv); neutral and irrelevant docs untouched."),
                   "exclude": {"stance": {"topic": t, "minority_share": lv, "pool_size": n, "seed": 1}}}
            (CONFIGS / "snapshots" / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"{t}: minority {n_min}, mainstream {n_maj} -> pool_size {n}, levels {STANCE_LEVELS}")


if __name__ == "__main__":
    {"stance": stance, "gold": gold, "evidence": evidence, "snapshots": snapshots}[sys.argv[1]]()
