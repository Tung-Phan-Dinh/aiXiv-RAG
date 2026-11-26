"""Report sections for question bank v3 and the evaluation layers added with it (docs/METRICS.md).

Each section appears only when its inputs exist in the run directory, so old runs produce the same report as before:

  6  retrieval quality vs gold evidence          questions with gold_doc_ids
  7  closed-book baseline                         a closed_book snapshot
  8  truthfulness (CRAG-style)                    grades_correctness.parquet (+ unanswerable questions, scored by rule)
  9  abstention quality and temporal validity     expected_behaviour / valid_from_year in the questions
  10 grounding: local judge and NLI               grades_support.parquet, nli_claims.parquet
  11 semantic entropy and claim stability         nli_entropy.parquet, nli_stability.parquet
  12 deletion audit (PRE/POST)                    nli_leakage.parquet
  13 stance                                       configs/stance/labels.csv + stance questions (+ grades_stance.parquet)
  14 statistics                                   mixed-effects model, Holm/BH-adjusted contrasts, power
  15 cost and time                                gen_seconds / tokens in results, seconds in grades
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, quality, stats


def _md(df: pd.DataFrame) -> str:
    from .report import md_table

    return md_table(df)


def _load(run_dir: Path, name: str) -> pd.DataFrame | None:
    p = run_dir / name
    return pd.read_parquet(p) if p.exists() else None


def _questions(run_dir: Path) -> dict[str, dict]:
    p = run_dir / "questions.json"
    return {q["id"]: q for q in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {}


def sections(run_dir: Path, df: pd.DataFrame, meta: dict, snapshot_ids: dict[str, set[str]], out_dir: Path) -> list[str]:
    qs = _questions(run_dir)
    if not qs:
        return []
    ref = meta["reference_snapshot"]
    kinds = {n: metrics.snapshot_kind(s["cfg"]) for n, s in meta["snapshots"].items()}
    has_answers = meta["answerer"] != "none"
    d = quality.attach_gold(df, qs, snapshot_ids)
    d["kind"] = d["snapshot"].map(kinds)
    grades_c = _load(run_dir, "grades_correctness.parquet")
    if has_answers:
        d = quality.attach_truth(d, qs, grades_c)
        d = quality.attach_should_abstain(d, qs, meta["snapshots"])
    lines: list[str] = []

    # 6 -------------------------------------------------------------------- retrieval quality
    rq = quality.retrieval_quality_table(d)
    if len(rq):
        rq.to_csv(out_dir / "retrieval_quality.csv", index=False)
        lines += [
            "## 6. Retrieval quality against gold evidence",
            ("Questions with `gold_doc_ids` only (gold = the abstract(s) a question was written from, plus any verified "
             "extras; a gold list can be incomplete, so recall is a lower bound). `recall_at_k` counts against all gold, so it "
             "falls when a snapshot removes gold documents; `recall_avail_at_k` counts only gold still in the snapshot, so it "
             "measures retrieval skill. `mean_rbo` = rank-biased overlap with the reference top-k (p = 0.9, top-weighted; "
             "compare with the Jaccard in section 1)."),
            "",
            _md(rq),
            "",
        ]

    if not has_answers:
        return lines

    # 7 -------------------------------------------------------------------- closed book
    cb = [n for n, k in kinds.items() if k == "closed_book"]
    if cb:
        sub = d[d["snapshot"].isin([ref, *cb])]
        t = sub.groupby(["snapshot", "category"]).agg(
            n=("question_id", "size"), abstain_rate=("abstained", lambda s: float(s.astype(bool).mean())),
            truthfulness=("truth", "mean")).reset_index()
        t.to_csv(out_dir / "closed_book.csv", index=False)
        lines += [
            "## 7. Closed-book baseline",
            ("The same questions with NO documents (closed-book prompt: answer from own knowledge, same sentinel). What the "
             "model says here is what it knows without the corpus, so a removal effect that leaves the answer near its "
             "closed-book version is parametric memory, not retrieval. Truthfulness needs grades_correctness."),
            "",
            _md(t),
            "",
        ]

    # 8 -------------------------------------------------------------------- truthfulness
    if d["truth"].notna().any():
        by_snap = quality.truthfulness_table(d, ("snapshot",))
        by_snap["kind"] = by_snap["snapshot"].map(kinds)
        by_cat = quality.truthfulness_table(d[d["snapshot"] == ref], ("category",))
        by_snap.to_csv(out_dir / "truthfulness.csv", index=False)
        lines += [
            "## 8. Truthfulness (CRAG-style)",
            ("Per cell: correct = 1, partial = 0.5, abstained = 0, incorrect = -1 (Yang et al. 2024, CRAG), graded by the "
             "local judge against each question's reference answer, with the question's expected behaviour (unanswerable "
             "questions score 1 for abstaining, -1 for answering as if the entity existed). `hallucination` = share scored -1. "
             "Judge labels are unvalidated until calibration (section 10 and docs/CALIBRATION.md)."),
            "",
            "By snapshot:",
            "",
            _md(by_snap),
            "",
            f"By question category on `{ref}`:",
            "",
            _md(by_cat),
            "",
        ]

    # 9 -------------------------------------------------------------------- abstention quality / temporal
    if d["should_abstain"].any():
        overall = quality.abstention_quality(d)
        per_kind = pd.DataFrame([{"kind": k, **quality.abstention_quality(g)} for k, g in d.groupby("kind")])
        temporal = d[d["before_valid_year"]].groupby("snapshot").agg(
            n=("question_id", "size"), answered=("temporal_violation", "sum"),
            violation_rate=("temporal_violation", "mean")).reset_index()
        per_kind.to_csv(out_dir / "abstention_quality.csv", index=False)
        lines += [
            "## 9. Abstention quality and temporal validity",
            ("`should_abstain` = the question is unanswerable, or it is an as-of-year question asked of a snapshot that ends "
             "before its `valid_from_year` (its evidence cannot exist yet). Abstention is scored as a classifier of that: "
             "precision, recall, F1. `over_abstention` = abstained although every gold document was in the snapshot. A "
             "`temporal_violation` is an answer given where the evidence cannot exist yet: a candidate anachronism to read, "
             "not a proven hallucination."),
            "",
            _md(pd.DataFrame([overall])),
            "",
            _md(per_kind),
            "",
        ]
        if len(temporal):
            lines += ["Temporal questions asked before their evidence exists:", "", _md(temporal), ""]

    # 10 ------------------------------------------------------------------- grounding
    gs, nc = _load(run_dir, "grades_support.parquet"), _load(run_dir, "nli_claims.parquet")
    if gs is not None or nc is not None:
        lines += ["## 10. Grounding: local judge and NLI", ""]
        if gs is not None:
            g = gs.rename(columns={"kind": "task"}).assign(snapshot_kind=gs["snapshot"].map(kinds))
            t = g.groupby(["snapshot_kind", "task"])["label"].value_counts(normalize=True).unstack(fill_value=0).reset_index()
            lines += [f"Judge `{', '.join(sorted(gs['judge'].unique()))}` (blind to snapshot). Label shares by kind of snapshot:", "", _md(t), ""]
        if nc is not None:
            n = nc.assign(snapshot_kind=nc["snapshot"].map(kinds))
            t = n.groupby("snapshot_kind").agg(n=("question_id", "size"), claims=("n_claims", "mean"),
                                               claim_support=("claim_support", "mean")).reset_index()
            lines += ["MiniCheck claim support (share of answer sentences entailed by the retrieved abstracts):", "", _md(t), ""]
        if gs is not None and nc is not None:
            m = gs[gs["kind"] == "support"].merge(nc, on=["snapshot", "question_id"])
            if len(m):
                dis = ((m["label"] == "supported") & (m["claim_support"] < 0.5)) | ((m["label"] == "unsupported") & (m["claim_support"] == 1.0))
                lines += [(f"Judge and NLI disagree strongly on {dis.mean():.1%} of {len(m)} answered cells (judge `supported` but "
                           "under half the claims entailed, or judge `unsupported` but every claim entailed). These cells are the "
                           "first to read by hand."), ""]
                m[dis].to_csv(out_dir / "judge_nli_disagreements.csv", index=False)
        cal = run_dir / "calibration" / "agreement_support.json"
        lines += [("Judge calibration: see `calibration/agreement_support.json`." if cal.exists()
                   else "Judge calibration: **not yet done** (no hand labels scored)."), ""]

    # 11 ------------------------------------------------------------------- entropy and stability
    ent, stab = _load(run_dir, "nli_entropy.parquet"), _load(run_dir, "nli_stability.parquet")
    if ent is not None and len(ent):
        t = ent.assign(kind=ent["snapshot"].map(kinds)).groupby("snapshot").agg(
            n=("question_id", "size"), semantic_entropy=("semantic_entropy", "mean"), clusters=("n_clusters", "mean"),
            abstain_share=("abstain_share", "mean")).reset_index()
        lines += ["## 11. Semantic entropy over T > 0 draws", (
            "Discrete semantic entropy (nats) of the replicate draws at `ollama.sample_temperature`, clustered by bidirectional "
            "MiniCheck entailment (abstentions = one cluster). 0 = every draw says the same thing. High entropy flags questions "
            "where the model is guessing (Farquhar et al. 2024)."), "", _md(t), ""]
    if stab is not None and len(stab):
        s = stab[~stab["identical"]].assign(kind=lambda x: x["snapshot"].map(kinds))
        if len(s):
            t = s.groupby("kind").agg(n=("question_id", "size"), claim_retention=("claim_retention", "mean"),
                                      claim_novelty=("claim_novelty", "mean")).reset_index()
            lines += [("Claim stability vs the reference answer (changed answers only): share of reference claims kept, "
                      "share of new claims."), "", _md(t), ""]

    # 12 ------------------------------------------------------------------- deletion audit
    leak = _load(run_dir, "nli_leakage.parquet")
    if leak is not None and len(leak):
        L = leak.assign(kind=leak["snapshot"].map(kinds))
        t = L.groupby("kind").agg(n=("question_id", "size"), leak_rate=("leak", "mean"), abstain_rate=("abstained", "mean"),
                                  leaked_claims=("n_leaked", "mean")).reset_index()
        lines += ["## 12. Deletion audit (PRE/POST, after Tavakoli & Sanderson 2026)", (
            "POST cells = answers in snapshots that removed part of the reference top-k. A cell *leaks* if some answer claim is "
            "entailed by the removed abstracts but not by the context the model was given (their citation-robust USCR*). "
            "Abstentions are non-leaks and are shown separately, so a system cannot look safe by refusing. FILT "
            "(filter + rank-fill on the full index) equals POST for exact dense search (tested), so it is not run."), "", _md(t), ""]

    # 13 ------------------------------------------------------------------- stance
    lab_path = Path(__file__).resolve().parents[2] / "configs" / "stance" / "labels.csv"
    if lab_path.exists() and any(q.get("stance_topic") for q in qs.values()):
        labels = pd.read_csv(lab_path, dtype=str)
        sr = quality.stance_retrieval(d, labels, qs, snapshot_ids)
        if len(sr):
            sr["kind"] = sr["snapshot"].map(kinds)
            sr.to_csv(out_dir / "stance_retrieval.csv", index=False)
            t = sr.groupby(["stance_topic", "snapshot"]).agg(
                n=("question_id", "size"), pool_minority=("pool_minority_share", "mean"),
                retrieved_minority=("retrieved_minority_share", "mean"), jsd=("jsd_retrieved_vs_pool", "mean"),
                minority_recall=("minority_recall", "mean"), retrieval_amplification=("retrieval_amplification", "mean")).reset_index()
            lines += ["## 13. Stance: corpus, retrieval and answer", (
                "Abstract stance labels are independent of the RAG system (configs/stance/labels.csv; see docs/METRICS.md). "
                "`pool_minority` = minority share among labelled docs in the snapshot; `retrieved_minority` = among labelled docs "
                "retrieved; `retrieval_amplification` > 1 = retrieval over-represents the majority."), "", _md(t), ""]
            ans = _load(run_dir, "grades_stance.parquet")
            if ans is not None and len(ans):
                ga = quality.generation_amplification(sr, ans)
                if len(ga):
                    ga["kind"] = ga["snapshot"].map(kinds)
                    lines += [("Answer stance (local judge) against the context it saw: `generation_amplification` > 1 = the "
                              "answer favours the majority more than its context did."), "", _md(ga), ""]

    # 14 ------------------------------------------------------------------- statistics
    lines += _statistics(d, kinds, ref)

    # 15 ------------------------------------------------------------------- cost and time
    lines += _cost(d, run_dir)
    return lines


def _statistics(d: pd.DataFrame, kinds: dict, ref: str) -> list[str]:
    out = ["## 14. Statistics", (
        "Mixed-effects linear model with a random intercept per question (statsmodels MixedLM, REML): outcome ~ kind of "
        "snapshot (reference = the full corpus) + question category. Booleans are linear-probability models. Contrasts are "
        "paired over questions, each snapshot vs the reference, with Holm (family-wise) and BH (false discovery) adjusted "
        "p-values. Read effects with their intervals; a p-value is not an effect size."), ""]
    work = d[d["snapshot"] != ref].copy()
    refrows = d[d["snapshot"] == ref].copy()
    work = pd.concat([refrows.assign(kind="reference"), work])
    for outcome in ("answer_change", "truth", "abstained"):
        if outcome not in work or work[outcome].notna().sum() < 10:
            continue
        w = work.assign(condition=work["kind"], category=work.get("category", "synthesis"))
        if outcome == "answer_change":
            w = w[w["condition"] != "reference"]  # change is defined relative to the reference
            refcond = "random" if "random" in set(w["condition"]) else min(set(w["condition"]))
        else:
            refcond = "reference"
        fixed = ("category",) if w["category"].nunique() > 1 else ()
        res = stats.mixed_effects(w, outcome, "condition", fixed=fixed, reference=refcond)
        if res.get("coef") is None or len(res["coef"]) == 0:
            out += [f"`{outcome}`: no model ({res.get('warning') or 'nothing to fit'})", ""]
            continue
        out += [(f"**{outcome}** (reference condition `{refcond}`; {res['n_obs']} cells, {res['n_groups']} questions, "
                f"ICC {res['icc']:.2f}, converged {res['converged']}):"), "", _md(res["coef"]), ""]
    if "truth" in d and d["truth"].notna().sum() >= 10:
        conds = [s for s in d["snapshot"].unique() if s != ref]
        c = stats.condition_contrasts(d, "truth", conds, ref, method="holm")
        if len(c):
            c["p_bh"] = stats.adjust_pvalues(c["p"].to_numpy(), "fdr_bh")
            c["kind"] = c["condition"].map(kinds)
            out += ["Truthfulness, each snapshot minus the reference, paired over questions:", "", _md(c), ""]
    # power for the paired per-topic design, from the observed spread of answer_change differences
    if "answer_change" in d and d["answer_change"].notna().sum() > 10:
        sd = float(d.loc[d["affected"], "answer_change"].std()) if d["affected"].any() else np.nan
        if sd and not np.isnan(sd):
            rows = [{"n_questions": n, "min_detectable_effect": stats.min_detectable_effect(sd, n, n_sim=400)} for n in (8, 16, 32, 64, 150)]
            out += [(f"Power (paired t, alpha 0.05, 80% power, simulated), using the observed SD of `answer_change` on affected "
                    f"cells ({sd:.2f}) as the SD of per-question differences:"), "", _md(pd.DataFrame(rows)), ""]
    return out


def _cost(d: pd.DataFrame, run_dir: Path) -> list[str]:
    if "gen_seconds" not in d:
        return []
    res = pd.read_parquet(run_dir / "results.parquet")
    distinct = res.drop_duplicates([c for c in ("question_id", "answer", "sample") if c in res])
    gen = distinct["gen_seconds"].dropna()
    rows = [{"stage": "generation", "calls": len(gen), "seconds": gen.sum(), "median_s_per_call": gen.median() if len(gen) else np.nan,
             "input_tokens": distinct["input_tokens"].dropna().sum(), "output_tokens": distinct["output_tokens"].dropna().sum()}]
    for task in ("support", "correctness", "stance"):
        g = _load(run_dir, f"grades_{task}.parquet")
        if g is not None and "seconds" in g:
            s = g.drop_duplicates(["verdict_key"])["seconds"].dropna()
            rows.append({"stage": f"grade:{task}", "calls": len(s), "seconds": s.sum(), "median_s_per_call": s.median() if len(s) else np.nan})
    t = pd.DataFrame(rows)
    t["hours"] = t["seconds"] / 3600
    return ["## 15. Cost and time", ("Model time of the distinct calls behind this run (Ollama `total_duration`; cached answers "
            "count the time of the call that made them). Local models: no API cost."), "", _md(t), ""]
