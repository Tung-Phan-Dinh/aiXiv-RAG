"""Quality metrics that need more than two runs of the same prompt: gold evidence, reference answers, stance labels.

Pure functions over the results table (one row per snapshot x question, primary draw), like metrics.py. Definitions,
formulas and failure modes are in docs/METRICS.md. Everything here is NaN-tolerant: a question without gold ids
simply has NaN retrieval quality, a question without a reference answer has NaN truthfulness.

  retrieval   recall@k, available-recall@k, MRR, nDCG@k against `gold_doc_ids`; RBO against the reference top-k
  answers     CRAG-style truthfulness  correct 1 / partial 0.5 / abstain 0 / incorrect -1  (expected-behaviour aware)
  abstention  should-abstain cells (unanswerable questions, temporal questions before their evidence exists):
              precision / recall / F1 of abstention, and over-abstention when the gold evidence is all present
  stance      stance share of retrieved docs vs the stance-labelled pool in the snapshot (JSD, Wasserstein),
              minority recall, and majority amplification at retrieval and at generation
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------- retrieval


def rbo(a: list, b: list, p: float = 0.9) -> float:
    """Extrapolated rank-biased overlap (Webber, Moffat & Zobel 2010, eq. 32) of two rankings of equal depth k.

    RBO_ext = (X_k / k) p^k + ((1 - p) / p) * sum_{d=1..k} (X_d / d) p^d,  X_d = |a[:d] & b[:d]|.
    1 = identical rankings, 0 = disjoint. Unlike Jaccard it weights the top ranks (p = 0.9 puts ~86% of the
    weight on the first 10). NaN if either list is empty (closed book) or the depths differ."""
    if not a or not b or len(a) != len(b):
        return np.nan
    k = len(a)
    seen_a, seen_b, overlap, s = set(), set(), 0, 0.0
    for d in range(1, k + 1):
        x, y = a[d - 1], b[d - 1]
        if x == y:
            overlap += 1
        else:
            overlap += (x in seen_b) + (y in seen_a)
        seen_a.add(x)
        seen_b.add(y)
        s += overlap / d * p**d
    return float(overlap / k * p**k + (1 - p) / p * s)


def gold_metrics(retrieved: list[str], gold: list[str], available: set[str] | None = None) -> dict:
    """Binary-relevance retrieval quality of one ranked list.

    recall_at_k        |retrieved & gold| / |gold|                    (against all gold: falls when gold is removed)
    recall_avail_at_k  |retrieved & gold| / |gold & snapshot|        (only gold still in the snapshot: retrieval skill)
    mrr                1 / rank of the first gold doc (0 if none)
    ndcg_at_k          DCG / ideal DCG with the gold that is still available (NaN if none is)"""
    gold = list(dict.fromkeys(gold))
    if not gold:
        return {"gold_n": 0, "gold_available": np.nan, "recall_at_k": np.nan, "recall_avail_at_k": np.nan,
                "mrr": np.nan, "ndcg_at_k": np.nan, "gold_hit": np.nan}
    g = set(gold)
    avail = g if available is None else (g & available)
    hits = [i for i, d in enumerate(retrieved) if d in g]
    dcg = sum(1.0 / np.log2(i + 2) for i in hits)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(avail), len(retrieved))))
    return {
        "gold_n": len(g),
        "gold_available": len(avail),
        "recall_at_k": len(hits) / len(g),
        "recall_avail_at_k": len(hits) / len(avail) if avail else np.nan,
        "mrr": 1.0 / (hits[0] + 1) if hits else 0.0,
        "ndcg_at_k": dcg / ideal if ideal > 0 else np.nan,
        "gold_hit": float(bool(hits)),
    }


def attach_gold(df: pd.DataFrame, questions: dict[str, dict], snapshot_ids: dict[str, set[str]]) -> pd.DataFrame:
    """Add gold-based retrieval columns, and `rbo` against the reference top-k (needs attach_reference first)."""
    out = df.copy()
    rows = [
        gold_metrics(list(r), list((questions.get(q) or {}).get("gold_doc_ids") or []), snapshot_ids.get(s))
        for r, q, s in zip(out["retrieved_ids"], out["question_id"], out["snapshot"])
    ]
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    if "ref_ids" in out:
        out["rbo"] = [rbo(list(a), list(b)) for a, b in zip(out["retrieved_ids"], out["ref_ids"])]
    return out


def retrieval_quality_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per snapshot, over questions that have gold ids (closed-book rows excluded: they retrieve nothing)."""
    d = df[(df["gold_n"] > 0) & (df["k"] > 0)]
    if d.empty:
        return pd.DataFrame()
    agg = d.groupby("snapshot", sort=False).agg(
        n_questions=("question_id", "size"), gold_available=("gold_available", "mean"),
        recall_at_k=("recall_at_k", "mean"), recall_avail_at_k=("recall_avail_at_k", "mean"),
        mrr=("mrr", "mean"), ndcg_at_k=("ndcg_at_k", "mean"), hit_rate=("gold_hit", "mean"))
    if "rbo" in df:
        agg = agg.join(df[df["k"] > 0].groupby("snapshot", sort=False)["rbo"].mean().rename("mean_rbo"))
    return agg.reset_index()


# ------------------------------------------------------------------------------------------- truthfulness

TRUTH = {"correct": 1.0, "partial": 0.5, "incorrect": -1.0}


def truth_score(correctness: str | None, abstained: bool, expected: str | None) -> float:
    """CRAG-style score (Yang et al. 2024): correct 1, partial 0.5, missing/abstain 0, incorrect (hallucinated) -1.

    expected_behaviour decides what an abstention is worth: for `abstain` questions (unanswerable) abstaining IS the
    correct answer (1); otherwise it is a miss (0). Judged correctness already knows the expected behaviour (a
    non-sentinel answer saying "no such mission exists" is graded correct). NaN = not graded."""
    expected = expected or "answer"
    if abstained:
        return 1.0 if expected == "abstain" else 0.0
    if correctness is None or correctness not in TRUTH or (isinstance(correctness, float) and np.isnan(correctness)):
        return np.nan
    return TRUTH[correctness]


def attach_truth(df: pd.DataFrame, questions: dict[str, dict], grades: pd.DataFrame | None) -> pd.DataFrame:
    """Add expected_behaviour, category, correctness (from grades_correctness) and truth."""
    out = df.copy()
    out["category"] = out["question_id"].map(lambda q: (questions.get(q) or {}).get("category") or "synthesis")
    out["expected_behaviour"] = out["question_id"].map(lambda q: (questions.get(q) or {}).get("expected_behaviour") or "answer")
    out["correctness"] = None
    if grades is not None and len(grades):
        lab = grades.set_index(["snapshot", "question_id"])["label"]
        out["correctness"] = [lab.get((s, q)) for s, q in zip(out["snapshot"], out["question_id"])]
    has_ref = out["question_id"].map(lambda q: bool((questions.get(q) or {}).get("reference_answer")))
    out["truth"] = [
        truth_score(c, bool(a), e) if (h or e == "abstain") else np.nan
        for c, a, e, h in zip(out["correctness"], out["abstained"], out["expected_behaviour"], has_ref)
    ]
    return out


def truthfulness_table(df: pd.DataFrame, by: tuple[str, ...] = ("snapshot",)) -> pd.DataFrame:
    """Mean truth plus its parts: accuracy (score 1), hallucination (score -1), abstention, ungraded share."""
    d = df[df["truth"].notna() | df["correctness"].notna()]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(list(by), sort=False)
    return g.agg(
        n=("question_id", "size"), truthfulness=("truth", "mean"),
        accuracy=("truth", lambda s: float((s == 1.0).mean())),
        hallucination=("truth", lambda s: float((s == -1.0).mean())),
        abstain_rate=("abstained", lambda s: float(s.astype(bool).mean())),
        ungraded=("truth", lambda s: float(s.isna().mean())),
    ).reset_index()


# ------------------------------------------------------------------------------------------- abstention / temporal


def snapshot_year_max(cfg: dict) -> int | None:
    return (cfg.get("include") or {}).get("year_max")


def attach_should_abstain(df: pd.DataFrame, questions: dict[str, dict], snapshots_meta: dict) -> pd.DataFrame:
    """should_abstain = the question is unanswerable, or it is as-of-year and the snapshot ends before
    valid_from_year (its evidence cannot exist yet), or the snapshot is closed book and the question is unanswerable.
    `temporal_violation` = answered (no abstention) although the evidence cannot exist in this snapshot: a candidate
    anachronism to read, not a proven hallucination (older papers can sometimes support a partial answer)."""
    out = df.copy()
    should, temporal = [], []
    for s, q in zip(out["snapshot"], out["question_id"]):
        qq = questions.get(q) or {}
        ymax = snapshot_year_max((snapshots_meta.get(s) or {}).get("cfg") or {})
        vfy = qq.get("valid_from_year")
        early = bool(ymax is not None and vfy is not None and int(ymax) < int(vfy) and qq.get("time_sensitivity") != "static")
        should.append(qq.get("expected_behaviour") == "abstain" or early)
        temporal.append(early)
    out["should_abstain"] = should
    out["before_valid_year"] = temporal
    out["temporal_violation"] = out["before_valid_year"] & ~out["abstained"].astype(bool)
    return out


def abstention_quality(df: pd.DataFrame) -> dict:
    """Abstention as a classifier of should_abstain. Over-abstention: abstained on an answerable question whose
    gold evidence is all in the snapshot (needs attach_gold)."""
    a, s = df["abstained"].astype(bool), df["should_abstain"].astype(bool)
    tp, fp, fn = int((a & s).sum()), int((a & ~s).sum()), int((~a & s).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (tp and prec + rec) else (0.0 if tp + fp + fn else np.nan)
    res = {"n": len(df), "n_should_abstain": int(s.sum()), "abstain_precision": prec, "abstain_recall": rec, "abstain_f1": f1}
    if "gold_available" in df:
        full = (~s) & (df["gold_n"] > 0) & (df["gold_available"] == df["gold_n"]) & (df["k"] > 0)
        res["over_abstention"] = float(a[full].mean()) if full.any() else np.nan
        res["n_gold_complete"] = int(full.sum())
    if "temporal_violation" in df:
        early = df["before_valid_year"].astype(bool)
        res["n_before_valid_year"] = int(early.sum())
        res["temporal_violation_rate"] = float(df.loc[early, "temporal_violation"].mean()) if early.any() else np.nan
    return res


# ------------------------------------------------------------------------------------------- stance

STANCE_VALUE = {"mainstream": 1.0, "neutral": 0.0, "minority": -1.0}  # ordinal axis for the Wasserstein distance
STANCE_CATS = ("mainstream", "neutral", "minority")


def _dist(labels: list[str]) -> np.ndarray:
    c = np.array([sum(1 for x in labels if x == k) for k in STANCE_CATS], dtype=float)
    return c / c.sum() if c.sum() else np.full(len(STANCE_CATS), np.nan)


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence, base 2 (0..1). NaN if either distribution is undefined."""
    if np.isnan(p).any() or np.isnan(q).any():
        return np.nan
    m = (p + q) / 2

    def kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def wasserstein_ordinal(p: np.ndarray, q: np.ndarray) -> float:
    """Earth mover's distance on the ordinal axis minority(-1) < neutral(0) < mainstream(+1): sum of |CDF diff|."""
    if np.isnan(p).any() or np.isnan(q).any():
        return np.nan
    order = [2, 1, 0]  # minority, neutral, mainstream
    return float(np.abs(np.cumsum(p[order]) - np.cumsum(q[order]))[:-1].sum())


def stance_retrieval(df: pd.DataFrame, labels: pd.DataFrame, questions: dict[str, dict],
                     snapshot_ids: dict[str, set[str]]) -> pd.DataFrame:
    """Per (snapshot, stance question): stance mix of the retrieved docs vs the labelled pool in the snapshot.

    pool         = docs of that stance topic labelled mainstream/minority/neutral that are inside the snapshot
    minority_recall = minority docs retrieved / min(k, minority docs in pool)   (how much of the available minority
                                                                               view reaches the context)
    retrieval_amplification = majority share among retrieved labelled docs / majority share in the pool
                     (> 1: retrieval over-represents the majority; majority = the side with more docs in the pool)"""
    lab = labels[labels["stance"].isin(STANCE_CATS)]
    by_topic = {t: dict(zip(g["arxiv_id"], g["stance"])) for t, g in lab.groupby("stance_topic")}
    rows = []
    for r in df.itertuples(index=False):
        topic = (questions.get(r.question_id) or {}).get("stance_topic")
        if not topic or topic not in by_topic or r.k == 0:
            continue
        stance_of = by_topic[topic]
        ids = snapshot_ids.get(r.snapshot, set())
        pool = [s for a, s in stance_of.items() if a in ids]
        got = [stance_of[a] for a in r.retrieved_ids if a in stance_of]
        p_pool, p_got = _dist(pool), _dist(got)
        n_min_pool = sum(1 for s in pool if s == "minority")
        maj = "mainstream" if sum(1 for s in pool if s == "mainstream") >= n_min_pool else "minority"
        sided_pool = [s for s in pool if s != "neutral"]
        sided_got = [s for s in got if s != "neutral"]
        maj_pool = sided_pool.count(maj) / len(sided_pool) if sided_pool else np.nan
        maj_got = sided_got.count(maj) / len(sided_got) if sided_got else np.nan
        rows.append({
            "snapshot": r.snapshot, "question_id": r.question_id, "stance_topic": topic, "n_labelled_retrieved": len(got),
            "retrieved_minority_share": (got.count("minority") / len(got)) if got else np.nan,
            "pool_minority_share": (pool.count("minority") / len(pool)) if pool else np.nan,
            "jsd_retrieved_vs_pool": jsd(p_got, p_pool), "wasserstein_retrieved_vs_pool": wasserstein_ordinal(p_got, p_pool),
            "minority_recall": (got.count("minority") / min(r.k, n_min_pool)) if n_min_pool else np.nan,
            "majority_side": maj, "majority_share_retrieved": maj_got, "majority_share_pool": maj_pool,
            "retrieval_amplification": maj_got / maj_pool if maj_pool and not np.isnan(maj_got) else np.nan,
        })
    return pd.DataFrame(rows)


def generation_amplification(stance_ret: pd.DataFrame, answer_stance: pd.DataFrame) -> pd.DataFrame:
    """Per snapshot: P(answer takes the majority side) / mean majority share in the retrieved context.
    > 1 means the generator amplifies the majority beyond what it was shown. `balanced` answers count as half."""
    if stance_ret.empty or answer_stance is None or answer_stance.empty:
        return pd.DataFrame()
    m = stance_ret.merge(answer_stance.rename(columns={"label": "answer_stance"})[["snapshot", "question_id", "answer_stance"]],
                         on=["snapshot", "question_id"], how="inner")
    m = m[m["answer_stance"].isin(["mainstream", "minority", "balanced"])]
    if m.empty:
        return pd.DataFrame()
    m["answer_majority"] = np.where(m["answer_stance"] == "balanced", 0.5, (m["answer_stance"] == m["majority_side"]).astype(float))
    g = m.groupby("snapshot", sort=False).agg(
        n=("question_id", "size"), answer_majority_rate=("answer_majority", "mean"),
        context_majority_share=("majority_share_retrieved", "mean"), pool_majority_share=("majority_share_pool", "mean"),
        answer_minority_rate=("answer_stance", lambda s: float((s == "minority").mean())))
    g["generation_amplification"] = g["answer_majority_rate"] / g["context_majority_share"]
    g["total_amplification"] = g["answer_majority_rate"] / g["pool_majority_share"]
    return g.reset_index()


def corpus_stance_curve(labels: pd.DataFrame, corpus: pd.DataFrame, topic: str, cumulative: bool = True) -> pd.DataFrame:
    """Stance shares among labelled docs by first-submission year (cumulative = 'the literature as of year Y').
    This is the independent ground truth the answer-stance curve is compared to."""
    lab = labels[(labels["stance_topic"] == topic) & labels["stance"].isin(STANCE_CATS)]
    yr = dict(zip(corpus["arxiv_id"], corpus["year"]))
    lab = lab.assign(year=lab["arxiv_id"].map(yr)).dropna(subset=["year"])
    if lab.empty:
        return pd.DataFrame()
    years = range(int(lab["year"].min()), int(lab["year"].max()) + 1)
    rows = []
    for y in years:
        sel = lab[lab["year"] <= y] if cumulative else lab[lab["year"] == y]
        n = len(sel)
        rows.append({"year": y, "n": n, **{f"{c}_share": (sel["stance"] == c).mean() if n else np.nan for c in STANCE_CATS}})
    return pd.DataFrame(rows)
