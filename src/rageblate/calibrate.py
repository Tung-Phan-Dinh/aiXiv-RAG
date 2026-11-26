"""Judge calibration (Phase F): blind labelling sheets, agreement statistics, and PPI++ estimates.

    aixiv-rag calibrate sheet --run <id> --task support --n 150 --double 30   # blind sheets for a human
    aixiv-rag calibrate score --run <id> --task support                       # human-human and judge-human agreement
    aixiv-rag calibrate score --run <id> --task support --reference <csv>     # also against a reference judge

Sheets (runs/<id>/calibration/):
  sheet_<task>_A.csv     every sampled item, with an empty `label` column. NO judge output appears in it (blind).
  sheet_<task>_B.csv     the double-label subset, shuffled differently, for a second pass / second person.
  key_<task>.csv         item_id -> (snapshot, question_id, stratum, inclusion probability), for scoring and PPI.

Sampling: items are DISTINCT (question, retrieved ids, answer) triples (identical cells in many snapshots are labelled
once), drawn stratified by (snapshot kind x question category x judged/abstained) with proportional-plus-floor
allocation; each item's inclusion probability is recorded so estimates stay unbiased (PPI with weights).

Agreement (`agreement()`): percent agreement, Cohen's kappa (nominal), quadratic-weighted kappa and Krippendorff's alpha
(ordinal, for the 3-level support label), Gwet's AC1 (robust to the prevalence paradox), the confusion matrix, and
rho^2 between human and judge scores (if rho^2 < 0.2 the judge adds little to PPI; >= 0.4 it helps; Arawjo 2026).
`ppi_mean()` is power-tuned PPI++ (Angelopoulos et al. 2023, arXiv:2311.01453) for a mean with a normal CI.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import RUNS

ORDINAL = {"supported": 2, "partial": 1, "unsupported": 0, "correct": 2, "incorrect": 0, "yes": 1, "no": 0}
SCORE = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0, "correct": 1.0, "incorrect": 0.0, "yes": 1.0, "no": 0.0,
         "mainstream": 1.0, "balanced": 0.5, "minority": 0.0, "no_position": np.nan}


# ------------------------------------------------------------------------------------------- agreement statistics


def cohens_kappa(a, b, weights: str | None = None, categories: list | None = None) -> float:
    """Cohen's kappa; weights=None (nominal), 'linear' or 'quadratic' (ordinal categories, in the given order)."""
    a, b = list(a), list(b)
    if not a:
        return np.nan
    cats = categories or sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    i, j = np.indices((k, k))
    if weights is None:
        w = (i != j).astype(float)
    elif weights == "linear":
        w = np.abs(i - j) / max(1, k - 1)
    else:
        w = ((i - j) / max(1, k - 1)) ** 2
    den = (w * exp).sum()
    return float("nan") if den == 0 else float(1 - (w * obs).sum() / den)


def gwet_ac1(a, b) -> float:
    """Gwet's AC1 for two raters, nominal: (pa - pe) / (1 - pe), pe = sum_k pi_k (1 - pi_k) / (q - 1)."""
    a, b = list(a), list(b)
    if not a:
        return np.nan
    cats = sorted(set(a) | set(b))
    q = len(cats)
    pa = float(np.mean([x == y for x, y in zip(a, b)]))
    if q < 2:
        return 1.0 if pa == 1 else np.nan
    pi = np.array([(a.count(c) + b.count(c)) / (2 * len(a)) for c in cats])
    pe = float((pi * (1 - pi)).sum() / (q - 1))
    return float((pa - pe) / (1 - pe)) if pe < 1 else np.nan


def krippendorff_alpha(units: list[list], level: str = "nominal", order: list | None = None) -> float:
    """Krippendorff's alpha. `units` = per item, the labels given by however many coders labelled it (missing ok).
    level 'nominal' or 'ordinal' (order = category list, low to high)."""
    units = [[v for v in u if v is not None and not (isinstance(v, float) and np.isnan(v))] for u in units]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return np.nan
    cats = order or sorted({v for u in units for v in u})
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    o = np.zeros((k, k))
    for u in units:
        m = len(u)
        for x in range(m):
            for y in range(m):
                if x != y:
                    o[idx[u[x]], idx[u[y]]] += 1.0 / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if level == "nominal":
        d = 1 - np.eye(k)
    else:  # ordinal metric from the marginals (Krippendorff 2011)
        d = np.zeros((k, k))
        for c in range(k):
            for e in range(k):
                lo, hi = min(c, e), max(c, e)
                d[c, e] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    do = (o * d).sum() / n
    de = (np.outer(n_c, n_c) * d).sum() / (n * (n - 1))
    return float(1 - do / de) if de > 0 else np.nan


def agreement(a, b, ordinal_order: list | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """The reliability bundle for two label vectors (aligned, same items)."""
    a, b = [str(x) for x in a], [str(x) for x in b]
    out = {"n": len(a), "agreement": float(np.mean([x == y for x, y in zip(a, b)])) if a else np.nan,
           "kappa": cohens_kappa(a, b), "ac1": gwet_ac1(a, b),
           "alpha_nominal": krippendorff_alpha([[x, y] for x, y in zip(a, b)])}
    if ordinal_order:
        out["kappa_quadratic"] = cohens_kappa(a, b, "quadratic", ordinal_order)
        out["alpha_ordinal"] = krippendorff_alpha([[x, y] for x, y in zip(a, b)], "ordinal", ordinal_order)
    sa, sb = np.array([SCORE.get(x, np.nan) for x in a]), np.array([SCORE.get(x, np.nan) for x in b])
    ok = ~(np.isnan(sa) | np.isnan(sb))
    out["rho2"] = float(np.corrcoef(sa[ok], sb[ok])[0, 1] ** 2) if ok.sum() > 2 and sa[ok].std() > 0 and sb[ok].std() > 0 else np.nan
    if len(a) >= 5:  # bootstrap interval for kappa over items
        rng = np.random.default_rng(seed)
        ks = []
        for _ in range(n_boot):
            ix = rng.integers(0, len(a), len(a))
            ks.append(cohens_kappa([a[i] for i in ix], [b[i] for i in ix]))
        ks = np.array([k for k in ks if not np.isnan(k)])
        out["kappa_lo"], out["kappa_hi"] = (float(np.quantile(ks, 0.025)), float(np.quantile(ks, 0.975))) if len(ks) else (np.nan, np.nan)
    cats = ordinal_order or sorted(set(a) | set(b))
    out["confusion"] = pd.crosstab(pd.Series(a, name="human"), pd.Series(b, name="judge")).reindex(index=cats, columns=cats, fill_value=0).to_dict()
    return out


# ------------------------------------------------------------------------------------------- PPI++


def ppi_mean(y_lab, f_lab, f_unlab, w_lab=None, lam: float | None = None, level: float = 0.95) -> dict:
    """Prediction-powered estimate of E[Y] from n human labels y (with judge scores f on the same items) and N judge
    scores on unlabelled items. Power-tuned lambda (PPI++): lam* = Cov(y, f) / ((1 + n/N) Var(f)), clipped to [0, 1].
    theta = lam * mean(f_unlab) + mean(y - lam f_lab);  var = lam^2 Var(f_unlab)/N + Var(y - lam f)/n.
    Optional weights w_lab (inverse inclusion probabilities, normalised) for stratified samples."""
    from scipy.stats import norm

    y, f, fu = (np.asarray(v, float) for v in (y_lab, f_lab, f_unlab))
    ok = ~(np.isnan(y) | np.isnan(f))
    y, f = y[ok], f[ok]
    w = np.ones(len(y)) if w_lab is None else np.asarray(w_lab, float)[ok]
    w = w / w.mean()
    fu = fu[~np.isnan(fu)]
    n, N = len(y), len(fu)
    if n < 2 or N < 2:
        return {"estimate": np.nan, "lo": np.nan, "hi": np.nan, "lambda": np.nan, "n": n, "N": N}
    if lam is None:
        vf = np.var(f, ddof=1)
        lam = float(np.clip(np.cov(y, f, aweights=w)[0, 1] / ((1 + n / N) * vf), 0, 1)) if vf > 0 else 0.0
    rect = w * (y - lam * f)
    theta = lam * fu.mean() + rect.mean()
    se = np.sqrt(lam**2 * fu.var(ddof=1) / N + rect.var(ddof=1) / n)
    z = norm.ppf(0.5 + level / 2)
    classical_se = np.sqrt(np.var(w * y, ddof=1) / n)
    return {"estimate": float(theta), "lo": float(theta - z * se), "hi": float(theta + z * se), "lambda": lam,
            "n": n, "N": N, "human_only": float(np.average(y, weights=w)), "human_only_halfwidth": float(z * classical_se),
            "ppi_halfwidth": float(z * se)}


# ------------------------------------------------------------------------------------------- sheets


def _kind_map(run_dir: Path) -> dict[str, str]:
    from .metrics import snapshot_kind

    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return {n: ("closed_book" if s["cfg"].get("closed_book") else snapshot_kind(s["cfg"])) for n, s in meta["snapshots"].items()}


def make_sheets(run_dir: Path, task: str, n: int = 150, n_double: int = 30, seed: int = 0, floor: int = 4) -> dict:
    """Write blind sheets A (all items) and B (double-label subset) plus the key. Returns counts per stratum."""
    from .data import load_corpus
    from .grade import grade_items, load_stance_topics, run_questions

    res = pd.read_parquet(run_dir / "results.parquet")
    qs = run_questions(run_dir)
    items = pd.DataFrame(grade_items(res, load_corpus(), qs, task, stance_topics=load_stance_topics() if task == "stance" else None))
    if items.empty:
        raise SystemExit(f"no items for task {task!r} in {run_dir.name}")
    kinds = _kind_map(run_dir)
    items["stratum"] = (items["snapshot"].map(kinds).fillna("other") + "|" +
                        items["question_id"].map(lambda q: (qs.get(q) or {}).get("category") or "synthesis") + "|" + items["kind"])
    distinct = items.drop_duplicates(["question_id", "user"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    sizes = distinct.groupby("stratum").size()
    alloc = (sizes / sizes.sum() * n).round().astype(int).clip(lower=floor)
    alloc = np.minimum(alloc, sizes)
    while alloc.sum() > n and (alloc > floor).any():  # trim the largest strata back to n
        alloc[alloc.idxmax()] -= 1
    parts = []
    for s, k in alloc.items():
        g = distinct[distinct["stratum"] == s]
        pick = g.iloc[rng.choice(len(g), size=int(k), replace=False)].copy()
        pick["inclusion_prob"] = k / len(g)
        parts.append(pick)
    sample = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    sample["item_id"] = [f"{task[:3]}-{i:03d}" for i in range(len(sample))]
    out = run_dir / "calibration"
    out.mkdir(exist_ok=True)
    allowed = {"support": "supported/partial/unsupported", "abstain": "yes/no", "correctness": "correct/partial/incorrect",
               "stance": "mainstream/minority/balanced/no_position"}
    sheet = pd.DataFrame({"item_id": sample["item_id"], "task": sample["kind"], "allowed": sample["kind"].map(allowed),
                          "prompt": sample["user"], "label": "", "note": ""})
    sheet.to_csv(out / f"sheet_{task}_A.csv", index=False)
    dbl = sheet.sample(n=min(n_double, len(sheet)), random_state=seed + 1)
    dbl.to_csv(out / f"sheet_{task}_B.csv", index=False)
    sample[["item_id", "snapshot", "question_id", "kind", "stratum", "inclusion_prob"]].to_csv(out / f"key_{task}.csv", index=False)
    (out / f"README_{task}.md").write_text(_instructions(task), encoding="utf-8")
    return {"n_items": len(sheet), "n_double": len(dbl), "n_distinct_pool": len(distinct), "strata": alloc.to_dict()}


def _instructions(task: str) -> str:
    from .grade import SYSTEMS

    body = SYSTEMS["support"] + "\n\n---\nAbstention items:\n" + SYSTEMS["abstain"] if task == "support" else SYSTEMS[task]
    return (f"# Labelling instructions ({task})\n\nFill the `label` column of sheet_{task}_A.csv with one of the values in "
            "`allowed`. Do not look at judge output. Use `note` for anything odd. Label sheet B on a different day (or ask "
            "a second person): it repeats a subset in a different order, for human-human agreement.\n\n"
            "The rubric is the one the judge gets, word for word:\n\n" + body + "\n")


def score(run_dir: Path, task: str, reference: Path | None = None) -> dict:
    """Agreement of: human A vs human B (overlap), judge vs human A, and optionally a reference judge vs human A."""
    cal = run_dir / "calibration"
    key = pd.read_csv(cal / f"key_{task}.csv")
    a = pd.read_csv(cal / f"sheet_{task}_A.csv", dtype=str).fillna("")
    a = a[a["label"].str.strip() != ""].assign(label=lambda d: d["label"].str.strip().str.lower())
    out: dict = {"task": task, "n_labelled": len(a)}
    order = {"support": ["unsupported", "partial", "supported"], "correctness": ["incorrect", "partial", "correct"]}.get(task)
    bpath = cal / f"sheet_{task}_B.csv"
    if bpath.exists():
        b = pd.read_csv(bpath, dtype=str).fillna("")
        b = b[b["label"].str.strip() != ""].assign(label=lambda d: d["label"].str.strip().str.lower())
        m = a.merge(b, on="item_id", suffixes=("_a", "_b"))
        if len(m):
            out["human_human"] = agreement(m["label_a"], m["label_b"], order)
    gpath = run_dir / f"grades_{task}.parquet"
    if gpath.exists() and len(a):
        g = pd.read_parquet(gpath)
        j = a.merge(key, on="item_id").merge(g[["snapshot", "question_id", "label"]].rename(columns={"label": "judge"}),
                                             on=["snapshot", "question_id"])
        for kind, sub in j.groupby("kind"):
            out[f"judge_human_{kind}"] = agreement(sub["label"], sub["judge"], order if kind != "abstain" else None)
    if reference is not None and Path(reference).exists() and len(a):
        r = pd.read_csv(reference, dtype=str)
        jr = a.merge(r[["item_id", "label"]].rename(columns={"label": "ref"}), on="item_id")
        out["reference_human"] = agreement(jr["label"], jr["ref"].str.lower(), order)
    (cal / f"agreement_{task}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Blind labelling sheets and judge calibration.")
    parser.add_argument("action", choices=["sheet", "score"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--task", choices=["support", "correctness", "stance"], required=True)
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--double", type=int, default=30)
    parser.add_argument("--reference", help="CSV with item_id,label from a reference judge (scored against human A)")
    args = parser.parse_args(argv)
    run_dir = Path(args.run) if Path(args.run).is_dir() else RUNS / args.run
    if args.action == "sheet":
        print(json.dumps(make_sheets(run_dir, args.task, args.n, args.double), indent=2, default=str))
    else:
        print(json.dumps(score(run_dir, args.task, Path(args.reference) if args.reference else None), indent=2, default=str))


if __name__ == "__main__":
    main()
