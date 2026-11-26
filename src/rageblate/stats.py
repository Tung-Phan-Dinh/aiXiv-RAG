"""Inference helpers that sit next to the bootstrap in `metrics.py`.

The ablation table has one row per (snapshot, question). Rows that share a question are not
independent: some questions are simply harder, abstain more, drift more. These helpers account for
that, and say how much the design could ever detect:

  * `mixed_effects`        linear mixed model, random intercept per question, condition as fixed effect;
  * `condition_contrasts`  paired mean difference of each condition vs a reference, with a bootstrap CI,
                           a paired t-test and a multiplicity-adjusted p across the family;
  * `adjust_pvalues`       Holm / Benjamini-Hochberg, NaN-safe;
  * `paired_power`, `power_curve`, `min_detectable_effect`
                           simulated power of the paired design (what effect is detectable with N questions).

Everything is a small pure function over numpy / pandas, tolerant of NaN. Nothing here imports FAISS or
torch (see AGENTS.md, invariant 5).
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.formula.api import mixedlm
from statsmodels.stats.multitest import multipletests

from .metrics import bootstrap_ci

_FIT_METHODS = ("lbfgs", "powell", "nm")


def _q(name: str) -> str:
    """Quote a column name for a patsy formula, so odd names (spaces, dots, keywords) still work."""
    return f'Q("{name}")'


def _no_model(formula: str, n_obs: int, n_groups: int, warning: str) -> dict:
    """The shape of a failed `mixed_effects` result: a warning and no coefficients, never an exception."""
    return {
        "coef": None,
        "n_obs": n_obs,
        "n_groups": n_groups,
        "converged": False,
        "group_var": np.nan,
        "resid_var": np.nan,
        "icc": np.nan,
        "formula": formula,
        "warning": warning,
    }


def mixed_effects(
    df: pd.DataFrame,
    outcome: str,
    condition_col: str = "condition",
    fixed: Sequence[str] = (),
    reference: str | None = None,
    group: str = "question_id",
) -> dict:
    """Linear mixed model  outcome ~ C(condition, Treatment(reference)) + fixed...  with a random
    intercept per `group` (question), fitted by REML.

    Why: the same question appears under every condition, so a plain regression would treat repeated
    measurements of one question as independent and understate the uncertainty. The random intercept
    absorbs the question's baseline difficulty; the condition coefficients are then effects relative
    to `reference` (default: the first level in sorted order).

    A boolean outcome (e.g. `abstained`) is cast to float 0/1, i.e. this is a LINEAR PROBABILITY MODEL:
    coefficients are differences in rate, and the Gaussian errors are only approximately right. Fine
    for a screen, not for rates near 0 or 1. Rows with NaN in the outcome, condition, group or any fixed
    column are dropped.

    Optimiser: lbfgs, then powell, then nm if the previous one did not converge (or raised). The first
    converged fit is used; if none converges the last fit is returned with `converged=False` and a
    warning. Never raises on bad input: fewer than 2 groups or 2 conditions gives a `warning` and no
    `coef`.

    Returns a dict: coef (DataFrame term/estimate/se/z/p/ci_lo/ci_hi), n_obs, n_groups, converged,
    group_var, resid_var, icc (group_var / (group_var + resid_var)), formula, warning (str or None).
    Condition terms are named `<condition_col>[T.<level>]`.
    """
    fixed = [fixed] if isinstance(fixed, str) else list(fixed)
    fixed = [f for f in dict.fromkeys(fixed) if f != condition_col]
    needed = [outcome, condition_col, group, *fixed]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        return _no_model("", 0, 0, f"missing column(s): {missing}")

    cols = list(dict.fromkeys(needed))
    work = df[cols].copy()
    if work[outcome].dtype == bool or pd.api.types.is_bool_dtype(work[outcome]):
        work[outcome] = work[outcome].astype(float)
    work[outcome] = pd.to_numeric(work[outcome], errors="coerce")
    work.loc[~np.isfinite(work[outcome]), outcome] = np.nan
    work = work.dropna(subset=cols).reset_index(drop=True)
    for col in (condition_col, *fixed):
        if isinstance(work[col].dtype, pd.CategoricalDtype):
            work[col] = work[col].cat.remove_unused_categories()

    levels = sorted(work[condition_col].unique(), key=str)
    ref = reference if reference is not None else (levels[0] if levels else None)
    if hasattr(ref, "item"):
        ref = ref.item()
    cond_term = f"C({_q(condition_col)}, Treatment(reference={ref!r}))"
    formula = " ~ ".join([_q(outcome), " + ".join([cond_term, *(_q(f) for f in fixed)])])
    n_obs, n_groups = len(work), work[group].nunique()

    if n_groups < 2:
        return _no_model(formula, n_obs, n_groups, f"need at least 2 groups ({group}); got {n_groups}")
    if len(levels) < 2:
        return _no_model(formula, n_obs, n_groups, f"need at least 2 conditions; got {len(levels)}")
    if ref not in levels:
        return _no_model(formula, n_obs, n_groups, f"reference {ref!r} not among the conditions {levels}")

    fit, caught, last_error = None, [], None
    for method in _FIT_METHODS:
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                res = mixedlm(formula, work, groups=work[group]).fit(reml=True, method=method)
            caught = [str(x.message) for x in w]
        except Exception as exc:  # noqa: BLE001 - LinAlgError, singular fits, patsy errors: try the next optimiser
            last_error = f"{method}: {type(exc).__name__}: {exc}"
            continue
        fit = res
        if res.converged:
            break
    if fit is None:
        return _no_model(formula, n_obs, n_groups, f"model could not be fitted ({last_error})")

    names = list(fit.fe_params.index)
    with warnings.catch_warnings(record=True) as w_post:
        warnings.simplefilter("always")
        ci = fit.conf_int().loc[names]
        tvals = fit.tvalues[names].to_numpy()
        pvals = fit.pvalues[names].to_numpy()
    caught.extend(str(x.message) for x in w_post)
    prefix = re.compile(re.escape(cond_term) + r"\[T\.(.*)\]$")
    terms = [prefix.sub(lambda m: f"{condition_col}[T.{m.group(1)}]", n) for n in names]
    for f in fixed:  # undo the Q("...") quoting in the displayed term names
        terms = [t.replace(_q(f), f) for t in terms]
    coef = pd.DataFrame(
        {
            "term": terms,
            "estimate": fit.fe_params.to_numpy(),
            "se": fit.bse_fe.to_numpy(),
            "z": tvals,
            "p": pvals,
            "ci_lo": ci.iloc[:, 0].to_numpy(),
            "ci_hi": ci.iloc[:, 1].to_numpy(),
        }
    )
    group_var = float(fit.cov_re.iloc[0, 0])
    resid_var = float(fit.scale)
    total = group_var + resid_var
    notes = []
    if not fit.converged:
        notes.append("did not converge with any optimiser (" + "/".join(_FIT_METHODS) + ")")
    if group_var <= 1e-10:
        notes.append("group variance estimated at the boundary (0)")
    notes += [m for m in dict.fromkeys(caught) if m]
    return {
        "coef": coef,
        "n_obs": n_obs,
        "n_groups": n_groups,
        "converged": bool(fit.converged),
        "group_var": group_var,
        "resid_var": resid_var,
        "icc": group_var / total if total > 0 else np.nan,
        "formula": formula,
        "warning": "; ".join(notes) if notes else None,
    }


def adjust_pvalues(p, method: str = "holm") -> np.ndarray:
    """Multiplicity-adjusted p-values (`holm` = family-wise error, `fdr_bh` = false discovery rate;
    any `multipletests` method works). NaNs stay NaN and are NOT counted in the family size."""
    arr = np.asarray(p, dtype=float)
    out = np.full(arr.shape, np.nan)
    ok = ~np.isnan(arr)
    if ok.any():
        out[ok] = multipletests(arr[ok], method=method)[1]
    return out


# ------------------------------------------------------------------ power


def paired_power(
    diffs_sd: float,
    n_questions: int,
    effect: float,
    alpha: float = 0.05,
    n_sim: int = 2000,
    seed: int = 0,
    test: str = "t",
) -> float:
    """Simulated power of the paired design.

    Draw `n_questions` paired differences ~ Normal(effect, diffs_sd), test H0: mean = 0 two-sided and
    return the share of simulations that reject. `test="t"` is a one-sample t-test on the differences
    (= the paired t-test); `test="bootstrap"` rejects when the (1 - alpha) percentile-bootstrap CI of the
    mean (1000 resamples) excludes 0, which is what the report's intervals do.

    The standard normal draws depend only on `seed`, so different `effect` values share them (common
    random numbers): power is then a smooth, monotone function of effect, which keeps `power_curve` and
    the bisection in `min_detectable_effect` free of simulation jitter. `diffs_sd` is the standard
    deviation of the per-question paired differences (get it from a pilot / the existing contrasts).
    NaN when fewer than 2 questions.
    """
    if test not in ("t", "bootstrap"):
        raise ValueError(f"test must be 't' or 'bootstrap', got {test!r}")
    n = int(n_questions)
    if (
        n < 2
        or n_sim < 1
        or not np.isfinite(diffs_sd)
        or diffs_sd < 0
        or not np.isfinite(effect)
        or not np.isfinite(alpha)
        or not (0.0 <= alpha <= 1.0)
    ):
        return float("nan")
    if diffs_sd == 0:  # no spread: the mean is exactly `effect`, so it is either always or never nonzero
        return float(effect != 0)
    rng = np.random.default_rng(seed)
    diffs = effect + diffs_sd * rng.standard_normal((n_sim, n))
    if test == "t":
        with np.errstate(all="ignore"):
            p = sps.ttest_1samp(diffs, 0.0, axis=1).pvalue
        return float(np.mean(p < alpha))
    n_boot = 1000
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    rejected = 0
    for row in diffs:
        means = row[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
        lo, hi = np.quantile(means, [lo_q, hi_q])
        rejected += bool(lo > 0 or hi < 0)
    return rejected / n_sim


def power_curve(
    diffs_sd: float,
    n_list: Iterable[int],
    effects: Iterable[float],
    alpha: float = 0.05,
    n_sim: int = 2000,
    seed: int = 0,
    test: str = "t",
) -> pd.DataFrame:
    """Power over a grid: one row per (n_questions, effect), columns n_questions, effect, power."""
    n_vals = [int(n) for n in n_list]
    eff_vals = [float(e) for e in effects]
    rows = [
        {
            "n_questions": n,
            "effect": e,
            "power": paired_power(diffs_sd, n, e, alpha=alpha, n_sim=n_sim, seed=seed, test=test),
        }
        for n in n_vals
        for e in eff_vals
    ]
    return pd.DataFrame(rows, columns=["n_questions", "effect", "power"])


def min_detectable_effect(
    diffs_sd: float,
    n_questions: int,
    power: float = 0.8,
    alpha: float = 0.05,
    n_sim: int = 2000,
    seed: int = 0,
    test: str = "t",
    tol: float = 1e-3,
    max_iter: int = 40,
) -> float:
    """Smallest positive effect reaching `power`, by bisection on `paired_power`.

    The upper bound starts at one standard error and doubles until the power target is met; the answer
    is within `tol * diffs_sd` of the simulated threshold. Returns 0.0 when `diffs_sd` is 0, NaN when
    n_questions < 2 or the target is not reachable (e.g. power >= 1 with a finite simulation).
    """
    if test not in ("t", "bootstrap"):
        raise ValueError(f"test must be 't' or 'bootstrap', got {test!r}")
    n = int(n_questions)
    if (
        n < 2
        or n_sim < 1
        or not np.isfinite(diffs_sd)
        or diffs_sd < 0
        or not np.isfinite(power)
        or not (0.0 < power <= 1.0)
        or not np.isfinite(alpha)
        or not (0.0 < alpha < 1.0)
    ):
        return float("nan")
    if diffs_sd == 0:
        return 0.0

    def pw(e: float) -> float:
        return paired_power(diffs_sd, n, e, alpha=alpha, n_sim=n_sim, seed=seed, test=test)

    if pw(0.0) >= power:
        return 0.0

    lo, hi = 0.0, diffs_sd / np.sqrt(n)
    for _ in range(30):
        if pw(hi) >= power:
            break
        lo, hi = hi, hi * 2
    else:
        return float("nan")
    for _ in range(max_iter):
        if hi - lo <= tol * diffs_sd:
            break
        mid = (lo + hi) / 2
        if pw(mid) >= power:
            hi = mid
        else:
            lo = mid
    return float(hi)


# ------------------------------------------------------------------ contrasts


def condition_contrasts(
    df: pd.DataFrame,
    outcome: str,
    conditions: Iterable[str],
    reference: str,
    group: str = "question_id",
    method: str = "holm",
    condition_col: str | None = None,
    n_boot: int = 4000,
    seed: int = 0,
) -> pd.DataFrame:
    """Each condition vs `reference`, paired by `group` (question).

    mean_diff = mean over shared questions of (outcome[condition] - outcome[reference]); POSITIVE means
    the condition scored higher. Only questions with a (non-NaN) value in BOTH are used, so a question
    missing from one condition is excluded from that contrast. Where a question has several rows per
    condition (replicates), they are averaged first. The CI is `metrics.bootstrap_ci` over the paired
    differences; p is a paired t-test (`scipy.stats.ttest_rel`; NaN with fewer than 2 pairs or zero
    variance of the differences); p_adj is `adjust_pvalues` across all contrasts in this call.
    The condition is read from `condition_col`, default: a `condition` column if present, else
    `snapshot`. The reference, if listed in `conditions`, is skipped. Booleans are treated as 0/1.
    """
    snapshot_col = condition_col or ("condition" if "condition" in df.columns else "snapshot")
    work = df[[snapshot_col, group, outcome]].copy()
    if work[outcome].dtype == bool or pd.api.types.is_bool_dtype(work[outcome]):
        work[outcome] = work[outcome].astype(float)
    work[outcome] = pd.to_numeric(work[outcome], errors="coerce")
    work.loc[~np.isfinite(work[outcome]), outcome] = np.nan
    wide = work.groupby([group, snapshot_col], observed=True)[outcome].mean().unstack(snapshot_col)
    ref_vals = wide[reference] if reference in wide else pd.Series(dtype=float)

    rows = []
    for cond in conditions:
        if cond == reference:
            continue
        if cond in wide and len(ref_vals):
            both = pd.concat([wide[cond], ref_vals], axis=1, keys=["c", "r"]).dropna()
            diffs = (both["c"] - both["r"]).to_numpy()
            a, b = both["c"].to_numpy(), both["r"].to_numpy()
        else:
            diffs, a, b = np.array([]), np.array([]), np.array([])
        n = len(diffs)
        mean, lo, hi = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
        if n < 2:
            p = np.nan
        else:
            scale = float(max(np.max(np.abs(a)), np.max(np.abs(b))))
            if np.ptp(diffs) <= 1e-12 * scale:
                p = np.nan
            else:
                p = float(sps.ttest_rel(a, b).pvalue)
        rows.append({"condition": cond, "n_pairs": n, "mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "p": p})

    out = pd.DataFrame(rows, columns=["condition", "n_pairs", "mean_diff", "ci_lo", "ci_hi", "p"])
    out["p_adj"] = adjust_pvalues(out["p"].to_numpy(), method=method)
    return out
