"""Tests for `rageblate.stats`: mixed models, multiplicity, power, paired contrasts."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from rageblate import stats


def _simulate_panel(n_questions: int = 60, seed: int = 123) -> pd.DataFrame:
    """Simulated (condition, question) panel with known random intercepts and condition effects."""
    rng = np.random.default_rng(seed)
    q_intercept = rng.normal(0.0, 0.8, size=n_questions)
    difficulty = rng.normal(0.0, 1.0, size=n_questions)
    effects = {"full": 0.0, "control": 0.2, "remove": 1.0}
    rows = []
    for i in range(n_questions):
        for cond, eff in effects.items():
            y = 0.5 + eff + 0.4 * difficulty[i] + q_intercept[i] + rng.normal(0.0, 0.3)
            rows.append(
                {
                    "question_id": f"q{i:02d}",
                    "condition": cond,
                    "difficulty": float(difficulty[i]),
                    "y": float(y),
                }
            )
    return pd.DataFrame(rows)


def test_mixed_effects_recovers_condition_and_fixed_effects():
    df = _simulate_panel(n_questions=60, seed=123)
    res = stats.mixed_effects(df, "y", condition_col="condition", fixed=("difficulty",), reference="full")

    assert res["converged"] is True
    assert res["warning"] is None
    assert res["n_obs"] == 180
    assert res["n_groups"] == 60
    assert list(res["coef"].columns) == ["term", "estimate", "se", "z", "p", "ci_lo", "ci_hi"]

    coef = res["coef"].set_index("term")
    assert coef.loc["condition[T.remove]", "estimate"] == pytest.approx(1.0, abs=0.15)
    assert coef.loc["condition[T.control]", "estimate"] == pytest.approx(0.2, abs=0.15)
    assert coef.loc["difficulty", "estimate"] == pytest.approx(0.4, abs=0.25)
    assert coef.loc["condition[T.remove]", "ci_lo"] <= 1.0 <= coef.loc["condition[T.remove]", "ci_hi"]
    assert coef.loc["condition[T.remove]", "p"] < 1e-6

    assert res["group_var"] > 0
    assert res["resid_var"] > 0
    assert res["icc"] == pytest.approx(res["group_var"] / (res["group_var"] + res["resid_var"]))
    assert res["icc"] > 0.5  # true ICC = 0.8^2 / (0.8^2 + 0.3^2) ≈ 0.88


def test_mixed_effects_boolean_outcome_nans_and_categoricals():
    rng = np.random.default_rng(7)
    n_q = 40
    q_eff = rng.normal(0.0, 0.8, size=n_q)
    rows = []
    for i in range(n_q):
        for cond, shift in (("full", -0.8), ("remove", 0.8)):
            abstained = bool(q_eff[i] + shift + rng.normal(0.0, 0.5) > 0.0)
            rows.append({"question_id": f"q{i}", "snapshot": cond, "abstained": abstained})
    df = pd.DataFrame(rows)
    # Non-contiguous index, unused category, and a few NaN outcomes (nullable boolean)
    df["snapshot"] = pd.Categorical(df["snapshot"], categories=["full", "remove", "unused_level"])
    df["abstained"] = df["abstained"].astype("boolean")
    df.loc[[0, 5], "abstained"] = pd.NA
    df.index = df.index * 3 + 10

    res = stats.mixed_effects(df, "abstained", condition_col="snapshot", reference="full")
    assert res["converged"] is True
    assert res["n_obs"] == 2 * n_q - 2
    assert res["n_groups"] == n_q
    coef = res["coef"].set_index("term")
    assert coef.loc["snapshot[T.remove]", "estimate"] > 0.3


@pytest.mark.parametrize(
    "df,kwargs",
    [
        # Fewer than 2 groups
        (
            pd.DataFrame({"question_id": ["q1", "q1"], "condition": ["a", "b"], "y": [0.1, 0.5]}),
            {},
        ),
        # Fewer than 2 conditions
        (
            pd.DataFrame({"question_id": ["q1", "q2", "q3"], "condition": ["a", "a", "a"], "y": [0.1, 0.2, 0.3]}),
            {},
        ),
        # Empty DataFrame
        (
            pd.DataFrame(columns=["question_id", "condition", "y"]),
            {},
        ),
        # All-NaN outcomes
        (
            pd.DataFrame(
                {
                    "question_id": ["q1", "q1", "q2", "q2"],
                    "condition": ["a", "b", "a", "b"],
                    "y": [np.nan, np.nan, np.nan, np.nan],
                }
            ),
            {},
        ),
        # Missing column
        (
            pd.DataFrame({"question_id": ["q1", "q2"], "condition": ["a", "b"]}),
            {},
        ),
        # Reference not among observed conditions
        (
            pd.DataFrame(
                {
                    "question_id": ["q1", "q1", "q2", "q2"],
                    "condition": ["a", "b", "a", "b"],
                    "y": [0.1, 0.4, 0.2, 0.6],
                }
            ),
            {"reference": "missing"},
        ),
    ],
)
def test_mixed_effects_degenerate_inputs_warn_never_raise(df, kwargs):
    res = stats.mixed_effects(df, "y", **kwargs)
    assert res["coef"] is None
    assert res["converged"] is False
    assert isinstance(res["warning"], str) and len(res["warning"]) > 0
    assert np.isnan(res["icc"])


def test_mixed_effects_constant_outcome_warns_without_raising():
    df = pd.DataFrame(
        {
            "question_id": ["q1", "q1", "q2", "q2", "q3", "q3"],
            "condition": ["a", "b", "a", "b", "a", "b"],
            "y": [0.0] * 6,
        }
    )
    res = stats.mixed_effects(df, "y")
    assert isinstance(res["warning"], str) and len(res["warning"]) > 0


def test_mixed_effects_optimizer_fallback(monkeypatch):
    df = _simulate_panel(n_questions=20, seed=5)
    real_mixedlm = stats.mixedlm
    seen = []

    class Wrapper:
        def __init__(self, inner):
            self._inner = inner

        def fit(self, *args, method=None, **kwargs):
            seen.append(method)
            if method == "lbfgs":
                raise np.linalg.LinAlgError("simulated failure")
            return self._inner.fit(*args, method=method, **kwargs)

    monkeypatch.setattr(stats, "mixedlm", lambda *a, **kw: Wrapper(real_mixedlm(*a, **kw)))
    res = stats.mixed_effects(df, "y", reference="full")
    assert seen == ["lbfgs", "powell"]
    assert res["converged"] is True


def test_adjust_pvalues_holm_and_bh_with_nans():
    # Family size m = 3 (the two NaNs are excluded and stay NaN in place)
    p = [0.01, np.nan, 0.04, 0.03, np.nan]
    # Sorted non-NaN: 0.01, 0.03, 0.04
    # Holm: 3*0.01=0.03, max(0.03, 2*0.03)=0.06, max(0.06, 1*0.04)=0.06
    holm = stats.adjust_pvalues(p, method="holm")
    assert np.isnan(holm[1]) and np.isnan(holm[4])
    assert holm[[0, 2, 3]] == pytest.approx([0.03, 0.06, 0.06])

    # BH: p_(3)=0.04*3/3=0.04, p_(2)=min(0.04, 0.03*3/2)=0.04, p_(1)=min(0.04, 0.01*3/1)=0.03
    bh = stats.adjust_pvalues(p, method="fdr_bh")
    assert np.isnan(bh[1]) and np.isnan(bh[4])
    assert bh[[0, 2, 3]] == pytest.approx([0.03, 0.04, 0.04])

    # Second vector without step-up capping: sorted 0.005, 0.02, 0.20
    p2 = pd.Series([0.20, np.nan, 0.005, 0.02])
    bh2 = stats.adjust_pvalues(p2, method="fdr_bh")
    assert np.isnan(bh2[1])
    assert bh2[[0, 2, 3]] == pytest.approx([0.20, 0.015, 0.03])

    # Empty and all-NaN
    assert len(stats.adjust_pvalues([])) == 0
    assert np.isnan(stats.adjust_pvalues([np.nan, np.nan])).all()


def test_paired_power_null_monotonicity_and_bootstrap():
    # At effect=0, two-sided paired t-test rejects at ~alpha
    p0 = stats.paired_power(diffs_sd=1.0, n_questions=25, effect=0.0, alpha=0.05, n_sim=600, seed=0, test="t")
    assert 0.02 <= p0 <= 0.09

    # Power increases with effect
    p_small = stats.paired_power(1.0, 25, 0.3, n_sim=400, seed=0, test="t")
    p_large = stats.paired_power(1.0, 25, 0.8, n_sim=400, seed=0, test="t")
    assert p0 < p_small < p_large

    # Power increases with n_questions
    p_n8 = stats.paired_power(1.0, 8, 0.5, n_sim=400, seed=0, test="t")
    p_n25 = stats.paired_power(1.0, 25, 0.5, n_sim=400, seed=0, test="t")
    p_n80 = stats.paired_power(1.0, 80, 0.5, n_sim=400, seed=0, test="t")
    assert p_n8 < p_n25 < p_n80

    # Deterministic given the same seed
    assert p_small == stats.paired_power(1.0, 25, 0.3, n_sim=400, seed=0, test="t")

    # Bootstrap branch (small n_sim to stay fast)
    pb_null = stats.paired_power(1.0, 20, 0.0, n_sim=80, seed=1, test="bootstrap")
    pb_big = stats.paired_power(1.0, 20, 1.2, n_sim=80, seed=1, test="bootstrap")
    assert pb_null < 0.2 and pb_big > 0.9

    # Edge cases
    assert np.isnan(stats.paired_power(1.0, 1, 0.5, n_sim=50))
    assert np.isnan(stats.paired_power(np.nan, 20, 0.5, n_sim=50))
    assert stats.paired_power(0.0, 20, 0.0, n_sim=50) == 0.0
    assert stats.paired_power(0.0, 20, 0.2, n_sim=50) == 1.0
    with pytest.raises(ValueError):
        stats.paired_power(1.0, 20, 0.5, test="wilcoxon")


def test_power_curve_and_min_detectable_effect():
    # Generator inputs must not be exhausted after the first n
    curve = stats.power_curve(
        diffs_sd=1.0,
        n_list=(n for n in [10, 30]),
        effects=(e for e in [0.0, 0.5, 1.0]),
        n_sim=300,
        seed=0,
    )
    assert list(curve.columns) == ["n_questions", "effect", "power"]
    assert len(curve) == 6
    c10 = curve[curve["n_questions"] == 10].set_index("effect")["power"]
    c30 = curve[curve["n_questions"] == 30].set_index("effect")["power"]
    assert c10[0.0] < c10[0.5] < c10[1.0]
    assert c10[0.5] < c30[0.5]

    # Minimum detectable effect decreases with n_questions and scales with diffs_sd
    mde_10 = stats.min_detectable_effect(1.0, 10, power=0.8, n_sim=400, seed=0)
    mde_25 = stats.min_detectable_effect(1.0, 25, power=0.8, n_sim=400, seed=0)
    mde_60 = stats.min_detectable_effect(1.0, 60, power=0.8, n_sim=400, seed=0)
    assert mde_10 > mde_25 > mde_60 > 0

    assert stats.paired_power(1.0, 25, mde_25, n_sim=400, seed=0) >= 0.8
    assert stats.paired_power(1.0, 25, mde_25 * 0.5, n_sim=400, seed=0) < 0.8

    mde_25_sd2 = stats.min_detectable_effect(2.0, 25, power=0.8, n_sim=400, seed=0)
    assert mde_25_sd2 == pytest.approx(2.0 * mde_25, rel=0.02)

    assert np.isnan(stats.min_detectable_effect(1.0, 1))
    assert np.isnan(stats.min_detectable_effect(np.nan, 20))
    assert stats.min_detectable_effect(0.0, 20) == 0.0


def test_condition_contrasts_sign_pairing_and_edge_cases():
    ref_vals = {"q1": 0.1, "q2": 0.2, "q3": 0.3, "q4": 0.4, "q5": 0.5, "q6": 0.6}
    higher_diffs = [0.25, 0.30, 0.15, 0.40, 0.20, 0.35]
    lower_diffs = [-0.30, -0.20, -0.25, -0.35, -0.15, -0.25]

    rows = []
    for (q, r), hd, ld in zip(ref_vals.items(), higher_diffs, lower_diffs):
        rows.append({"snapshot": "full", "question_id": q, "score": r})
        rows.append({"snapshot": "higher", "question_id": q, "score": r + hd})
        rows.append({"snapshot": "lower", "question_id": q, "score": r + ld})
        # Exact constant shift (+0.2) over floats that suffer IEEE 754 cancellation (0.3 - 0.1)
        rows.append({"snapshot": "const_shift", "question_id": q, "score": r + 0.2})

    # Unpaired questions and a NaN row that MUST be excluded from pairing
    rows.extend(
        [
            {"snapshot": "full", "question_id": "q_only_full", "score": -100.0},
            {"snapshot": "higher", "question_id": "q_only_higher", "score": 100.0},
            {"snapshot": "full", "question_id": "q_nan", "score": 0.5},
            {"snapshot": "higher", "question_id": "q_nan", "score": np.nan},
            {"snapshot": "one_pair", "question_id": "q1", "score": 0.9},
        ]
    )
    df = pd.DataFrame(rows)

    out = stats.condition_contrasts(
        df,
        outcome="score",
        conditions=["higher", "lower", "const_shift", "one_pair", "absent", "full"],
        reference="full",
        method="holm",
        n_boot=500,
        seed=0,
    )
    assert list(out.columns) == ["condition", "n_pairs", "mean_diff", "ci_lo", "ci_hi", "p", "p_adj"]
    assert "full" not in set(out["condition"])  # reference is skipped

    tab = out.set_index("condition")
    # Pairing excludes q_only_full, q_only_higher, q_nan; sign is (condition - reference)
    assert tab.loc["higher", "n_pairs"] == 6
    assert tab.loc["higher", "mean_diff"] == pytest.approx(np.mean(higher_diffs))
    assert tab.loc["higher", "ci_lo"] <= tab.loc["higher", "mean_diff"] <= tab.loc["higher", "ci_hi"]
    expected_p_hi = sps.ttest_rel(
        [ref_vals[f"q{i}"] + d for i, d in enumerate(higher_diffs, 1)],
        [ref_vals[f"q{i}"] for i in range(1, 7)],
    ).pvalue
    assert tab.loc["higher", "p"] == pytest.approx(expected_p_hi)

    assert tab.loc["lower", "n_pairs"] == 6
    assert tab.loc["lower", "mean_diff"] == pytest.approx(np.mean(lower_diffs))
    assert tab.loc["lower", "mean_diff"] < 0

    # Zero variance -> p is NaN
    assert tab.loc["const_shift", "n_pairs"] == 6
    assert tab.loc["const_shift", "mean_diff"] == pytest.approx(0.2)
    assert np.isnan(tab.loc["const_shift", "p"])

    # Fewer than 2 pairs -> p and CI are NaN
    assert tab.loc["one_pair", "n_pairs"] == 1
    assert tab.loc["one_pair", "mean_diff"] == pytest.approx(0.8)
    assert np.isnan(tab.loc["one_pair", "p"])
    assert np.isnan(tab.loc["one_pair", "ci_lo"]) and np.isnan(tab.loc["one_pair", "ci_hi"])

    # Missing condition -> 0 pairs, NaNs
    assert tab.loc["absent", "n_pairs"] == 0
    assert np.isnan(tab.loc["absent", "mean_diff"]) and np.isnan(tab.loc["absent", "p"])

    # p_adj matches adjust_pvalues across the non-NaN family only
    expected_adj = stats.adjust_pvalues(out["p"].to_numpy(), method="holm")
    np.testing.assert_allclose(out["p_adj"].to_numpy(), expected_adj, equal_nan=True)


def test_condition_contrasts_booleans_and_replicates():
    df = pd.DataFrame(
        [
            # Two replicates per (question, condition) averaged before pairing
            {"condition": "ref", "question_id": "q1", "abstained": False},
            {"condition": "ref", "question_id": "q1", "abstained": False},
            {"condition": "rm", "question_id": "q1", "abstained": True},
            {"condition": "rm", "question_id": "q1", "abstained": False},  # mean = 0.5
            {"condition": "ref", "question_id": "q2", "abstained": False},
            {"condition": "rm", "question_id": "q2", "abstained": True},  # diff = 1.0
            {"condition": "ref", "question_id": "q3", "abstained": True},
            {"condition": "rm", "question_id": "q3", "abstained": True},  # diff = 0.0
        ]
    )
    out = stats.condition_contrasts(df, "abstained", ["rm"], reference="ref", n_boot=300, seed=0)
    row = out.iloc[0]
    assert row["n_pairs"] == 3
    assert row["mean_diff"] == pytest.approx(0.5)
    assert not np.isnan(row["p"])
