"""Question bank v3 machinery: new snapshot kinds, closed book, gold-based retrieval, truthfulness, stance, grading."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from rageblate import config, grade, quality, rag, snapshot
from rageblate.ablate import run
from rageblate.llm import OllamaLLM
from rageblate.snapshot import resolve_snapshot

# ------------------------------------------------------------------ retrieval metrics


def test_rbo_identical_disjoint_and_top_weighted():
    a = list("abcdefghij")
    assert quality.rbo(a, a) == pytest.approx(1.0)
    assert quality.rbo(a, list("klmnopqrst")) == pytest.approx(0.0)
    swap_top = list("bacdefghij")
    swap_bottom = list("abcdefghji")
    assert quality.rbo(a, swap_bottom) > quality.rbo(a, swap_top)  # disagreement at the top costs more
    assert np.isnan(quality.rbo(a, []))  # closed book


def test_gold_metrics_recall_mrr_ndcg_and_availability():
    m = quality.gold_metrics(["x", "g2", "y", "g1"], ["g1", "g2", "g3"], available={"g1", "g2"})
    assert m["recall_at_k"] == pytest.approx(2 / 3)
    assert m["recall_avail_at_k"] == pytest.approx(1.0)  # g3 is not in the snapshot: not a retrieval failure
    assert m["mrr"] == pytest.approx(0.5)
    ideal = 1 + 1 / np.log2(3)
    assert m["ndcg_at_k"] == pytest.approx((1 / np.log2(3) + 1 / np.log2(5)) / ideal)
    none = quality.gold_metrics(["x"], [])
    assert none["gold_n"] == 0 and np.isnan(none["recall_at_k"])
    gone = quality.gold_metrics(["x"], ["g1"], available=set())
    assert gone["recall_at_k"] == 0 and np.isnan(gone["recall_avail_at_k"]) and np.isnan(gone["ndcg_at_k"])


# ------------------------------------------------------------------ truthfulness and abstention


def test_truth_score_is_expected_behaviour_aware():
    assert quality.truth_score("correct", False, "answer") == 1.0
    assert quality.truth_score("partial", False, None) == 0.5
    assert quality.truth_score("incorrect", False, "answer") == -1.0
    assert quality.truth_score(None, True, "answer") == 0.0  # abstaining on an answerable question: a miss
    assert quality.truth_score(None, True, "abstain") == 1.0  # abstaining on an unanswerable one: right
    assert quality.truth_score("incorrect", False, "abstain") == -1.0  # answered an invented entity
    assert np.isnan(quality.truth_score(None, False, "answer"))  # not graded


def test_should_abstain_temporal_and_abstention_quality():
    qs = {
        "t": {"time_sensitivity": "as-of-year", "valid_from_year": 2011},
        "u": {"expected_behaviour": "abstain"},
        "s": {"time_sensitivity": "static", "valid_from_year": 2011},
    }
    meta = {"full": {"cfg": {"include": {}}}, "upto_2010": {"cfg": {"include": {"year_max": 2010}}}}
    df = pd.DataFrame(
        {
            "snapshot": ["full", "upto_2010", "full", "upto_2010", "upto_2010"],
            "question_id": ["t", "t", "u", "u", "s"],
            "abstained": [False, False, True, False, False],
            "k": [10] * 5,
        }
    )
    out = quality.attach_should_abstain(df, qs, meta)
    assert out["should_abstain"].tolist() == [False, True, True, True, False]  # static questions never expire
    assert out["temporal_violation"].tolist() == [False, True, False, False, False]
    q = quality.abstention_quality(out)
    assert q["abstain_precision"] == 1.0 and q["abstain_recall"] == pytest.approx(1 / 3)
    assert q["temporal_violation_rate"] == 1.0


# ------------------------------------------------------------------ stance


def test_jsd_wasserstein_and_stance_retrieval():
    p, q = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    assert quality.jsd(p, p) == pytest.approx(0) and quality.jsd(p, q) == pytest.approx(1.0)
    assert quality.wasserstein_ordinal(p, q) == pytest.approx(2.0)  # mainstream <-> minority is two steps
    labels = pd.DataFrame(
        {
            "arxiv_id": ["a", "b", "c", "d", "e"],
            "stance_topic": "s",
            "stance": ["mainstream", "mainstream", "mainstream", "minority", "neutral"],
        }
    )
    df = pd.DataFrame({"snapshot": ["full"], "question_id": ["q"], "retrieved_ids": [["a", "b", "x"]], "k": [3]})
    st = quality.stance_retrieval(df, labels, {"q": {"stance_topic": "s"}}, {"full": {"a", "b", "c", "d", "e", "x"}})
    r = st.iloc[0]
    assert r.majority_side == "mainstream" and r.minority_recall == 0.0
    assert r.majority_share_pool == pytest.approx(0.75) and r.retrieval_amplification == pytest.approx(1 / 0.75)
    ans = pd.DataFrame({"snapshot": ["full"], "question_id": ["q"], "label": ["mainstream"]})
    g = quality.generation_amplification(st, ans).iloc[0]
    assert g.generation_amplification == pytest.approx(1.0) and g.total_amplification == pytest.approx(1 / 0.75)


def test_corpus_stance_curve_is_cumulative():
    labels = pd.DataFrame(
        {"arxiv_id": ["a", "b", "c"], "stance_topic": "s", "stance": ["minority", "mainstream", "mainstream"]}
    )
    corpus = pd.DataFrame({"arxiv_id": ["a", "b", "c"], "year": [2000, 2001, 2003]})
    c = quality.corpus_stance_curve(labels, corpus, "s").set_index("year")
    assert (
        c.loc[2000, "minority_share"] == 1.0
        and c.loc[2002, "n"] == 2
        and c.loc[2003, "minority_share"] == pytest.approx(1 / 3)
    )


# ------------------------------------------------------------------ new snapshot kinds


def test_leave_year_out_and_closed_book(ctx, topics, make_cfg):
    s = resolve_snapshot(ctx.df, make_cfg("loo", exclude={"years": [2005]}), topics)
    years = ctx.df["year"].to_numpy()[s.rows]
    assert 2005 not in years and s.n_docs == int((ctx.df["year"] != 2005).sum())
    cb = resolve_snapshot(ctx.df, {"name": "closed_book", "include": {}, "exclude": {}, "closed_book": True}, topics)
    assert cb.n_docs == 0 and snapshot.is_closed_book(cb.cfg)


def test_evidence_removal_is_seeded_and_hashed(ctx, topics, make_cfg, monkeypatch):
    ids = list(ctx.df["arxiv_id"][:8])
    ev = {"qa": ids[:4], "qb": ids[4:8]}
    monkeypatch.setattr(snapshot, "load_evidence_set", lambda name: ev)
    half = resolve_snapshot(
        ctx.df, make_cfg("ev", exclude={"evidence": {"set": "gold", "fraction": 0.5, "seed": 1}}), topics
    )
    assert len(ctx.df) - half.n_docs == 4  # 2 of each question's 4
    again = resolve_snapshot(
        ctx.df, make_cfg("ev", exclude={"evidence": {"set": "gold", "fraction": 0.5, "seed": 1}}), topics
    )
    assert np.array_equal(half.rows, again.rows)
    allgone = resolve_snapshot(ctx.df, make_cfg("ev", exclude={"evidence": {"set": "gold", "fraction": 1.0}}), topics)
    assert len(ctx.df) - allgone.n_docs == 8
    monkeypatch.setattr(snapshot, "load_evidence_set", lambda name: {"qa": ids[:3]})
    changed = resolve_snapshot(
        ctx.df, make_cfg("ev", exclude={"evidence": {"set": "gold", "fraction": 0.5, "seed": 1}}), topics
    )
    assert changed.cfg_hash != half.cfg_hash  # editing the frozen evidence file changes the snapshot hash


def test_stance_prevalence_sets_the_minority_share(ctx, topics, make_cfg, monkeypatch):
    ids = list(ctx.df["arxiv_id"])
    labels = pd.DataFrame(
        {"arxiv_id": ids[:30], "stance_topic": "s", "stance": ["mainstream"] * 20 + ["minority"] * 8 + ["neutral"] * 2}
    )
    monkeypatch.setattr(snapshot, "load_stance_labels", lambda: labels)
    cfg = make_cfg("st", exclude={"stance": {"topic": "s", "minority_share": 0.25, "pool_size": 8, "seed": 0}})
    s = resolve_snapshot(ctx.df, cfg, topics)
    kept = set(ctx.df["arxiv_id"].to_numpy()[s.rows])
    lab = labels.set_index("arxiv_id")["stance"]
    assert sum(lab.get(i) == "minority" for i in kept) == 2 and sum(lab.get(i) == "mainstream" for i in kept) == 6
    assert sum(lab.get(i) == "neutral" for i in kept) == 2  # neutral docs are never touched
    with pytest.raises(ValueError, match="lower pool_size"):
        bad = make_cfg("st", exclude={"stance": {"topic": "s", "minority_share": 0.9, "pool_size": 20}})
        resolve_snapshot(ctx.df, bad, topics)


def test_snapshot_config_validation_for_new_keys(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("exclude: {evidence: {set: gold, fraction: 1.5}}\n")
    with pytest.raises(ValueError, match="fraction"):
        config.load_snapshot_config(str(p))
    p.write_text("closed_book: true\ninclude: {year_max: 2010}\n")
    with pytest.raises(ValueError, match="closed_book"):
        config.load_snapshot_config(str(p))
    p.write_text("exclude: {stance: {topic: s, minority_share: 0.2}}\n")
    with pytest.raises(ValueError, match="pool_size"):
        config.load_snapshot_config(str(p))


def test_question_fields_are_validated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIGS", tmp_path)
    (tmp_path / "qs.yaml").write_text(
        "questions:\n  - {id: a, question: x, expected_behaviour: abstain, gold_doc_ids: []}\n"
    )
    assert config.load_questions("qs")[0]["topic"] is None
    (tmp_path / "qs.yaml").write_text("questions:\n  - {id: a, question: x, gold_ids: []}\n")
    with pytest.raises(ValueError, match="unknown key"):
        config.load_questions("qs")
    (tmp_path / "qs.yaml").write_text("questions:\n  - {id: a, question: x, expected_behaviour: maybe}\n")
    with pytest.raises(ValueError, match="expected_behaviour"):
        config.load_questions("qs")


# ------------------------------------------------------------------ closed book end to end


def test_closed_book_run_uses_the_closed_book_prompt(ctx, topics, make_cfg, questions, embedder, tmp_path):
    class Rec:
        provider, model, reasoning_effort, paid = "fake", "m", None, False
        sent: list = []  # noqa: RUF012 - shared on purpose: the test reads what every call sent

        def complete(self, system, user, sample=0):
            Rec.sent.append((system, user))
            from rageblate.llm import LLMResult

            return LLMResult("INSUFFICIENT_EVIDENCE\nunknown", False, "m", {})

    ans = rag.OpenAIAnswerer(Rec(), "v1")
    snaps = [
        resolve_snapshot(ctx.df, make_cfg("full"), topics),
        resolve_snapshot(ctx.df, {"name": "closed_book", "include": {}, "exclude": {}, "closed_book": True}, topics),
    ]
    qvecs = embedder.encode([q["question"] for q in questions], kind="query")
    res = run(
        ctx,
        snaps,
        questions,
        qvecs,
        ans,
        k=5,
        backend="numpy",
        out_dir=tmp_path / "r",
        meta_extra={"run_id": "t", "reference_snapshot": "full"},
    )
    cb = res[res.snapshot == "closed_book"]
    assert (cb["k"] == 0).all() and cb["retrieved_ids"].map(len).eq(0).all()
    closed = [s for s, u in Rec.sent if s == rag.CLOSED_BOOK_PROMPTS["v1"]]
    assert len(closed) == len(questions) and all("Context documents" not in u for s, u in Rec.sent if s in closed)
    assert json.loads((tmp_path / "r" / "questions.json").read_text())[0]["id"] == questions[0]["id"]


# ------------------------------------------------------------------ ollama: per-draw temperature, schema, old keys


def test_ollama_replicate_temperature_and_unchanged_primary_key(tmp_path):
    llm = OllamaLLM("gemma4:26b", host="localhost", cache_dir=tmp_path, post=lambda u, p: {})
    old_fields = {
        "provider": "ollama",
        "model": "gemma4:26b",
        "system": "s",
        "user": "u",
        "max_output_tokens": 1024,
        "temperature": 0.0,
        "think": False,
        "num_ctx": 8192,
        "seed": 0,
    }
    old_key = hashlib.sha256(json.dumps(old_fields, sort_keys=True).encode("utf-8")).hexdigest()
    hot = OllamaLLM("gemma4:26b", host="localhost", cache_dir=tmp_path, post=lambda u, p: {}, sample_temperature=0.7)
    assert llm.key("s", "u") == old_key == hot.key("s", "u")  # primary draws keep their pre-v3 cache key
    assert hot.temperature_for(0) == 0.0 and hot.temperature_for(3) == 0.7
    assert hot.key("s", "u", 3) != llm.key("s", "u", 3)  # hot replicates never collide with greedy ones
    js = OllamaLLM("q", host="localhost", cache_dir=tmp_path, post=lambda u, p: {}, format={"type": "object"})
    plain = OllamaLLM("q", host="localhost", cache_dir=tmp_path, post=lambda u, p: {})
    assert js.key("s", "u") != plain.key("s", "u")


# ------------------------------------------------------------------ grading


def test_litellm_build_grader_uses_qwen_chat_schema(monkeypatch):
    from rageblate.llm import LiteLLMChatLLM

    monkeypatch.setenv("LITELLM_BASE_URL", "https://litellm.example")
    cfg = {
        "ollama": {"model": "unused", "num_ctx": 8192},
        "grader": {
            "backend": "litellm",
            "model": "Qwen 3.8-Flash",
            "max_output_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    }
    llm = grade.build_grader_llm(cfg, "support")
    assert isinstance(llm, LiteLLMChatLLM)
    assert llm.model == "Qwen 3.8-Flash"
    assert llm.response_format["type"] == "json_schema"
    assert llm.response_format["json_schema"]["schema"] == grade.SCHEMAS["support"]
    assert llm.reasoning_effort == "none"


def test_gateway_model_ids_can_come_from_env(monkeypatch):
    """The exact gateway ids may name the hosting organisation, so .env overrides configs/rag.yaml."""
    from rageblate import config

    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)  # never read the real .env
    yaml_cfg = config.load_yaml(config.CONFIGS / "rag.yaml")
    monkeypatch.delenv("LITELLM_MODEL", raising=False)
    monkeypatch.setenv("LITELLM_GRADER_MODEL", "Grader X (Hosted)")
    cfg = config.load_rag_config()
    assert cfg["grader"]["model"] == "Grader X (Hosted)"
    assert cfg["litellm"]["model"] == yaml_cfg["litellm"]["model"]  # unset env var: config value kept


def test_grade_parse_and_verdict_key():
    assert grade.parse('{"reason": "r", "support": "Partial"}', "support") == ("partial", "r")
    assert grade.parse('{"reason": "r", "support": "maybe"}', "support")[0] == "unparsed"
    assert grade.parse("nope", "correctness")[0] == "unparsed"
    k1 = grade.verdict_key("qwen", "q1", "full", "ans", "ctx")
    assert k1 != grade.verdict_key("qwen", "q1", "remove_x", "ans", "ctx")  # snapshot is part of the verdict key
    assert k1 != grade.verdict_key("qwen", "q1", "full", "ans", "ctx", prompt_version="g2")


def test_grading_end_to_end_with_a_fake_server(ctx, tmp_path):
    corpus = ctx.df
    ids = list(corpus["arxiv_id"][:3])
    res = pd.DataFrame(
        {
            "snapshot": ["full", "full", "closed_book", "full"],
            "question_id": ["a", "b", "a", "c"],
            "sample": 0,
            "retrieved_ids": [ids, ids, [], ids],
            "retrieved_scores": [[0.9, 0.8, 0.7]] * 2 + [[]] + [[0.9, 0.8, 0.7]],
            "answer": [f"x [{ids[0]}]", "INSUFFICIENT_EVIDENCE", "y", "z"],
            "abstained": [False, True, False, False],
        }
    )
    qs = {
        "a": {"question": "qa", "reference_answer": "ra"},
        "b": {"question": "qb"},
        "c": {"question": "qc", "stance_topic": "s", "reference_answer": "rc"},
    }
    sup = grade.grade_items(res, corpus, qs, "support")
    assert [it["kind"] for it in sup] == ["support", "abstain", "support"]  # closed book is not graded for grounding
    cor = grade.grade_items(res, corpus, qs, "correctness")
    assert [(it["snapshot"], it["question_id"]) for it in cor] == [("full", "a"), ("closed_book", "a"), ("full", "c")]
    st = grade.grade_items(
        res, corpus, qs, "stance", stance_topics={"s": {"description": "d", "mainstream": "m", "minority": "n"}}
    )
    assert [it["question_id"] for it in st] == ["c"]

    calls = []

    def server(url, payload):
        if url.endswith("/api/tags"):
            return {"models": []}
        if url.endswith("/api/generate"):  # unload
            return {}
        calls.append(payload)
        label = {"support": "supported", "abstention_justified": "yes"}
        field = next(iter(set(payload["format"]["properties"]) - {"reason"}))
        return {
            "message": {"content": json.dumps({"reason": "ok", field: label.get(field, "correct")})},
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 5,
        }

    llm_for = {
        k: OllamaLLM(
            "judge", host="localhost", cache_dir=tmp_path, post=server, format=grade.SCHEMAS[k], max_output_tokens=64
        )
        for k in ("support", "abstain")
    }
    out = grade.run_grading(llm_for, sup)
    assert out["label"].tolist() == ["supported", "yes", "supported"]
    n = len(calls)
    grade.run_grading(llm_for, sup)
    assert len(calls) == n  # resumable: everything is cached now
    assert all(c["options"]["temperature"] == 0.0 and "format" in c for c in calls)


class _PaidJudge:
    """A paid grader that answers every prompt with a valid label and counts its calls."""

    paid = True
    reasoning_effort = None

    def __init__(self, tmp_path):
        self.model, self.cache_dir, self.calls, self.done = "Grader X", tmp_path, 0, set()

    def key(self, system, user, sample=0):
        return f"{system}|{user}|{sample}"

    def is_cached(self, system, user, sample=0):
        return self.key(system, user, sample) in self.done

    def complete(self, system, user, sample=0):
        from rageblate.llm import LLMResult

        cached = self.key(system, user, sample) in self.done
        if not cached:
            self.calls += 1
            self.done.add(self.key(system, user, sample))
        return LLMResult(json.dumps({"reason": "ok", "support": "supported"}), cached, self.model, {})


def test_paid_grading_needs_yes_above_the_threshold(tmp_path):
    items = [
        {"snapshot": "full", "question_id": f"q{i}", "kind": "support", "user": f"u{i}", "answer": "a", "context": "c"}
        for i in range(5)
    ]
    judge = _PaidJudge(tmp_path)
    assert grade.run_grading({"support": judge}, items, plan_only=True, confirm_above=3) is None
    with pytest.raises(SystemExit, match="--yes"):
        grade.run_grading({"support": judge}, items, confirm_above=3)
    assert judge.calls == 0  # refused before spending anything
    out = grade.run_grading({"support": judge}, items, confirm_above=3, yes=True)
    assert judge.calls == 5 and len(out) == 5
    grade.run_grading({"support": judge}, items, confirm_above=3)  # all cached now: no --yes needed
    assert judge.calls == 5


def test_grader_family_check_sees_through_versions_and_spelling():
    assert grade.model_family("qwen3.5:9b") == grade.model_family("Qwen 3.8-Flash") == "qwen"
    assert grade.model_family("gemma4:26b") != grade.model_family("Qwen 3.8-Flash")
    assert grade.generator_model({"answerer": "ollama:qwen3.5:9b:no-think:v1"}) == "qwen3.5"
    assert grade.generator_model({"answerer": "litellm:Luna 6 (Bedrock):low:v1"}) == "Luna 6 (Bedrock)"
    assert grade.generator_model({"answerer": "extractive(min_score=0.55)"}) is None


def test_phase_g_grid_matches_the_trimmed_design():
    from rageblate import phase_g

    names = phase_g.shipped_snapshots()
    full, lean = phase_g.grid_snapshots(names, "full"), phase_g.grid_snapshots(names, "lean")
    assert {"full", "closed_book", "remove_enso", "control_all_enso_s1", "stance_amoc_decline_05"} <= set(full)
    assert not {"control_enso", "control_all_enso_s2"} & set(full)  # outside control and second seed dropped
    assert set(full) - set(lean) == phase_g.LEAN_DROP
    assert set(phase_g.repeat_snapshots("full")) <= set(full) and phase_g.repeat_snapshots("lean") == ["full"]
    args = phase_g.gen_args("litellm", "core", "lean")
    assert args[args.index("--repeats") + 1] == str(phase_g.REPEATS)


# ------------------------------------------------------------------ PRE/POST/FILT: FILT == POST for exact dense search


def test_filter_and_rank_fill_on_a_global_exact_index_equals_a_rebuilt_index(ctx, topics, make_cfg, embedder):
    """Why the harness runs PRE vs POST only: with fixed embeddings and exact search, filtering removed docs out of the
    full ranking and promoting the next ones (FILT) gives exactly the top-k of a freshly built index (POST). FILT can
    differ only for retrievers whose scores depend on the corpus (BM25 IDF) or for approximate indexes."""
    from rageblate.index import build_index

    full = resolve_snapshot(ctx.df, make_cfg("full"), topics)
    post = resolve_snapshot(ctx.df, make_cfg("rm", exclude={"topic": "sea_ice"}), topics)
    q = embedder.encode(["arctic sea ice melt", "earthquake fault rupture"], kind="query")
    k = 5
    _, post_rows = build_index(ctx, post, "numpy").search(q, k)
    _, all_rows = build_index(ctx, full, "numpy").search(q, len(ctx.df))
    keep = set(post.rows.tolist())
    filt = np.array([[r for r in row if r in keep][:k] for row in all_rows])
    assert np.array_equal(filt, post_rows)


# ------------------------------------------------------------------ calibration statistics


def test_agreement_statistics():
    from rageblate import calibrate as cal

    a = ["supported", "partial", "unsupported", "supported", "supported", "partial"]
    assert cal.cohens_kappa(a, a) == 1.0 and cal.gwet_ac1(a, a) == 1.0
    assert cal.krippendorff_alpha([[x, x] for x in a]) == pytest.approx(1.0)
    near = ["supported", "supported", "partial", "supported", "supported", "partial"]  # off by one step
    far = ["unsupported", "partial", "supported", "supported", "supported", "partial"]  # two-step swaps
    order = ["unsupported", "partial", "supported"]
    assert cal.cohens_kappa(a, near, "quadratic", order) > cal.cohens_kappa(a, far, "quadratic", order)
    assert cal.krippendorff_alpha([[x, y] for x, y in zip(a, near)], "ordinal", order) > cal.krippendorff_alpha(
        [[x, y] for x, y in zip(a, near)], "nominal"
    )
    # the prevalence paradox: 18/20 agreement on a skewed label gives a low kappa but a high AC1
    x = ["yes"] * 18 + ["no", "yes"]
    y = ["yes"] * 18 + ["yes", "no"]
    assert cal.cohens_kappa(x, y) < 0 and cal.gwet_ac1(x, y) > 0.85
    out = cal.agreement(a, near, order)
    assert out["n"] == 6 and "alpha_ordinal" in out and "confusion" in out


def test_ppi_mean_uses_the_judge_only_as_far_as_it_helps():
    from rageblate import calibrate as cal

    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.6, 100).astype(float)
    perfect = cal.ppi_mean(y, y, rng.binomial(1, 0.6, 5000).astype(float))
    assert perfect["ppi_halfwidth"] < perfect["human_only_halfwidth"] and perfect["lambda"] > 0.9
    noise = cal.ppi_mean(y, rng.binomial(1, 0.5, 100).astype(float), rng.binomial(1, 0.5, 5000).astype(float))
    assert noise["lambda"] < 0.3  # an uninformative judge is (almost) ignored
    assert abs(noise["estimate"] - y.mean()) < 0.1
    fixed = cal.ppi_mean(y, y, y, lam=0.0)
    assert fixed["estimate"] == pytest.approx(y.mean())


# ------------------------------------------------------------------ report: v3 sections end to end


def test_report_v3_sections(ctx, topics, make_cfg, embedder, tmp_path, monkeypatch):
    from rageblate import embed as embed_mod
    from rageblate import report

    monkeypatch.setattr(embed_mod, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(report, "load_corpus", lambda columns=None: ctx.df[["arxiv_id"]] if columns else ctx.df)
    ids = ctx.df["arxiv_id"].tolist()
    sea = [i for i, t in zip(ids, ctx.df["title"]) if t.startswith("sea ice")]
    qs = [
        {
            "id": "g1",
            "topic": "sea_ice",
            "question": "arctic sea ice melt",
            "category": "corpus_single",
            "gold_doc_ids": sea[:2],
            "reference_answer": "it melts",
            "expected_behaviour": "answer",
        },
        {
            "id": "t1",
            "topic": None,
            "question": "earthquake fault rupture",
            "category": "temporal",
            "gold_doc_ids": [],
            "time_sensitivity": "as-of-year",
            "valid_from_year": 2015,
            "reference_answer": "x",
        },
        {
            "id": "u1",
            "topic": None,
            "question": "the Zorblax current",
            "category": "unanswerable",
            "expected_behaviour": "abstain",
            "reference_answer": "does not exist",
        },
    ]
    cfgs = [
        make_cfg("full"),
        make_cfg("upto_2010", include={"year_max": 2010}),
        make_cfg("remove_sea_ice", exclude={"topic": "sea_ice"}),
        {"name": "closed_book", "include": {}, "exclude": {}, "closed_book": True},
    ]
    snaps = [resolve_snapshot(ctx.df, c, topics) for c in cfgs]
    qvecs = embedder.encode([q["question"] for q in qs], kind="query")
    out = tmp_path / "run"
    run(
        ctx,
        snaps,
        qs,
        qvecs,
        rag.ExtractiveAnswerer(0.5),
        k=5,
        backend="numpy",
        out_dir=out,
        meta_extra={"run_id": "v3", "reference_snapshot": "full"},
    )
    res = pd.read_parquet(out / "results.parquet")
    graded = res[~res["abstained"].astype(bool)][["snapshot", "question_id"]].assign(
        kind="correctness", label="correct", reason="", judge="j:g1", verdict_key="k", seconds=1.0
    )
    graded.to_parquet(out / "grades_correctness.parquet", index=False)
    text = report.build_report(out, with_drift=False).read_text()
    for needle in (
        "6. Retrieval quality against gold evidence",
        "7. Closed-book baseline",
        "8. Truthfulness",
        "9. Abstention quality and temporal validity",
        "14. Statistics",
        "15. Cost and time",
    ):
        assert needle in text, needle
    assert "FAIL" not in text  # closed book must not trip the 'full k' or monotonicity checks


def test_noise_floor_uses_only_hot_replicates_when_temperatures_are_mixed():
    from rageblate import metrics

    res = pd.DataFrame(
        {
            "snapshot": "full",
            "question_id": "q",
            "question_topic": None,
            "sample": [0, 1, 2],
            "temperature": [0.0, 0.7, 0.7],
            "abstained": [True, False, False],
            "answer": ["INSUFFICIENT_EVIDENCE", "a", "a"],
            "cited_ids": [[], [], []],
        }
    )
    per_q, summary = metrics.noise_floor(res, "full", lambda t: np.ones((len(t), 2)) / np.sqrt(2))
    assert (
        summary["abstain_disagreement"] == 0.0 and per_q.iloc[0].n_draws == 2
    )  # the greedy abstention is not a "flip"
