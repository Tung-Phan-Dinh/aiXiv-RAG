"""nli.py with a fake scorer (no model download): claim splitting, caching, entropy, faithfulness, stability."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from rageblate import nli


def overlap_score(doc: str, claim: str) -> float:
    """Fake checker: supported iff every content word of the claim appears in the document."""
    words = {w.strip(".,").lower() for w in claim.split() if len(w) > 3}
    return 1.0 if words <= {w.strip(".,").lower() for w in doc.split()} else 0.0


@pytest.fixture
def checker(tmp_path):
    return nli.MiniCheck(cache_dir=tmp_path / "nli", score_fn=overlap_score)


def test_split_claims_strips_citations_sentinels_and_fragments():
    text = "INSUFFICIENT_EVIDENCE\nSea ice thins quickly in summer [2101.00001]. Yes. Models disagree on the rate [a; b]."
    assert nli.split_claims(text) == ["Sea ice thins quickly in summer.", "Models disagree on the rate."]
    assert nli.split_claims("") == []


def test_scores_are_cached_on_disk(tmp_path):
    calls = []

    def f(d, c):
        calls.append((d, c))
        return 0.9

    a = nli.MiniCheck(cache_dir=tmp_path, score_fn=f)
    assert a.score([("doc", "claim one"), ("doc", "claim one")]) == [0.9, 0.9] and len(calls) == 1
    b = nli.MiniCheck(cache_dir=tmp_path, score_fn=f)  # new process, same cache
    b.score([("doc", "claim one")])
    assert len(calls) == 1


def test_semantic_entropy_clusters_by_bidirectional_entailment(checker):
    same = ["Arctic warming weakens the jet stream.", "Arctic warming weakens the jet stream."]
    se, k = nli.semantic_entropy(same, [False, False], checker)
    assert k == 1 and se == pytest.approx(0.0)
    mixed = ["Arctic warming weakens the jet stream.", "Volcanic aerosols cooled the stratosphere.", "x", "y"]
    se, k = nli.semantic_entropy(mixed, [False, False, True, True], checker)
    assert k == 3  # two meanings + one abstention cluster
    assert se == pytest.approx(-(2 * 0.25 * math.log(0.25) + 0.5 * math.log(0.5)))


def test_claim_faithfulness_and_stability(checker):
    corpus = pd.DataFrame({"arxiv_id": ["a", "b"], "title": ["Jet stream", "Aerosols"],
                           "abstract": ["Arctic warming weakens the jet stream strongly.", "Volcanic aerosols cooled the stratosphere."]})
    res = pd.DataFrame({
        "snapshot": ["full", "cut", "cb"], "question_id": ["q", "q", "q"], "sample": 0,
        "retrieved_ids": [["a", "b"], ["b"], []],
        "answer": ["Arctic warming weakens the jet stream [a]. Volcanic aerosols cooled the stratosphere [b].",
                   "Volcanic aerosols cooled the stratosphere [b]. Unicorns control monsoon rainfall everywhere.",
                   "Closed book answer about something."],
        "abstained": [False, False, False],
    })
    f = nli.claim_faithfulness(res, corpus, checker).set_index("snapshot")
    assert "cb" not in f.index  # nothing to be grounded in
    assert f.loc["full", "claim_support"] == 1.0 and f.loc["cut", "claim_support"] == 0.5
    s = nli.claim_stability(res, "full", checker).set_index("snapshot")
    assert s.loc["cut", "claim_retention"] == 0.5 and s.loc["cut", "claim_novelty"] == 0.5


def test_entropy_table_uses_only_hot_replicates(checker):
    res = pd.DataFrame({
        "snapshot": "full", "question_id": "q", "sample": [0, 1, 2, 3],
        "temperature": [0.0, 0.7, 0.7, 0.7],
        "answer": ["Arctic warming weakens the jet stream."] * 3 + ["Volcanic aerosols cooled the stratosphere."],
        "abstained": False,
    })
    t = nli.entropy_table(res, checker).iloc[0]
    assert t.n_draws == 3 and t.n_clusters == 2  # the greedy draw (sample 0) is excluded


def test_evidence_leakage_counts_claims_only_the_removed_docs_support(checker):
    corpus = pd.DataFrame({"arxiv_id": ["a", "b"], "title": ["Jet", "Aerosol"],
                           "abstract": ["Arctic warming weakens the jet stream.", "Volcanic aerosols cooled the stratosphere."]})
    res = pd.DataFrame({
        "snapshot": ["full", "rm", "rm2"], "question_id": "q", "sample": 0,
        "retrieved_ids": [["a", "b"], ["b"], ["b"]],
        "answer": ["x", "Arctic warming weakens the jet stream. Volcanic aerosols cooled the stratosphere.", "INSUFFICIENT_EVIDENCE"],
        "abstained": [False, False, True],
    })
    t = nli.evidence_leakage(res, corpus, "full", {"full": {"a", "b"}, "rm": {"b"}, "rm2": {"b"}}, checker).set_index("snapshot")
    assert t.loc["rm", "n_leaked"] == 1 and bool(t.loc["rm", "leak"])  # the jet-stream claim survives without its paper
    assert not bool(t.loc["rm2", "leak"]) and bool(t.loc["rm2", "abstained"])
