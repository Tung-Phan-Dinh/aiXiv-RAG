"""A non-LLM second signal: claim-level grounding with MiniCheck, plus semantic entropy and claim stability.

    aixiv-rag nli --run <id>                 # writes runs/<id>/nli_claims.parquet, nli_entropy.parquet, nli_stability.parquet

Model: MiniCheck-RoBERTa-Large (Tang, Laban & Durrett, EMNLP 2024; lytang/MiniCheck-RoBERTa-Large, MIT on the model
card), a 355M-parameter grounding checker. Re-implemented here from the authors' inference code, so no extra package:
input = `document </s> claim`, documents packed into ~400-token sentence chunks (no overlap), score = max over
chunks of P(supported) (label index 1), supported if > 0.5. It is small enough to run on Apple MPS (or CPU) next to
nothing else, and it is NOT an LLM, so its errors are not the judge's errors (disagreements are flagged in the report).

Four outputs:
  claims     each answered cell's answer is split into sentence claims (citations stripped); each claim is checked
             against the concatenated retrieved abstracts. claim_support = supported claims / claims.
  entropy    semantic entropy (Kuhn et al. 2023; Farquhar et al., Nature 2024) over the T > 0 replicate draws of one
             prompt: draws are clustered by bidirectional entailment (A entails B and B entails A, every claim of each
             supported by the other), abstentions form their own cluster, SE = -sum_c p_c log p_c (discrete, natural log).
  stability  between each snapshot's primary answer and the reference answer: claim_retention = share of reference
             claims the snapshot answer still supports; claim_novelty = share of snapshot claims the reference does not.
  leakage    the PRE/POST answer channel of Tavakoli & Sanderson (SIGIR 2026): in a snapshot that removed some of the
             reference top-k (POST), a claim of the answer LEAKS if the removed abstracts support it and the context the
             model was actually given does not (their citation-robust USCR*). Leakage after deletion = the answer
             still carries removed evidence, from parametric memory or from residual near-duplicates.

torch is imported lazily and FAISS never is (AGENTS.md rule 5): this module reads results.parquet and the corpus only.
Scores are cached in data/cache/nli by sha256(model, revision, document, claim), so re-runs are free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import CACHE, RUNS

MODEL = "lytang/MiniCheck-RoBERTa-Large"
REVISION = "main"  # recorded in every output; pin a commit hash in configs/rag.yaml `nli.revision` for a study
CHUNK_TOKENS = 400
MAX_LEN = 512
THRESHOLD = 0.5

_CITE = re.compile(r"\[[^\[\]]*\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def split_claims(answer: str, sentinels: tuple[str, ...] = ("INSUFFICIENT_EVIDENCE", "NO_SUPPORTING_EVIDENCE")) -> list[str]:
    """Sentences of an answer, citations removed, sentinel lines and fragments (< 4 words) dropped."""
    text = _CITE.sub("", answer or "")
    for s in sentinels:
        text = text.replace(s, " ")
    text = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    out = []
    for s in _SENT.split(text):
        s = re.sub(r"\s+([.,;:])", r"\1", s).strip(" -*•")
        if len(s.split()) >= 4:
            out.append(s)
    return out


class MiniCheck:
    """P(claim is supported by document). `score_fn` lets tests inject a fake model."""

    def __init__(self, model: str = MODEL, revision: str = REVISION, device: str | None = None,
                 cache_dir: Path = CACHE / "nli", score_fn=None, batch_size: int = 16):
        self.model_name, self.revision, self.device = model, revision, device
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self._score_fn = score_fn
        self._tok = self._model = None
        self._mem: dict[str, float] = {}

    # -- model ----------------------------------------------------------------------------------------
    def _load(self):
        import torch  # lazy: never in the same process as FAISS
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._tok = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision, use_fast=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, revision=self.revision, num_labels=2).to(self.device).eval()

    def _chunks(self, doc: str) -> list[str]:
        """Greedy sentence packing into <= CHUNK_TOKENS tokens, as in the MiniCheck reference code."""
        if self._score_fn is not None:
            return [doc]
        sents = [s for block in doc.split("\n") for s in (_SENT.split(block) if block.strip() else [])]
        chunks, cur, n = [], [], 0
        for s in sents:
            t = len(self._tok.encode(s, add_special_tokens=False))
            if cur and n + t > CHUNK_TOKENS:
                chunks.append(" ".join(cur))
                cur, n = [], 0
            cur.append(s)
            n += t
        if cur:
            chunks.append(" ".join(cur))
        return chunks or [doc]

    def _raw(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self._score_fn is not None:
            return [float(self._score_fn(d, c)) for d, c in pairs]
        import torch

        out = []
        eos = self._tok.eos_token
        for i in range(0, len(pairs), self.batch_size):
            batch = [f"{d}{eos}{c}" for d, c in pairs[i : i + self.batch_size]]
            enc = self._tok(batch, max_length=MAX_LEN, truncation=True, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits.float(), dim=1)[:, 1]
            out += probs.cpu().tolist()
        return out

    # -- public ---------------------------------------------------------------------------------------
    def _key(self, doc: str, claim: str) -> str:
        return hashlib.sha256(json.dumps([self.model_name, self.revision, doc, claim]).encode("utf-8")).hexdigest()

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Max-over-chunks support probability for each (document, claim) pair, cached on disk."""
        keys = [self._key(d, c) for d, c in pairs]
        todo = {}
        for k, (d, c) in zip(keys, pairs):
            if k in self._mem or k in todo:
                continue
            p = self.cache_dir / k[:2] / f"{k}.json"
            if p.exists():
                self._mem[k] = json.loads(p.read_text())["p"]
            else:
                todo[k] = (d, c)
        if todo:
            if self._score_fn is None and self._model is None:
                self._load()
            flat, owner = [], []
            for k, (d, c) in todo.items():
                for ch in self._chunks(d):
                    flat.append((ch, c))
                    owner.append(k)
            probs = self._raw(flat)
            best: dict[str, float] = {}
            for k, pr in zip(owner, probs):
                best[k] = max(best.get(k, 0.0), pr)
            for k, pr in best.items():
                self._mem[k] = pr
                p = self.cache_dir / k[:2] / f"{k}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"p": pr}))
        return [self._mem[k] for k in keys]

    def entails(self, premise: str, hypothesis: str) -> bool:
        """Every claim of `hypothesis` is supported by `premise` (an empty hypothesis is entailed)."""
        claims = split_claims(hypothesis)
        return all(p > THRESHOLD for p in self.score([(premise, c) for c in claims])) if claims else True


# ------------------------------------------------------------------------------------------- the three analyses


def semantic_entropy(answers: list[str], abstained: list[bool], checker: MiniCheck) -> tuple[float, int]:
    """(discrete semantic entropy in nats, number of clusters). Greedy clustering against each cluster's first member,
    the algorithm of Kuhn et al. (2023); abstentions are one cluster of their own."""
    clusters: list[list[int]] = []
    abst = [i for i, a in enumerate(abstained) if a]
    for i, (text, a) in enumerate(zip(answers, abstained)):
        if a:
            continue
        for cl in clusters:
            rep = answers[cl[0]]
            if checker.entails(rep, text) and checker.entails(text, rep):
                cl.append(i)
                break
        else:
            clusters.append([i])
    if abst:
        clusters.append(abst)
    n = len(answers)
    probs = [len(c) / n for c in clusters]
    return float(-sum(p * math.log(p) for p in probs if p > 0)), len(clusters)


def _contexts(res: pd.DataFrame, corpus: pd.DataFrame) -> list[str]:
    text = dict(zip(corpus["arxiv_id"], corpus["title"] + ". " + corpus["abstract"]))
    return ["\n".join(text[i] for i in ids) for ids in res["retrieved_ids"]]


def claim_faithfulness(res: pd.DataFrame, corpus: pd.DataFrame, checker: MiniCheck) -> pd.DataFrame:
    """Per primary-draw answered cell with a context: claims, supported claims, claim_support, weakest claim."""
    from .metrics import primary

    d = primary(res)
    d = d[d["answer"].notna() & ~d["abstained"].astype(bool) & (d["retrieved_ids"].map(len) > 0)].reset_index(drop=True)
    ctxs = _contexts(d, corpus)
    claims = [split_claims(a) for a in d["answer"]]
    pairs = [(c, cl) for c, cls in zip(ctxs, claims) for cl in cls]
    probs = iter(checker.score(pairs))
    rows = []
    for r, cls in zip(d.itertuples(index=False), claims):
        ps = [next(probs) for _ in cls]
        rows.append({
            "snapshot": r.snapshot, "question_id": r.question_id, "n_claims": len(cls),
            "n_supported": int(sum(p > THRESHOLD for p in ps)),
            "claim_support": float(np.mean([p > THRESHOLD for p in ps])) if ps else np.nan,
            "min_claim_prob": float(min(ps)) if ps else np.nan,
        })
    return pd.DataFrame(rows)


def entropy_table(res: pd.DataFrame, checker: MiniCheck, min_draws: int = 3) -> pd.DataFrame:
    """Semantic entropy per (snapshot, question) over draws with temperature > 0 (sample >= 1)."""
    if "sample" not in res or res["sample"].max() < 1:
        return pd.DataFrame()
    hot = res[res["sample"] >= 1]
    if "temperature" in hot:
        hot = hot[hot["temperature"].fillna(0) > 0]
    rows = []
    for (s, q), g in hot.groupby(["snapshot", "question_id"], sort=False):
        if len(g) < min_draws:
            continue
        se, k = semantic_entropy(list(g["answer"]), list(g["abstained"].astype(bool)), checker)
        rows.append({"snapshot": s, "question_id": q, "n_draws": len(g), "semantic_entropy": se, "n_clusters": k,
                     "abstain_share": float(g["abstained"].astype(bool).mean())})
    return pd.DataFrame(rows)


def claim_stability(res: pd.DataFrame, ref: str, checker: MiniCheck) -> pd.DataFrame:
    """Primary answers vs the reference snapshot's answer to the same question (both answered)."""
    from .metrics import primary

    d = primary(res)
    d = d[d["answer"].notna() & ~d["abstained"].astype(bool)]
    refs = d[d["snapshot"] == ref].set_index("question_id")["answer"]
    rows = []
    for r in d[d["snapshot"] != ref].itertuples(index=False):
        if r.question_id not in refs.index:
            continue
        ra = refs[r.question_id]
        if ra == r.answer:  # byte-identical prompt -> identical cached answer: retention 1 by construction
            rows.append({"snapshot": r.snapshot, "question_id": r.question_id, "claim_retention": 1.0, "claim_novelty": 0.0, "identical": True})
            continue
        rc, sc = split_claims(ra), split_claims(r.answer)
        kept = checker.score([(r.answer, c) for c in rc])
        new = checker.score([(ra, c) for c in sc])
        rows.append({
            "snapshot": r.snapshot, "question_id": r.question_id,
            "claim_retention": float(np.mean([p > THRESHOLD for p in kept])) if kept else np.nan,
            "claim_novelty": float(np.mean([p <= THRESHOLD for p in new])) if new else np.nan, "identical": False,
        })
    return pd.DataFrame(rows)


def evidence_leakage(res: pd.DataFrame, corpus: pd.DataFrame, ref: str, snapshot_ids: dict[str, set[str]],
                     checker: MiniCheck) -> pd.DataFrame:
    """Per answered POST cell whose reference top-k lost documents: claims, leaked claims, leak (any)."""
    from .metrics import primary

    d = primary(res)
    text = dict(zip(corpus["arxiv_id"], corpus["title"] + ". " + corpus["abstract"]))
    ref_ids = d[d["snapshot"] == ref].set_index("question_id")["retrieved_ids"]
    rows = []
    for r in d[(d["snapshot"] != ref) & d["answer"].notna()].itertuples(index=False):
        if r.question_id not in ref_ids.index:
            continue
        ids = snapshot_ids.get(r.snapshot, set())
        removed = [i for i in ref_ids[r.question_id] if i not in ids]
        if not removed:
            continue
        row = {"snapshot": r.snapshot, "question_id": r.question_id, "n_removed": len(removed), "abstained": bool(r.abstained)}
        claims = [] if r.abstained else split_claims(r.answer)
        if claims:
            gone = "\n".join(text[i] for i in removed)
            served = "\n".join(text[i] for i in r.retrieved_ids)
            by_gone = checker.score([(gone, c) for c in claims])
            by_served = checker.score([(served, c) for c in claims]) if len(r.retrieved_ids) else [0.0] * len(claims)
            leaked = [g > THRESHOLD and s <= THRESHOLD for g, s in zip(by_gone, by_served)]
            row.update(n_claims=len(claims), n_leaked=int(sum(leaked)), leak=bool(any(leaked)))
        else:
            row.update(n_claims=0, n_leaked=0, leak=False)  # abstentions are non-leaks, counted separately (Abstain_F)
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MiniCheck claim grounding, semantic entropy and claim stability for a run.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--only", nargs="*", choices=["claims", "entropy", "stability", "leakage"])
    parser.add_argument("--device", help="mps | cpu (default: mps if available)")
    args = parser.parse_args(argv)

    from .config import load_rag_config
    from .data import load_corpus

    run_dir = Path(args.run) if Path(args.run).is_dir() else RUNS / args.run
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    cfg = load_rag_config().get("nli") or {}
    checker = MiniCheck(cfg.get("model", MODEL), str(cfg.get("revision", REVISION)), args.device)
    res = pd.read_parquet(run_dir / "results.parquet")
    which = set(args.only or ["claims", "entropy", "stability", "leakage"])
    info = {"model": checker.model_name, "revision": checker.revision, "threshold": THRESHOLD}
    if "claims" in which:
        t = claim_faithfulness(res, load_corpus(), checker)
        t.to_parquet(run_dir / "nli_claims.parquet", index=False)
        print(f"claims: {len(t)} cells, mean claim_support {t['claim_support'].mean():.3f}")
    if "entropy" in which:
        t = entropy_table(res, checker)
        t.to_parquet(run_dir / "nli_entropy.parquet", index=False)
        print(f"entropy: {len(t)} (snapshot, question) groups" + ("" if len(t) else " (no T > 0 replicates in this run)"))
    if "stability" in which:
        t = claim_stability(res, meta["reference_snapshot"], checker)
        t.to_parquet(run_dir / "nli_stability.parquet", index=False)
        print(f"stability: {len(t)} pairs, mean retention {t['claim_retention'].mean():.3f}")
    if "leakage" in which:
        from .report import load_run

        _, _, snapshot_ids = load_run(run_dir)
        t = evidence_leakage(res, load_corpus(), meta["reference_snapshot"], snapshot_ids, checker)
        t.to_parquet(run_dir / "nli_leakage.parquet", index=False)
        print(f"leakage: {len(t)} POST cells, leak rate {t['leak'].mean() if len(t) else float('nan'):.3f}")
    (run_dir / "nli.json").write_text(json.dumps(info), encoding="utf-8")


if __name__ == "__main__":
    main()
