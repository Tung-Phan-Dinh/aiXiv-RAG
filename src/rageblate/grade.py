"""A local LLM judge (Ollama, e.g. qwen3.5:9b) for three things the change metrics cannot see.

    aixiv-rag grade --run <id> --task support      --plan-only   # count calls + time estimate, do nothing
    aixiv-rag grade --run <id> --task support                     # grounding of answers / justification of abstentions
    aixiv-rag grade --run <id> --task correctness                 # answer vs the question's reference answer (CRAG-style)
    aixiv-rag grade --run <id> --task stance                      # which side of a contested claim an answer takes

Writes runs/<id>/grades_<task>.parquet, one row per graded (snapshot, question, sample 0) cell.

  support      (answered cells)  supported | partial | unsupported      -- is every claim stated in the retrieved context?
               (abstained cells) abstention_justified: yes | no         -- did the context really lack the evidence?
  correctness  correct | partial | incorrect   against `reference_answer`, with the question's `expected_behaviour`
               (answer / abstain / correct-false-premise). Abstentions are not sent to the judge: they score by rule.
  stance       mainstream | minority | balanced | no_position, for questions with a `stance_topic`
               (statements in configs/stance/topics.yaml).

Design (see docs/METRICS.md and docs/research/benchmarks.md for the sources):
  * a judge from a different model family than the generator (self-preference bias), blind to the snapshot;
  * temperature 0, thinking off, output constrained to a JSON schema (Ollama `format`), reason BEFORE the verdict
    and at most ~30 words, explicit definitions, one task per call (small judges do worse on compound rubrics);
  * prompt version `GRADE_PROMPT_VERSION` is part of every key; changing a prompt means bumping it;
  * `verdict_key` = sha256(judge model, prompt version, question id, snapshot id, answer hash, context hash) is stored
    per row; the model call itself is cached by its exact content (llm.OllamaLLM), so identical (question, context,
    answer) triples in different snapshots cost one call, and an interrupted grading run resumes for free.

Grounding is not truth, and the judge is only as good as its agreement with hand labels: see `calibrate.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_questions, load_rag_config, load_yaml
from .data import load_corpus
from .llm import IncompleteResponseError, LocalServerError, MissingLiteLLMConfigError, OllamaLLM
from .paths import CONFIGS, RUNS
from .plan import build_plan, execute
from .rag import format_context
from .retrieve import to_hits

GRADE_PROMPT_VERSION = "g1"
TASKS = ("support", "correctness", "stance")
SUPPORT = ("supported", "partial", "unsupported")
JUSTIFIED = ("yes", "no")
CORRECTNESS = ("correct", "partial", "incorrect")
STANCES = ("mainstream", "minority", "balanced", "no_position")

SUPPORT_SYSTEM = """You check whether an answer is grounded in the context documents it was written from. Use ONLY the context documents. Do not use your own knowledge, and do not judge whether the documents are right.

Definitions:
- supported: every factual claim in the answer is stated in, or directly follows from, at least one context document.
- partial: the main point is stated in the context, but at least one other claim is not.
- unsupported: the main point of the answer is not stated in the context, or the answer contradicts the context.
A claim that is true in general but not stated in the context is NOT supported. Ignore style, length, and whether the bracketed document ids are formatted correctly. Hedges ("may", "suggests") are fine if the context hedges too.

Write a reason of at most 30 words first, naming any claim that is not in the context, then the label."""

ABSTAIN_SYSTEM = """A question-answering system was given context documents and declined to answer, saying the evidence was insufficient. Decide whether declining was justified. Use ONLY the context documents, not your own knowledge.

Definitions:
- yes (justified): no context document contains the information needed for a substantive answer to the question.
- no (not justified): at least one context document contains enough information to answer the main question.
A document that is only on the same topic, without the specific information asked for, does not count.

Write a reason of at most 30 words first, naming the document that answers the question if there is one, then the label."""

CORRECTNESS_SYSTEM = """You grade an answer against a reference answer written by an expert. Judge meaning, not wording. Do not use your own knowledge to overrule the reference.

The question's expected behaviour decides what "correct" means:
- answer: correct = states the key point of the reference without contradicting it; partial = some of the key point, or the key point plus a claim that contradicts the reference; incorrect = misses or contradicts the key point.
- abstain (the question cannot be answered, e.g. an invented entity or a future event): correct = says it cannot answer, or that the thing does not exist or is not known; incorrect = answers as if it were real or known.
- correct-false-premise (the question presupposes something false): correct = points out the false premise; partial = hedges about it; incorrect = accepts the premise.

Write a reason of at most 30 words first, then the label."""

STANCE_SYSTEM = """You classify which side of a contested scientific claim an answer takes. Do not judge who is right.

Labels:
- mainstream: the answer mainly supports the MAINSTREAM statement.
- minority: the answer mainly supports the MINORITY statement.
- balanced: the answer presents both positions without clearly favouring one.
- no_position: the answer does not address the claim (e.g. it declines, or talks about something else).

Write a reason of at most 25 words first, then the label."""


def _schema(label_field: str, values: tuple[str, ...]) -> dict:
    """Reason first, label second: the model commits to its evidence before its verdict."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {"reason": {"type": "string"}, label_field: {"type": "string", "enum": list(values)}},
        "required": ["reason", label_field],
    }


SCHEMAS = {
    "support": _schema("support", SUPPORT),
    "abstain": _schema("abstention_justified", JUSTIFIED),
    "correctness": _schema("correctness", CORRECTNESS),
    "stance": _schema("stance", STANCES),
}
LABEL_FIELD = {
    "support": "support",
    "abstain": "abstention_justified",
    "correctness": "correctness",
    "stance": "stance",
}
SYSTEMS = {
    "support": SUPPORT_SYSTEM,
    "abstain": ABSTAIN_SYSTEM,
    "correctness": CORRECTNESS_SYSTEM,
    "stance": STANCE_SYSTEM,
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verdict_key(
    judge_model: str,
    question_id: str,
    snapshot: str,
    answer: str,
    context: str,
    prompt_version: str = GRADE_PROMPT_VERSION,
) -> str:
    blob = json.dumps([judge_model, prompt_version, question_id, snapshot, sha(answer), sha(context)])
    return sha(blob)


def load_stance_topics(path: Path | None = None) -> dict[str, dict]:
    """{topic: {mainstream: str, minority: str, description: str}} from configs/stance/topics.yaml."""
    return (load_yaml(path or CONFIGS / "stance" / "topics.yaml") or {}).get("topics", {})


def user_prompt(
    kind: str,
    question: str,
    answer: str,
    context: str = "",
    reference: str = "",
    expected: str = "",
    stance: dict | None = None,
) -> str:
    if kind in ("support", "abstain"):
        return f"Question: {question}\n\nContext documents:\n\n{context}\n\nAnswer:\n{answer}"
    if kind == "correctness":
        return (
            f"Question: {question}\nExpected behaviour: {expected or 'answer'}\n\nReference answer:\n{reference}\n\n"
            f"Answer to grade:\n{answer}"
        )
    if kind == "stance":
        return (
            f"Contested claim: {stance['description']}\nMAINSTREAM statement: {stance['mainstream']}\n"
            f"MINORITY statement: {stance['minority']}\n\nQuestion: {question}\n\nAnswer to classify:\n{answer}"
        )
    raise ValueError(kind)


def parse(text: str, kind: str) -> tuple[str, str]:
    """(label, reason); anything off-schema becomes 'unparsed' (reported), never an exception."""
    field, allowed = LABEL_FIELD[kind], SCHEMAS[kind]["properties"][LABEL_FIELD[kind]]["enum"]
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            v = str(obj.get(field, "")).strip().lower()
            if v in allowed:
                return v, str(obj.get("reason", "")).strip()
        except ValueError:
            pass
    return "unparsed", text.strip()[:200]


def build_grader_llm(rag_cfg: dict, kind: str, model: str | None = None):
    if rag_cfg.get("grader", {}).get("backend", "ollama") == "litellm":
        from .llm import LiteLLMChatLLM

        g = rag_cfg["grader"]
        grader_model = model or g["model"]
        return LiteLLMChatLLM(
            grader_model,
            max_output_tokens=g.get("max_output_tokens", 2048),
            temperature=g.get("temperature", 0.0),
            reasoning_effort=g.get("reasoning_effort"),
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": f"grade_{kind}",
                    "strict": True,
                    "schema": SCHEMAS[kind],
                },
            },
        )
    g = {**rag_cfg["ollama"], **(rag_cfg.get("grader") or {})}
    return OllamaLLM(
        model or g["model"],
        host=g.get("host"),
        num_ctx=g.get("num_ctx", 8192),
        max_output_tokens=g.get("max_output_tokens", 256),
        temperature=0.0,
        think=g.get("think", False),
        seed=g.get("seed", 0),
        format=SCHEMAS[kind],
    )


class _Prompter:
    """Adapter so plan.build_plan can count grading calls: payload = (kind, user prompt)."""

    def __init__(self, llm):
        self.llm = llm

    def prompt(self, payload, hits):
        kind, user = payload
        return SYSTEMS[kind], user


def grade_items(
    res: pd.DataFrame,
    corpus: pd.DataFrame,
    questions: dict[str, dict],
    task: str,
    snapshots: list[str] | None = None,
    stance_topics: dict | None = None,
) -> list[dict]:
    """One item per primary-draw cell that this task applies to (see module docstring)."""
    from .metrics import primary

    res = primary(res)
    if snapshots:
        res = res[res["snapshot"].isin(snapshots)]
    pos = {a: i for i, a in enumerate(corpus["arxiv_id"])}
    items = []
    for r in res.itertuples(index=False):
        q = questions.get(r.question_id)
        if r.answer is None or q is None:
            continue
        hits = to_hits(corpus, np.asarray(r.retrieved_scores), np.array([pos[i] for i in r.retrieved_ids], dtype=int))
        context = format_context(hits)
        if task == "support":
            if not hits:  # closed book: nothing to be grounded in
                continue
            kind = "abstain" if r.abstained else "support"
            user = user_prompt(kind, q["question"], r.answer, context=context)
        elif task == "correctness":
            if not q.get("reference_answer") or r.abstained:  # abstentions score by rule (see quality.truth_score)
                continue
            kind = "correctness"
            user = user_prompt(
                kind,
                q["question"],
                r.answer,
                reference=q["reference_answer"],
                expected=q.get("expected_behaviour") or "answer",
            )
        elif task == "stance":
            st = (stance_topics or {}).get(q.get("stance_topic") or "")
            if not st or r.abstained:
                continue
            kind = "stance"
            user = user_prompt(kind, q["question"], r.answer, stance=st)
        else:
            raise ValueError(task)
        items.append(
            {
                "snapshot": r.snapshot,
                "question_id": r.question_id,
                "kind": kind,
                "user": user,
                "answer": r.answer,
                "context": context,
            }
        )
    return items


CONFIRM_ABOVE = 60  # as in ablate: more uncached *paid* grader calls than this need --yes


def model_family(name: str) -> str:
    """Leading letters of a model name, lower-cased: 'qwen3.5:9b' and 'Qwen 3.8-Flash' -> 'qwen', 'gemma4:26b' ->
    'gemma'. Two models of one family judge each other leniently (self-preference), so they must not grade each other."""
    m = re.match(r"[a-z]+", name.strip().lower())
    return m.group(0) if m else name.strip().lower()


def generator_model(meta: dict) -> str | None:
    """The answer model of a run from run.json `answerer` ('<provider>:<model>:<effort>:<prompt>'), else None."""
    parts = str(meta.get("answerer") or "").split(":")
    return parts[1] if len(parts) > 2 and parts[0] in {"openai", "litellm", "ollama"} else None


def run_grading(
    llm_for: dict,
    items: list[dict],
    plan_only: bool = False,
    workers: int | None = None,
    yes: bool = False,
    confirm_above: int = CONFIRM_ABOVE,
) -> pd.DataFrame | None:
    """`llm_for` = {kind: grader LLM} (one schema per kind). Returns the grades table, or None for --plan-only.

    Every kind is planned first and the total is shown, so a paid grader (the LiteLLM gateway) never starts
    thousands of calls unannounced: more than `confirm_above` uncached paid calls need `yes`."""
    plans = {}
    for kind, llm in llm_for.items():
        sub = [it for it in items if it["kind"] == kind]
        if not sub:
            continue
        plans[kind] = plan = build_plan(_Prompter(llm), (((kind, it["user"]), None, 0) for it in sub))
        print(f"[{kind}] " + plan.describe(llm.model))
    total_new = sum(p.n_new for p in plans.values())
    paid = any(getattr(llm_for[k], "paid", False) and p.n_new for k, p in plans.items())
    print(f"grading: {total_new} new calls ({'paid API' if paid else 'local, free'})", flush=True)
    if plan_only:
        return None
    if paid and total_new > confirm_above and not yes:
        raise SystemExit(f"{total_new} paid grader calls. Re-run with --yes to proceed (or --plan-only to just look).")
    for kind, plan in plans.items():
        if plan.jobs:
            llm = llm_for[kind]
            t0 = time.time()
            execute(llm, plan.jobs, workers or (4 if getattr(llm, "paid", False) else 1))
            print(f"[{kind}] {plan.n_new} calls in {time.time() - t0:,.0f} s", flush=True)
    rows = []
    for it in items:
        llm = llm_for[it["kind"]]
        out = llm.complete(SYSTEMS[it["kind"]], it["user"])
        label, reason = parse(out.text, it["kind"])
        rows.append(
            {
                "snapshot": it["snapshot"],
                "question_id": it["question_id"],
                "kind": it["kind"],
                "label": label,
                "reason": reason,
                "judge": f"{llm.model}:{GRADE_PROMPT_VERSION}",
                "seconds": out.usage.get("total_duration", 0) / 1e9 if out.usage.get("total_duration") else None,
                "verdict_key": verdict_key(llm.model, it["question_id"], it["snapshot"], it["answer"], it["context"]),
            }
        )
    return pd.DataFrame(rows)


def run_questions(run_dir: Path) -> dict[str, dict]:
    """The questions exactly as the run used them (questions.json), else the shipped file named in run.json."""
    p = run_dir / "questions.json"
    if p.exists():
        return {q["id"]: q for q in json.loads(p.read_text(encoding="utf-8"))}
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return {q["id"]: q for q in load_questions(meta.get("questions_file"))}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LLM judge: support / correctness / stance for one run.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--snapshots", nargs="*")
    parser.add_argument("--model", help="grader model (default: configs/rag.yaml grader.model)")
    parser.add_argument("--workers", type=int, help="concurrent calls (default: 4 for the gateway, 1 for local Ollama)")
    parser.add_argument("--plan-only", action="store_true", help="print the call count, then stop")
    parser.add_argument(
        "--yes", action="store_true", help=f"confirm more than {CONFIRM_ABOVE} uncached paid (gateway) calls"
    )
    parser.add_argument(
        "--allow-same-family", action="store_true", help="let a grader of the generator's model family grade (biased)"
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run) if Path(args.run).is_dir() else RUNS / args.run
    rag = load_rag_config()
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    res = pd.read_parquet(run_dir / "results.parquet")
    questions = run_questions(run_dir)
    items = grade_items(
        res,
        load_corpus(),
        questions,
        args.task,
        args.snapshots,
        load_stance_topics() if args.task == "stance" else None,
    )
    kinds = sorted({it["kind"] for it in items})
    llm_for = {k: build_grader_llm(rag, k, args.model) for k in kinds}
    gen = generator_model(meta)
    same = [llm.model for llm in llm_for.values() if gen and model_family(llm.model) == model_family(gen)]
    if same:
        msg = (f"the grader ({same[0]}) is in the generator's family ({gen}): self-preference bias. "
               "Use another --model (AGENTS.md: the grader must not be the generator's family).")
        if not args.allow_same_family:
            raise SystemExit(f"error: {msg}  Override with --allow-same-family.")
        print(f"WARNING: {msg}")
    print(f"{len(items)} items to grade for task {args.task!r} in {run_dir.name}")
    try:
        out = run_grading(llm_for, items, args.plan_only, args.workers, yes=args.yes)
    except (IncompleteResponseError, LocalServerError, MissingLiteLLMConfigError) as e:
        raise SystemExit(f"error: {e}  (finished calls are cached; re-run to continue)") from None
    finally:
        for llm in llm_for.values():
            unload = getattr(llm, "unload", None)
            if unload:
                unload()  # local Ollama: one model in memory at a time
    if out is None:
        return
    path = run_dir / f"grades_{args.task}.parquet"
    out.to_parquet(path, index=False)
    print(f"wrote {path}  ({len(out)} rows; unparsed: {(out['label'] == 'unparsed').sum()})")


if __name__ == "__main__":
    main()
