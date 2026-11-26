# Judge calibration (Phase F)

**Status (2026-11-26): not done.** No generator run with v3 questions exists yet, so there are no answer–context pairs to label. Everything below is ready to run. Judge numbers in any report stay "unvalidated" until the results table here is filled.

## Judges under calibration

| Signal | Model | Settings | Version |
|---|---|---|---|
| LLM judge | `qwen3.5:9b` (Ollama, digest in the cache records) | temperature 0, thinking off, JSON schema, reason before label, ≤ 30-word reason | prompt `g1` (`grade.GRADE_PROMPT_VERSION`) |
| NLI | `lytang/MiniCheck-RoBERTa-Large` | 400-token chunks, max over chunks, threshold 0.5 | `nli.py` |
| Combined | judge `supported` and claim_support ≥ 0.5 (or both negative); disagreements are listed | | report section 10 |

## Steps

```bash
# 0. a pilot run must exist: the core generator run (scripts/run_phase_g.sh gen <id> core), then grade + nli
uv run aixiv-rag calibrate sheet --run <id> --task support --n 150 --double 30
uv run aixiv-rag calibrate sheet --run <id> --task correctness --n 80 --double 20
# 1. label runs/<id>/calibration/sheet_*_A.csv (blind), then sheet_*_B.csv a day later (human-human)
uv run aixiv-rag calibrate score --run <id> --task support
uv run aixiv-rag calibrate score --run <id> --task correctness
# 2. NLI alone vs human: claim_support >= 0.5 as "supported" (join nli_claims.parquet on snapshot, question_id)
```

Decision rules are in `docs/VALIDATION_PROTOCOL.md` part B (ordinal α ≥ 0.6 within 0.1 of human–human; binary κ/AC1 ≥ 0.7; ρ² ≥ 0.4 for PPI). Revise the rubric at most 3 rounds, bumping `GRADE_PROMPT_VERSION` each time.

Pilot A/Bs worth running on 40 labelled items before the full grading (`docs/research/benchmarks.md` §2; both cheap):
- JSON-schema output vs prompt-only JSON;
- thinking off vs on.

A reference LLM judge does **not** replace hand labels. Model–model agreement overstates validity.

## Results

| Comparison | n | κ [95% CI] | weighted κ | ordinal α | AC1 | ρ² | Notes |
|---|---|---|---|---|---|---|---|
| human A vs human B (support) | | | | | | | |
| qwen vs human (support) | | | | | | | |
| MiniCheck vs human (support, binary) | | | | | | | |
| combined vs human | | | | | | | |
| qwen vs human (abstention justified) | | | — | — | | | |
| qwen vs human (correctness) | | | | | | | |
| qwen vs human (stance labels of abstracts, 100) | | | — | — | | | |
