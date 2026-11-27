# Next steps for eval v3 (as of 2026-11-27)

Phases A–E are done and committed on `eval-v3`: gap analysis, benchmark research, question sources, question bank v3 (300 questions, 150 core), metrics, judge, NLI, calibration code, stats and report sections 6–15. 133 tests pass. The extractive smoke run (`smoke-v3-extractive`) passes every sanity check. What is left is below, in order.

## 1. Generator run (Phase G, stage 1): owner launches

Before starting: quit Chrome and any VM (swap stalls gemma calls at 70–140 s instead of ~10 s), keep the laptop plugged in. The script keeps it awake with `caffeinate` and unloads gemma at the end.

```bash
scripts/run_phase_g.sh plan x core                       # exact call count, no model calls
GRID=lean scripts/run_phase_g.sh gen g4-v3-core core     # ~2,750 calls, ~7.7 h (recommended overnight)
scripts/run_phase_g.sh gen g4-v3-core core               # full grid: ~4,100 calls, ~11 h
```

Counts are from the 2026-11-26 dry run; the gold-id update (`5415e37`) may shift them slightly, so re-run `plan` first. An interrupted run loses nothing: re-run with a new run id and finished calls come from the cache. Add the run to `docs/RUNLOG.md`.

## 2. Grade, NLI, report (Phase G, stages 2–4): no input needed

```bash
scripts/run_phase_g.sh grade  g4-v3-core   # qwen3.5:9b: support, correctness, stance
scripts/run_phase_g.sh nli    g4-v3-core   # MiniCheck: claims, entropy, stability, leakage
scripts/run_phase_g.sh report g4-v3-core
```

Check: `unparsed` share in `grades_*.parquet` is ~0; every sanity check in the report is PASS.

## 3. Hand labelling: owner

| File | What | Why |
|---|---|---|
| `data/qbank/validation_questions.csv` | 50 core questions | question validity (`docs/VALIDATION_PROTOCOL.md` part A); clears the `needs_review` tag |
| `data/qbank/stance_validation_sheet.csv` | 100 abstracts, blind | validates the qwen stance labels; minority looks over-labelled (e.g. eq_prediction 99 minority vs 16 mainstream) |
| `runs/<id>/calibration/sheet_*_A.csv`, then `_B.csv` a day later | judge calibration (after step 2) | judge numbers stay "unvalidated" until scored |

```bash
uv run aixiv-rag calibrate sheet --run g4-v3-core --task support --n 150 --double 30
uv run aixiv-rag calibrate sheet --run g4-v3-core --task correctness --n 80 --double 20
# after labelling:
uv run aixiv-rag calibrate score --run g4-v3-core --task support
uv run aixiv-rag calibrate score --run g4-v3-core --task correctness
```

Then fill the results table in `docs/CALIBRATION.md` (Phase F). If the stance labels fail validation, fix the prompt in `scripts/label_with_qwen.py`, regenerate `configs/stance/labels.csv` and the stance snapshots, never hand-edit.

## 4. Summary (Phase H)

Write `docs/research/SUMMARY.md` from the report and calibration: findings per arm (closed book, time slices, evidence deletion, stance prevalence), what is validated and what is not, limits.

## 5. Optional: LiteLLM gateway as a second generator

Access to a LiteLLM gateway was granted on 2026-11-27. It resolves only on a private network (VPN). Not wired in yet.

1. On the VPN, add to `.env` (git-ignored; keep the URL out of the repo): `LITELLM_API_KEY=...` and `LITELLM_BASE_URL=...`.
2. Probe `GET <base>/v1/models`, then test `POST <base>/v1/responses` and `POST <base>/v1/chat/completions` with one model id.
3. Responses API works: point the existing OpenAI client at the base URL. Only chat completions: add a small client next to `OllamaLLM` with its own cache key and tests.
4. Use it as a separate answerer with its own run ids, compared to gemma only through `compare-runs` (a robustness check, not a replacement). Check the gateway's usage rules before a large run.

## Housekeeping

- `eval-v3` is not merged into `main`.
- Do not commit `.DS_Store`, `configs/.DS_Store` or `.claude/`.
