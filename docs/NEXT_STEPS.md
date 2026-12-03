# Next steps for eval v3 (as of 2026-12-03)

Phases A–E are done on `eval-v3`: gap analysis, benchmark research, question bank v3 (300 questions, 150 core), metrics,
judge, NLI, calibration, stats and report sections 6–15. 145 tests pass; the extractive smoke run
(`smoke-v3-extractive`) passes every sanity check. **Decision 2026-12-03:** the local gemma run is paused; Phase G runs on
the LiteLLM gateway (Luna 6 generates, Qwen 3.8-Flash grades: different families), from the work computer (VPN).

Every stage is `aixiv-rag phase-g <stage> <run_id>` (any OS; `src/rageblate/phase_g.py` defines the grid once).

## 0. Work computer, once

1. Fresh clone (history was rewritten on 2026-12-03; an old clone would push the removed history back), `git checkout eval-v3`.
2. `git config user.email andrephan.work@gmail.com` **in this clone** (not `--global`).
3. `.env` (git-ignored):

   ```dotenv
   LITELLM_API_KEY=<key from the secure store>
   LITELLM_BASE_URL=<HTTPS base URL from the LiteLLM dashboard>
   LITELLM_MODEL=<exact generator id as the gateway lists it>       # if it differs from configs/rag.yaml
   LITELLM_GRADER_MODEL=<exact grader id as the gateway lists it>   # if it differs from configs/rag.yaml
   PRIVATE_TERMS=<employer words, comma-separated>
   ```

4. `sh scripts/install_hooks.sh` (Git Bash on Windows), `uv sync`, `uv run pytest -q`.
5. `data/` is not in git: copy `data/corpus.parquet` and `data/embeddings/bge-small/` from the Mac (or re-run ingest + embed),
   then `uv run aixiv-rag check` prints OK. Copying `data/cache/llm` is optional (only local-model answers live there).

Nothing employer-specific goes in the repo (AGENTS.md, *Public repo, work computer*); the hook blocks `PRIVATE_TERMS` words.

## 1. Gateway smoke test (~5 min, a handful of calls)

```bash
uv run aixiv-rag ask "What drives ENSO variability?" --answerer litellm --snapshot full --snapshot remove_enso
uv run aixiv-rag ablate --answerer litellm --questions questions_v3 --priority core --limit-questions 3 \
    --snapshots full closed_book remove_enso --repeats 2 --repeat-snapshots full --run-id luna-smoke
uv run aixiv-rag report --run luna-smoke
```

Check by eye: the sentinel `INSUFFICIENT_EVIDENCE` on line 1 when it abstains, citations as `[id]` from the listed
context, abstention on ENSO questions under `remove_enso`, the replicate draw differing from sample 0 (hot draws work),
and no `IncompleteResponseError` (else raise `litellm.max_output_tokens` or lower `reasoning_effort`).

## 2. Generator run (Phase G, stage 1)

```bash
uv run aixiv-rag phase-g plan x --grid lean                  # 2,792 calls, ~10M input + ~1.7M output tokens (dry run 2026-12-03)
uv run aixiv-rag phase-g plan x                              # full grid: 4,139 calls, ~12M + ~2.5M tokens
uv run aixiv-rag phase-g gen luna-v3-core --grid lean --yes  # the real run
```

Check the call count against the gateway's usage rules before `--yes`. Calls run 4 at a time; an interrupted run loses
nothing (re-run with a new run id, finished calls come from the cache). Add the run to `docs/RUNLOG.md`.

## 3. Grade, NLI, report (stages 2–4)

```bash
uv run aixiv-rag grade --run luna-v3-core --task support --plan-only   # each task plans its calls first
uv run aixiv-rag phase-g grade  luna-v3-core --yes   # Qwen 3.8 on the gateway: support, correctness, stance
uv run aixiv-rag phase-g nli    luna-v3-core         # MiniCheck (local, torch; downloads from Hugging Face once)
uv run aixiv-rag phase-g report luna-v3-core
```

Check: `unparsed` share in `grades_*.parquet` is ~0; every sanity check in the report is PASS. `grade` refuses a grader of
the generator's family and more than 60 uncached gateway calls without `--yes`.

## 4. Validation, as reading comprehension (owner, no geoscience needed)

The grader questions are text comparisons: "is this claim stated in these abstracts?", "does this answer say what the
reference answer says?". Label blind, in short sessions:

```bash
uv run aixiv-rag calibrate sheet --run luna-v3-core --task support --n 80 --double 20
uv run aixiv-rag calibrate sheet --run luna-v3-core --task correctness --n 40 --double 10
# after labelling:
uv run aixiv-rag calibrate score --run luna-v3-core --task support
uv run aixiv-rag calibrate score --run luna-v3-core --task correctness
```

Question validity (`data/qbank/validation_questions.csv`, 50 questions): check only "is the reference answer stated in
its gold abstracts?". Fill the results in `docs/CALIBRATION.md`.

## 5. Stance labels (needs domain knowledge)

a. Relabel the 817 candidate abstracts with a second model family on the gateway, report model-model agreement, and
   present stance results as "model-labelled, not expert-validated". Rebuild or drop `eq_prediction` (99 minority vs 16
   mainstream). Regenerate with `scripts/label_with_qwen.py`, never hand-edit.
b. If a domain expert is available, 30 abstracts from `data/qbank/stance_validation_sheet.csv`.

## 6. Summary (Phase H)

`docs/research/SUMMARY.md`: findings per arm (closed book, time slices, evidence deletion, stance prevalence), what is
validated by a human, by models only, or not at all; limits.

## Housekeeping

- `eval-v3` is not merged into `main`.
- The Mac/Ollama path still works: `scripts/run_phase_g.sh <stage> <id>` (gemma generator); to grade locally, set
  `grader: {backend: ollama, model: qwen3.5:9b, num_ctx: 8192, max_output_tokens: 256, think: false}` in `configs/rag.yaml`.
- Do not commit `.DS_Store`, `configs/.DS_Store` or `.claude/`.
