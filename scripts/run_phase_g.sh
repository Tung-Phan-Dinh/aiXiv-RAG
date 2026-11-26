#!/usr/bin/env bash
# Phase G: the full experiment, in resumable stages. One model in memory at a time:
#   generate (gemma) -> unload -> grade (qwen) -> unload -> NLI (MiniCheck, torch) -> report.
# Every model call is cached, so an interrupted stage loses nothing: re-run the same command with a NEW run id
# (runs are never overwritten) and finished calls come from the cache.
#
#   scripts/run_phase_g.sh plan  <run_id> [core|extension]   # call counts only
#   scripts/run_phase_g.sh smoke <run_id> [core|extension]   # whole pipeline with the offline extractive answerer (no LLM)
#   scripts/run_phase_g.sh gen   <run_id> [core|extension]   # stage 1: answers (T=0 + 5 draws at T=0.7 on some snapshots)
#   scripts/run_phase_g.sh grade <run_id>                     # stage 2: local judge, three tasks
#   scripts/run_phase_g.sh nli   <run_id>                     # stage 3: MiniCheck claims / entropy / stability / leakage
#   scripts/run_phase_g.sh report <run_id>
set -euo pipefail
cd "$(dirname "$0")/.."
stage=$1; run=$2; prio=${3:-core}
# Trimmed grid (2026-11-26, to fit ~5-6 h for the core set): no control_outside snapshots (the gentle control; the
# control_all pair is the fair one), 3 stance-prevalence levels, replicate draws only on full and closed_book.
SNAPS=$(ls configs/snapshots/*.yaml | xargs -n1 basename | sed 's/\.yaml$//' | grep -v '^control_[a-z_]*$' | grep -v '^control_all_.*_s2$' | tr '\n' ' ')
# control_<topic> = outside-pool controls (dropped); control_all_<topic>_s1 kept, _s2 dropped (one seed)
REPEAT_SNAPS="full closed_book"
REPEATS=6
# GRID=lean (~2,900 gemma calls for core, ~8 h): drops coverage_25/75, upto_2005, since_2015, loo_2020, gold_removed_50,
# and draws replicates only on full (5 draws). Default (full core grid): 4,107 calls, ~11 h at ~10 s/call (dry run 2026-11-26).
if [ "${GRID:-full}" = lean ]; then
  SNAPS=$(echo "$SNAPS" | tr ' ' '\n' | grep -vE '^(coverage_25|coverage_75|upto_2005|since_2015|loo_2020|gold_removed_50)$' | tr '\n' ' ')
  REPEAT_SNAPS="full"
fi
GEN="uv run aixiv-rag ablate --answerer ollama --questions questions_v3 --priority $prio --snapshots $SNAPS --repeats $REPEATS --repeat-snapshots $REPEAT_SNAPS"

case $stage in
  plan)   $GEN --plan-only ;;
  smoke)  uv run aixiv-rag ablate --answerer extractive --questions questions_v3 --priority $prio --snapshots $SNAPS --run-id "$run"
          uv run aixiv-rag report --run "$run" --no-drift ;;
  gen)    caffeinate -dimsu $GEN --run-id "$run"
          ollama stop "$(uv run python -c 'from rageblate.config import load_rag_config as c; print(c()["ollama"]["model"])')" || true ;;
  grade)  for t in support correctness stance; do caffeinate -dimsu uv run aixiv-rag grade --run "$run" --task $t; done ;;
  nli)    caffeinate -dimsu uv run aixiv-rag nli --run "$run" ;;
  report) uv run aixiv-rag report --run "$run" ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
