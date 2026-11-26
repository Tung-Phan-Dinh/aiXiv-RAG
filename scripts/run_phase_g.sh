#!/usr/bin/env bash
# Phase G: the full experiment, in resumable stages. One model in memory at a time:
#   generate (gemma) -> unload -> grade (qwen) -> unload -> NLI (MiniCheck, torch) -> report.
# Every model call is cached, so an interrupted stage loses nothing: re-run the same command with a NEW run id
# (runs are never overwritten) and finished calls come from the cache.
#
#   scripts/run_phase_g.sh plan  <run_id> [core|extension]   # call counts only
#   scripts/run_phase_g.sh gen   <run_id> [core|extension]   # stage 1: answers (T=0 + 5 draws at T=0.7 on some snapshots)
#   scripts/run_phase_g.sh grade <run_id>                     # stage 2: local judge, three tasks
#   scripts/run_phase_g.sh nli   <run_id>                     # stage 3: MiniCheck claims / entropy / stability / leakage
#   scripts/run_phase_g.sh report <run_id>
set -euo pipefail
cd "$(dirname "$0")/.."
stage=$1; run=$2; prio=${3:-core}
# snapshots with replicate draws (semantic entropy + noise floor): the reference, the closed book, a full gold deletion
# and the strongest coverage loss. Extra draws elsewhere would multiply the run time.
REPEAT_SNAPS="full closed_book gold_removed_100 coverage_100"
GEN="uv run aixiv-rag ablate --answerer ollama --questions questions_v3 --priority $prio --repeats 6 --repeat-snapshots $REPEAT_SNAPS"

case $stage in
  plan)   $GEN --plan-only ;;
  gen)    caffeinate -dimsu $GEN --run-id "$run"
          ollama stop "$(uv run python -c 'from rageblate.config import load_rag_config as c; print(c()["ollama"]["model"])')" || true ;;
  grade)  for t in support correctness stance; do caffeinate -dimsu uv run aixiv-rag grade --run "$run" --task $t; done ;;
  nli)    caffeinate -dimsu uv run aixiv-rag nli --run "$run" ;;
  report) uv run aixiv-rag report --run "$run" ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
