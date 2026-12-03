#!/usr/bin/env bash
# Phase G on the Mac with the local Ollama generator. Thin wrapper: the grid and the stages live in
# `aixiv-rag phase-g` (src/rageblate/phase_g.py), which also runs on Windows; prefer calling it directly.
#
#   scripts/run_phase_g.sh plan|smoke|gen|grade|nli|report <run_id> [core|extension]
#   GRID=lean scripts/run_phase_g.sh gen <run_id> core
#
# For the LiteLLM gateway generator use: uv run aixiv-rag phase-g gen <run_id> --answerer litellm [--yes]
set -euo pipefail
cd "$(dirname "$0")/.."
stage=$1; run=$2; prio=${3:-core}
exec uv run aixiv-rag phase-g "$stage" "$run" --priority "$prio" --grid "${GRID:-full}" --answerer ollama
