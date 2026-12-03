"""Phase G, the full v3 experiment, in resumable stages, on any OS (macOS, Windows, Linux).

    aixiv-rag phase-g plan   <run_id> [--answerer litellm|ollama] [--grid full|lean] [--priority core|extension]
    aixiv-rag phase-g smoke  <run_id>            # whole grid with the offline extractive answerer (no LLM, free)
    aixiv-rag phase-g gen    <run_id> [--yes]    # stage 1: answers (sample 0 at T=0, plus hot draws on some snapshots)
    aixiv-rag phase-g grade  <run_id> [--yes]    # stage 2: LLM judge, three tasks (support, correctness, stance)
    aixiv-rag phase-g nli    <run_id>            # stage 3: MiniCheck claims / semantic entropy / stability / leakage
    aixiv-rag phase-g report <run_id>

The grid (which snapshots, how many draws where) is defined once, here, so a run on the gateway and a run on the
Mac answer the same experiment. Every stage runs in its own process (torch and FAISS must never share one) and
keeps the computer awake while it runs. Every model call is cached: an interrupted stage loses nothing; re-run
`gen` with a NEW run id (runs are never overwritten) and finished calls come from the cache.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys

from .paths import SNAPSHOT_CONFIGS

# Trimmed grid (2026-11-26): no control_outside snapshots (control_<topic>: the gentle control; the control_all pair
# is the fair one) and one seed of control_all (_s1). Replicate draws on full and closed_book only.
REPEATS = 6  # sample 0 greedy + 5 hot draws (sample_temperature in configs/rag.yaml)
REPEAT_SNAPSHOTS = ("full", "closed_book")
# GRID=lean also drops these, and draws replicates on full only (~2,750 calls for core instead of ~4,100).
LEAN_DROP = {"coverage_25", "coverage_75", "upto_2005", "since_2015", "loo_2020", "gold_removed_50"}


def grid_snapshots(names: list[str], grid: str = "full") -> list[str]:
    """Snapshot names of the Phase G grid, from every shipped snapshot config name."""
    keep = []
    for n in sorted(names):
        if n.startswith("control_all_"):
            if n.endswith("_s2"):
                continue  # one seed of the fair control
        elif n.startswith("control_"):
            continue  # outside-pool control dropped
        if grid == "lean" and n in LEAN_DROP:
            continue
        keep.append(n)
    return keep


def repeat_snapshots(grid: str = "full") -> list[str]:
    return ["full"] if grid == "lean" else list(REPEAT_SNAPSHOTS)


def shipped_snapshots() -> list[str]:
    return [p.stem for p in SNAPSHOT_CONFIGS.glob("*.yaml")]


def gen_args(answerer: str, priority: str, grid: str) -> list[str]:
    return [
        "ablate", "--answerer", answerer, "--questions", "questions_v3", "--priority", priority,
        "--snapshots", *grid_snapshots(shipped_snapshots(), grid),
        "--repeats", str(REPEATS), "--repeat-snapshots", *repeat_snapshots(grid),
    ]  # fmt: skip


@contextlib.contextmanager
def keep_awake():
    """Stop the computer from sleeping during a long stage (macOS: caffeinate; Windows: SetThreadExecutionState)."""
    proc = None
    if sys.platform == "darwin":
        with contextlib.suppress(OSError):
            proc = subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())])
    elif sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    try:
        yield
    finally:
        if proc is not None:
            proc.terminate()
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def stage(args: list[str]) -> None:
    """One `aixiv-rag ...` command in a fresh Python process; stop the pipeline if it fails."""
    print("$ aixiv-rag " + " ".join(args), flush=True)
    code = subprocess.call([sys.executable, "-m", "rageblate.cli", *args])
    if code:
        raise SystemExit(code)


def unload_ollama_generator() -> None:
    from .config import load_rag_config
    from .llm import OllamaLLM

    o = load_rag_config()["ollama"]
    OllamaLLM(o["model"], host=o.get("host")).unload()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Phase G of eval v3, in stages.")
    p.add_argument("stage", choices=["plan", "smoke", "gen", "grade", "nli", "report"])
    p.add_argument("run_id")
    p.add_argument("--answerer", choices=["litellm", "ollama"], default="litellm", help="generator (plan / gen)")
    p.add_argument("--grid", choices=["full", "lean"], default="full")
    p.add_argument("--priority", choices=["core", "extension"], default="core")
    p.add_argument("--yes", action="store_true", help="confirm paid gateway calls (gen, grade)")
    p.add_argument("--workers", type=int, help="concurrent model calls (default: 4 gateway, 1 Ollama)")
    a = p.parse_args(argv)
    extra = (["--yes"] if a.yes else []) + (["--workers", str(a.workers)] if a.workers else [])

    if a.stage == "plan":
        stage([*gen_args(a.answerer, a.priority, a.grid), "--plan-only"])
        print("then grading: `aixiv-rag phase-g grade <run_id>` plans its own calls before spending any")
    elif a.stage == "smoke":
        snaps = grid_snapshots(shipped_snapshots(), a.grid)
        stage(["ablate", "--answerer", "extractive", "--questions", "questions_v3", "--priority", a.priority,
               "--snapshots", *snaps, "--run-id", a.run_id])  # fmt: skip
        stage(["report", "--run", a.run_id, "--no-drift"])
    elif a.stage == "gen":
        with keep_awake():
            try:
                stage([*gen_args(a.answerer, a.priority, a.grid), "--run-id", a.run_id, *extra])
            finally:
                if a.answerer == "ollama":
                    unload_ollama_generator()  # one model in memory at a time
    elif a.stage == "grade":
        with keep_awake():
            for task in ("support", "correctness", "stance"):
                stage(["grade", "--run", a.run_id, "--task", task, *extra])
    elif a.stage == "nli":
        with keep_awake():
            stage(["nli", "--run", a.run_id])
    else:
        stage(["report", "--run", a.run_id])


if __name__ == "__main__":
    main()
