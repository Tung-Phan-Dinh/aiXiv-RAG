# Commit map

On 2026-12-03 the history of `main` and `eval-v3` was rewritten (git-filter-repo) to remove the owner's employer's
identity from the public repo (see `AGENTS.md`, *Public repo, work computer*). Every commit got a new id; file
contents changed only in the lines that named the employer or its gateway (25 lines in 6 files at the `eval-v3` tip),
and those lines never affect a result.

Run outputs made before that date (`runs/*/run.json` `git_commit`, report headers) and `docs/RUNLOG.md` keep the
**old** ids. Look them up here, then use the new id with git (`git show <new>`).

| Old | New | Date | Commit |
|---|---|---|---|
| `905bc72` | `a908d69` | 2026-11-14 | Initial commit: RAG corpus-ablation harness over arXiv geoscience abstracts |
| `beae559` | `a23bb31` | 2026-11-15 | Ollama client: retry dropped connections; isolate tests from .env |
| `b8b482c` | `3e00782` | 2026-11-15 | Abstention detection: count the sentinel anywhere, not only on line 1 |
| `01d60df` | `39f9227` | 2026-11-15 | Record uncommitted changes in run.json; show them in the report |
| `c270813` | `3860ab8` | 2026-11-15 | Add docs/RUNLOG.md: every result-affecting change and every run |
| `871dce3` | `764b803` | 2026-11-15 | RUNLOG: fill in commit hash for the git_dirty change |
| `89b36d3` | `484dec6` | 2026-11-25 | Switch main local model to gemma4:26b, served on the Mac |
| `9dbce44` | `d7310ca` | 2026-11-25 | RUNLOG: fill in commit hash for the gemma4 switch |
| `ad352e2` | `6fffc0c` | 2026-11-26 | Add Phase A evaluation gap analysis |
| `bec3646` | `cc0fb3f` | 2026-11-26 | Add candidate-mining script for question bank v3; add statsmodels/scipy |
| `b632969` | `77d5722` | 2026-11-26 | Add v3 evaluation machinery: closed book, new snapshot kinds, gold retrieval, truthfulness, stance, local grader |
| `32f1da4` | `adfa110` | 2026-11-26 | Add MiniCheck NLI (claims, semantic entropy, claim stability, PRE/POST leakage) and judge calibration |
| `a2cd334` | `2b08d16` | 2026-11-26 | Add v3 report sections, statistics module, per-call time and token accounting |
| `cf135fe` | `0afeba9` | 2026-11-26 | Phase B-D: research synthesis, question bank v3 (300 q), validation protocol, metric definitions, v3 snapshots |
| `7b2bfc3` | `0970b89` | 2026-11-26 | Noise floor uses only hot replicates when sample 0 is greedy; add staged Phase G runbook |
| `0573bd8` | `aeb2f63` | 2026-11-26 | Docs: leakage attribution caveat (Cited but Unused); model-model agreement is not human validity |
| `0e8864a` | `c980686` | 2026-11-26 | Runbook for v3 in AGENTS.md, RUNLOG entries, calibration plan; trimmed Phase G grid |
| `2ab118d` | `85bfc3f` | 2026-11-26 | Stance labels (qwen3.5:9b, s1) for 817 candidate abstracts; 12 stance-prevalence snapshots (5/40/80% minority) |
| `6cad3f2` | `b7d2cb2` | 2026-11-26 | Evidence sets (gold, ref_topk), lean grid option, gold-pass retry; RUNLOG smoke + dry-run counts |
| `3c70f7e` | `3ee5e8d` | 2026-11-26 | data/README: candidate files live in data/qbank/candidates |
| `5415e37` | `a7665ce` | 2026-11-26 | Question bank v3: add 19 extra gold ids from the qwen relevance pass; regenerate evidence sets |
| `7adb154` | `68abe40` | 2026-11-27 | Add docs/NEXT_STEPS.md: remaining v3 work (generator run, grading, labelling, summary, gateway option) |
| `3797ee4` | `2ba2ef7` | 2026-12-02 | Add LiteLLM gateway generator and grader support |
