# Evaluation gap analysis (Phase A, 2026-11-26)

Read: `AGENTS.md`, `README.md`, `configs/`, `src/rageblate/{metrics,judge,audit,compare,report,rag,llm}.py`, `tests/` (87 tests).
Numbers below come from `aixiv-rag topics`, `aixiv-rag audit-questions` (bge-small, `full`) and a neighbour-based leakage
probe (script in the session scratchpad; method in the footnote).

## What the harness measures now

| Layer | Metric | Notes |
|---|---|---|
| Retrieval | Jaccard of top-10 vs `full`; `ref_missing`; monotonicity check | Measures **stability, not quality**: the reference is itself unvalidated |
| Answer change | `1 − cos` of bge-small answer embeddings; `answer_change` (flip = 1); noise floor from repeats; scaled drift | bge-small is a retrieval embedder: blind to negation and numbers. With Ollama at T = 0, repeats are identical, so the floor is 0 by construction |
| Abstention | sentinel anywhere in answer; targeted vs non-targeted | Prose refusals not counted (0.2–2.6% of cells) |
| Citations | id-in-context validity; cited overlap; reference-citation loss | Checks that an id exists in the context, **not** that the cited abstract supports the claim |
| Judge | answer-level supported / partial / unsupported; abstention justified | **OpenAI-only** (`OpenAILLM`); never run on local runs; label sheet shows `judge_verdict` (not blind); 40 items, Cohen's κ, no CI |
| Statistics | paired percentile bootstrap over questions; topic vs `outside`/`all` controls; dose-response bins; `compare-runs` | No mixed model, no multiplicity correction (8 topics × 3 metrics × 2 controls), no power analysis |

## What it lacks (checked item by item)

- **Gold doc ids, recall@k / MRR / nDCG**: absent. No question has known evidence, so "retrieval got worse" cannot be separated from "retrieval changed".
- **Claim-level faithfulness**: absent. The judge has one label per answer; there is no claim split and no NLI second signal.
- **CRAG-style truthfulness with an abstention penalty**: absent. There are no reference answers at all, so correctness is unmeasurable.
- **Semantic entropy**: absent. Drift uses cosine similarity, and the noise floor needs T > 0 draws, which the Ollama config does not produce.
- **Stance / minority metrics**: absent. There is no stance label on any abstract or answer.
- **Closed-book baseline**: absent. "Answered despite topic removed" (23–41 of 64 cells) cannot be attributed to parametric memory, regex leakage, or neighbouring topics.
- **Judge calibration**: minimal. There is no blind sheet, no human–human agreement, no confusion matrix, no PPI, and no interval on κ.
- **Mixed-effects statistics**: absent. The pooled bootstrap treats the 64 topic-question diffs as i.i.d.; question and topic random effects are not modelled.

## Weaknesses of the 72 `v2` questions

1. **One question type.** All 72 are open "how/what drives X" synthesis questions with no single right answer. The set has no temporal, unanswerable, false-premise, numeric, multi-hop or parametric-control items. The 8 `topic: null` "controls" only mean "not tied to a removable topic".
2. **Regex topic leakage.** These are out-of-topic abstracts whose 10 nearest neighbours are ≥ 70% in-topic:

   | Topic | Probable leaks (share of topic size) | Example |
   |---|---|---|
   | mantle_core | 130 (12.8%) | inner-core papers, kept out deliberately for precision |
   | sea_ice | 41 (8.5%) | "polar ice" flow models |
   | turbulence | 140 (7.9%) | |
   | machine_learning | 200 (6.4%) | |
   | earthquakes | 145 (5.6%) | |
   | climate_forcing | 40 (5.3%) | |
   | ocean_circulation | 4 (1.1%) | |
   | enso | 2 (0.7%) | |

   Topic removal therefore leaves residual evidence. That biases topic effects toward 0 and probably feeds "answered despite removal".
3. **Topic overlap and mis-targeting.**
   - 12 of 72 questions are flagged by the audit.
   - q10 and q46 draw 100% of their evidence from `earthquakes` as well as ML.
   - Control q18 leans 90% on ML.
   - q16 and q41 are weakly targeted (40% own share).
   - q22 (Antarctic) retrieves Arctic papers, which the audit cannot see.
   - 36% of `ocean_circulation` docs are also `turbulence`, and 22% of ML docs are `earthquakes`.
4. **Topic size imbalance.** Topics range from ENSO (283 docs, 1.7%) to ML (3,137 docs, 18.7%). Size-matched controls fix corpus size but not power: removing ML is a different intervention in kind.
5. **Thin early years, and year confounded with topic.**
   - Only 612 docs predate 2005, and `upto_2010` holds 2,223 (13%). By contrast, 2023–2026 holds 6,059 (36%).
   - ML's median year is 2024, so year cut-offs remove ML almost entirely; a year effect is partly a topic effect.
   - No question is phrased "as of year Y", so year snapshots test generic questions only.
6. **n = 8 per topic.** Per-topic intervals are ±0.1–0.2 wide. The 3–5 contested topics planned for v3 will need more than 8 questions each, or a stance time series measured on abstracts rather than questions.
7. **Single author, no independent validation.** Questions, topic tags and expected evidence all come from one person, and no gold answer exists to check them.

## Repo vs plan: points to settle at Gate 1

- **Judge provider.** The plan treats `qwen3.5:9b` as the judge. The repo judge is OpenAI-only (work for Phase E3).
- **Judge also ran as a generator.** `qwen3.5:9b` generated the current `local-q35-*` runs. Judging those runs with it would be self-judging.
- **`num_ctx` and the cache.** The plan says `num_ctx` 4096. The repo uses 8192, prompts are ~2.5k tokens plus 1,024 output tokens, and `num_ctx` is part of the Ollama cache key: changing it re-keys every Gemma answer. Only the 4 × 9 smoke run is affected today.
- **Noise floor needs a temperature setting.** At T = 0, repeats are identical. The plan's N ≥ 5 draws at T ≈ 0.7 need a per-draw temperature, which also gets new cache keys; the existing T = 0 keys stay valid.

<sub>Leakage probe: exact cosine 10-NN over all 16,755 bge-small vectors, in numpy (no FAISS, no torch). A doc outside topic T
counts as a probable leak if ≥ 7 of its 10 neighbours match T's regex. This is a heuristic: some hits are false positives
(e.g. high-pressure mineral physics landing near `mantle_core`).</sub>
