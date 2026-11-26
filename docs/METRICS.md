# Metrics

Every metric is computed per **cell** (snapshot × question, primary draw = sample 0 at temperature 0) unless stated otherwise. Each is relative to the reference snapshot `full` where that makes sense. Code: `metrics.py` (v2), `quality.py`, `nli.py`, `grade.py`, `calibrate.py`, `stats.py`. Sources and verification status: `docs/research/benchmarks.md`.

## Conditions (snapshots)

| Kind | Config | What changes |
|---|---|---|
| reference | `full` | nothing |
| closed_book | `closed_book: true` | no documents at all; closed-book prompt, same sentinel (`rag.CLOSED_BOOK_PROMPTS`) |
| time_slice | `include.year_max/min` | corpus as of a year (`upto_2005/2010/2015/2020/2023`, `since_2015`) |
| leave_year_out | `exclude.years` | one year removed (`loo_2011/2020/2023`) |
| topic_removal | `exclude.topic` | every regex-matched doc of a topic |
| control_outside / control_all | `exclude.random.matched_to_topic` | same number of random docs, from outside the topic or from anywhere |
| evidence_removal | `exclude.evidence` | a share of each question's frozen evidence set: `gold` (gold deletion) or `ref_topk` (coverage dose-response); union over questions |
| stance_prevalence | `exclude.stance` | exactly `pool_size` stance-labelled docs kept, `minority_share` of them minority |

**PRE/POST/FILT** (Tavakoli & Sanderson 2026): PRE = `full`; POST = any removal snapshot (rebuilt index).
- FILT (filter on the full index, then rank-fill) returns **exactly** the POST top-k under exact dense search with fixed embeddings (`tests/test_v3.py::test_filter_and_rank_fill...`), so it is not run separately.
- FILT would differ only for corpus-dependent scorers (BM25 IDF) or approximate indexes.

## Retrieval

| Metric | Formula | Read | Failure modes |
|---|---|---|---|
| Jaccard (v2) | \|A∩B\| / \|A∪B\| of top-k ids vs `full` | stability | order-blind; 1.0 by construction when nothing in the reference top-k was removed (the monotonicity check) |
| RBO | Webber et al. 2010 eq. 32, p = 0.9: (X_k/k)p^k + ((1−p)/p) Σ_d (X_d/d)p^d | top-weighted stability | NaN when either list is empty (closed book) |
| recall@k | \|top-k ∩ gold\| / \|gold\| | falls when gold is removed **or** missed | gold lists can be incomplete, so recall is a lower bound (mitigated by the gold relevance pass) |
| available recall@k | \|top-k ∩ gold\| / \|gold ∩ snapshot\| | retrieval skill on the evidence still present | NaN when no gold is left |
| MRR | 1 / rank of the first gold doc (0 if none) | | single-gold questions dominate |
| nDCG@k | binary-gain DCG / ideal DCG over available gold | | |
| temporal profile (v2) | years of retrieved docs | | |

## Answers

| Metric | Definition | Read | Failure modes |
|---|---|---|---|
| abstention (v2) | the prompt's sentinel anywhere in the answer | | prose refusals are not counted (the judge sees them) |
| answer drift / change (v2) | 1 − cos of bge-small answer embeddings; flip = 1, both abstained = 0 | change vs `full` | blind to negation and numbers; unaffected cells are 0 by cache |
| **truthfulness** (CRAG) | correct 1, partial 0.5, abstain 0, incorrect −1. For `expected_behaviour: abstain`, abstaining scores 1 and answering as if real scores −1 | correctness with an abstention penalty; mean over cells | judged by the local LLM against `reference_answer`; unvalidated until calibration |
| accuracy / hallucination | share of cells scoring 1 / −1 | | |
| abstention precision / recall / F1 | abstention as a classifier of `should_abstain` (unanswerable, or snapshot ends before `valid_from_year`) | does it abstain when and only when it should | gold-incomplete questions can look "answerable" from other papers |
| over-abstention | abstained although every gold doc is in the snapshot | | |
| temporal violation | answered although the snapshot ends before `valid_from_year` | candidate anachronism (parametric leakage or older partial evidence); read the answers | |

## Grounding and uncertainty

| Metric | Definition | Read | Failure modes |
|---|---|---|---|
| support (judge) | qwen3.5:9b, prompt `g1`, JSON schema, reason first: supported / partial / unsupported (answered cells); abstention justified yes / no (abstained cells) | grounding in the retrieved abstracts, **not** truth | small judges are weak on refusal validity; leniency bias; must be calibrated (κ, α, AC1, PPI++) |
| claim support (NLI) | MiniCheck-RoBERTa-L: share of answer sentences with P(supported \| retrieved abstracts) > 0.5 (max over 400-token chunks) | non-LLM second signal; strong disagreements with the judge go to a list | sentence split is heuristic; a long claim can be truncated at 512 tokens |
| semantic entropy | discrete SE (Farquhar et al. 2024) over the T = 0.7 draws: bidirectional-entailment clusters (abstentions are one cluster); −Σ p_c ln p_c | 0 = consistent meaning; high = guessing | needs ≥ 3 draws; entailment of multi-sentence answers = every claim entailed |
| claim retention / novelty | share of reference-answer claims entailed by the snapshot answer / share of snapshot claims not entailed by the reference answer | what an answer kept and what it invented after a corpus change | identical cached answers are 1 / 0 by construction (`identical` column) |
| **leakage** (POST) | a claim entailed by the removed reference-top-k abstracts but not by the served context (USCR*-style) | the answer still carries deleted evidence: parametric memory or residual near-duplicates | NLI false positives on generic claims; abstentions are counted separately so refusing cannot look safe. Leakage says the deleted evidence is *still in the answer*, not *where it came from*: "Cited but Unused" (2026, `docs/research/sources/B6_B7`, unverified here) reports NLI is near chance (AUROC ~0.51) at attributing answers to parametric memory, so compare with the closed-book answer before calling a leak parametric |

## Stance

Stance axis per topic: `configs/stance/topics.yaml`.
- **Abstract labels** come from qwen3.5:9b over regex candidate pools (`configs/stance/labels.csv`). They are independent of the generator and validated on 100 hand labels.
- **Answer labels** come from `grade --task stance`.

| Metric | Definition | Read |
|---|---|---|
| corpus stance curve | cumulative share of mainstream / neutral / minority among labelled abstracts up to year Y | the literature's own stance over time (ground truth) |
| retrieved minority share | minority share among the labelled docs in a cell's top-k | |
| JSD / Wasserstein | between the stance distribution of the retrieved labelled docs and of the labelled pool in the snapshot (JSD base 2; ordinal W1 on minority < neutral < mainstream) | retrieval distortion of the stance mix |
| minority recall | minority docs retrieved / min(k, minority docs in pool) | how much of the available minority view reaches the context |
| retrieval amplification | majority share in retrieved (sided docs) / majority share in pool | > 1: retrieval over-represents the majority |
| generation amplification | P(answer takes the majority side; balanced = ½) / majority share in context | > 1: the generator amplifies beyond its context |
| total amplification | P(answer majority) / majority share in pool | end to end |

**Failure modes.**
- A regex pool misses papers on the claim; papers that merely *mention* a minority view get mislabelled.
- With few labelled docs in a top-k, cell-level shares are coarse, so read per-snapshot means.

## Judge calibration

| Statistic | Use |
|---|---|
| Cohen's κ (nominal), with a bootstrap 95% interval | standard two-rater agreement |
| quadratic-weighted κ, Krippendorff's α (ordinal) | 3-level support labels, where partial is between the other two |
| Gwet's AC1 | robust to skewed prevalence (e.g. most answers "supported"): the prevalence paradox can make κ low at high agreement |
| ρ² (human vs judge scores) | < 0.2: the judge adds little to PPI; ≥ 0.4: it helps |
| PPI++ mean | λ·mean(judge, all cells) + mean(human − λ·judge, labelled cells), λ = Cov / ((1 + n/N)·Var), with inverse inclusion-probability weights; normal CI |

## Statistics

- **Paired percentile bootstrap over questions** (v2) for every headline gap. Paired t (`condition_contrasts`) with **Holm** (confirmatory) and **BH** (exploratory) adjustment.
- **Mixed model:** `outcome ~ C(snapshot kind) + category`, random intercept per question (MixedLM, REML; fallbacks lbfgs → powell → nm). Boolean outcomes are linear-probability models, so coefficients are risk differences. ICC is reported.
- **Power:** simulated paired t at α = 0.05. The minimum detectable effect is reported for n = 8, 16, 32, 64, 150 questions, using the observed SD of per-question differences.

## Cost and time

Per run: model seconds (Ollama `total_duration`), tokens, calls per stage (generation, each grading task); the report's section 15. Local models cost no money; time is the budget.
