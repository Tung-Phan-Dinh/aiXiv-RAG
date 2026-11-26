# Benchmarks, metrics and novelty (Phase B, 2026-11-26)

**Method.**
- Five literature sweeps were delegated to research agents (Gemini 4 Neon via Antigravity), each told to open every source and to tag claims `[sourced]` / `[my inference]`. Their full surveys, with roughly 290 links, are in [`sources/`](sources/). Treat them as **drafts**: only the items marked ✔ below were re-checked by opening the page in this session.
- "✔ abs" means only the abstract page was checked; "✔ full" means the method section or PDF was read.
- Labels follow the plan: **[sourced]** = stated on the opened page; **[inference]** = my reading.

## 1. Novelty verdict

**No close precedent for the whole design** [inference]. The novelty search found nothing at closeness ≥ 4/5 for the complete experiment. That experiment is one fixed RAG pipeline with an exact index rebuilt per snapshot, run over a single 30-year scientific corpus and crossed with:
- year cut-offs;
- topic removal against size-matched random controls;
- evidence-coverage dose-response;
- stance-prevalence sweeps;
- answer change read against a same-prompt noise floor.

**Individual arms do have close precedents**, and they must be cited and differentiated:

| Work | What it overlaps | Check | What differs [inference] |
|---|---|---|---|
| **CounterMem**: Baklanov, Barkan, Koenigstein, *Findings of EMNLP 2026* ([ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1054/)) | Fixed RAG configuration; counterfactual edits where "evidence is removed, updated, or contradicted"; measures answer change [sourced] | ✔ abs. The survey's claims of "gold deletion" and abstention were **not** on the abstract page | Per-query memory interventions on general QA benchmarks. No temporal slices, no size-matched topic controls, no coverage curve, no noise floor, no stance |
| **Factual Yet One-Sided**: Yang, Dong, Wu, Cheng, Li, arXiv 2610.34294, Oct 2026 ([arXiv](https://arxiv.org/abs/2610.34294)) | Injects one-sided (ProCon) documents at four concentration levels; answer stance shifts "increased monotonically" [sourced] | ✔ abs. The survey said NQ corpus and BGE retriever; the abstract names only the ProCon injections | Adversarial injection on policy controversies up to about 19% share. Not natural scientific stance, not a 5–80% sweep, no year-by-year literature stance |
| **Deletion Isn't Enough**: Tavakoli & Sanderson (RMIT), *SIGIR '26*, Melbourne ([PDF](https://marksanderson.org/files/papers/SIGIR2026_Leila_Main__Copy_.pdf), CC BY 4.0) | PRE / POST (delete + re-index) / FILT (serve-time filter + rank fill); exposure and disclosure/abstention as separate channels; lawful (KeepSet) controls [sourced] | ✔ full (§5.1–5.2) | Compliance auditing of revoked facts, BM25 reference stack. We adopt the design (section 4) |
| **Longitudinal-aware RAG evaluation over evolving credit-policy documents**: Morita, Sanderson, Hewitt, *EMNLP 2026 Industry* ([ACL Anthology](https://aclanthology.org/2026.emnlp-industry.40/)) | Separates corpus drift from system drift over 3 quarterly corpus revisions [sourced] | ✔ abs | Three enterprise revisions, co-evolving questions, no controlled ablation |
| **RAGStress**: Yang, Ma, Du, arXiv 2610.04691 ([arXiv](https://arxiv.org/abs/2610.04691)) | Controlled knowledge-base degradation, a knowledge base built from 57 MMLU subjects [sourced] | ✔ abs | Synthetic corruption in one index; no real-corpus snapshots |
| **WARP**: Thakur et al., arXiv 2608.22859 ([arXiv](https://arxiv.org/abs/2608.22859)) | Wasserstein-aligned retrieval; recovers "underrepresented opinions" [sourced] | ✔ abs | Reranking on static review corpora. We borrow the Wasserstein / minority-recovery metric |
| CLEF 2026 LongEval-Sci/RAG ([tasks](https://clef-longeval.github.io/tasks/)) | Evolving scholarly corpus (CORE), three 3-month snapshots | unverified | Competing systems, short window, fixed candidate sets |

**Novelty statement to use** [inference]:
> To our knowledge, no prior work holds one RAG pipeline fixed and rebuilds exact indexes over controlled snapshots of a multi-decade scientific corpus (year cut-offs, topic removal against size-matched random controls, evidence-coverage dose-response, and stance-prevalence manipulation), measuring answer change against a same-prompt noise floor and comparing answer stance with the literature's own stance year by year.

Claiming novelty for "corpus deletion changes RAG answers" (CounterMem, Tavakoli & Sanderson) or for "answer stance follows corpus stance share" (Yang et al.) alone would overclaim.

The plan said to stop at a close precedent. You waived the gates. These are arm-level precedents (about 3.5–4/5 on one arm), not the experiment, so the plan stands. The differentiation above belongs in any write-up.

## 2. What to adopt (verified core)

| Source | Use here | Check |
|---|---|---|
| **CRAG**: Yang et al., NeurIPS 2024 D&B ([arXiv 2406.04744](https://arxiv.org/abs/2406.04744)) | Truthfulness = mean of 1 / 0.5 / 0 / −1 for perfect / acceptable / missing / incorrect [sourced, §4.1]. Implemented as `quality.truth_score` (abstain = 0; abstaining on an unanswerable question = 1) | ✔ full |
| **Semantic entropy**: Farquhar, Kossen, Kuhn, Gal, *Nature* 630:625–630 (2024) ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11186750/)) | Cluster draws by bidirectional entailment; entropy over meanings. The **discrete** variant needs no token probabilities [sourced]. Implemented in `nli.semantic_entropy` | ✔ full |
| **MiniCheck**: Tang, Laban, Durrett, EMNLP 2024 ([arXiv 2404.10774](https://arxiv.org/abs/2404.10774); [model](https://huggingface.co/lytang/MiniCheck-RoBERTa-Large), MIT; code Apache-2.0) | Small fact-checkers with "GPT-4-level performance but for 400x lower cost" [sourced]. RoBERTa-Large (355M) re-implemented from the authors' inference code: claim grounding, entailment for SE, PRE/POST leakage | ✔ abs + code |
| **PPI++**: Angelopoulos, Duchi, Zrnic ([arXiv 2311.01453](https://arxiv.org/abs/2311.01453)) | Combine about 150 human labels with all judge labels; intervals "always improve on classical intervals using only the labeled data" [sourced]. `calibrate.ppi_mean` with tuned λ | ✔ abs |
| **Deletion Isn't Enough** (above) | PRE/POST, leakage measured separately from abstention, KeepClean utility. `nli.evidence_leakage` = their citation-robust USCR*. FILT ≡ POST under exact dense search (`tests/test_v3.py`) | ✔ full |
| TREC 2024/25 RAG track: nugget evaluation + support assessment (`sources/B1_B3`) | 3-level support labels (supported / partial / unsupported), comparable to TREC | unverified here |
| RAGTruth, LLM-AggreFact, FaithBench (`sources/B2`) | Human–human agreement baselines for support labelling: ternary agreement is low (FaithBench α about 0.58 ternary vs 0.68 binary, per the survey), so pre-register a binary primary endpoint | unverified here |
| Sufficient Context, ICLR 2025 (`sources/B1_B3`) | The 2×2 of sufficient/insufficient × answered/abstained; our `support` + `abstain` judge tasks already produce it | unverified here |

**Judges for small models** (`sources/B2`, unverified beyond the above):
- Small judges are weakest at judging refusal validity.
- Reason-before-verdict helps.
- Strict JSON grammars can hurt 8B-class reasoning, so A/B the schema on the pilot.
- Prefer a non-LLM second signal over a second small LLM.
- Model–model agreement is not human validity: a temporal backtesting study in `sources/B6_B7` reports two LLM judges agreeing at κ 0.60 where humans agreed at 0.17, so a reference-LLM judge cannot replace hand labels (unverified here).
- Never use a judge from the generator's family. The survey flags a Gemma-4-based checker ("Decido-1") as a trap for exactly this reason.

## 3. Benchmarks considered and their fit

| Area | Best fits | Fit (one line) [inference] |
|---|---|---|
| Scientific QA / retrieval | SciFact (claim verification, abstracts with gold ids), LitSearch, DORIS-MAE, ScholarQABench, LitQA2, TREC-COVID | SciFact/TREC-COVID set the "abstract-level gold evidence" pattern we copy. None are geoscience |
| Geoscience | EarthSE (MIT; 1,687 atmospheric + 664 oceanography + 378 solid-earth items, no paper ids), ClimaQA (Apache-2.0, textbook-grounded), GeoBench/K2 (Apache-2.0, exams), GeoGPT-QA (CC BY 4.0, with DOIs), Climate-FEVER | None is grounded in arXiv geo-ph/ao-ph papers, so none supplies gold ids for our corpus. EarthSE/ClimaQA suit parametric control questions; GeoGPT-QA's DOI grounding is the closest design |
| Temporal | FreshQA (never/slow/fast-changing tags), HoH (outdated information), TimeQA, RealTimeQA, ChronoQA | We adopt FreshQA-style `time_sensitivity` tags (static / as-of-year / evolving) and HoH's point that outdated evidence harms more than missing evidence |
| Perturbation / conflict | PoisonedRAG, ClashEval, Xie et al. 2024 (ICLR), Longpre et al. 2021 | Context–memory conflict explains "answered despite removal"; read it with the closed-book baseline |
| Minority / majority | WARP, O-RAG (INLG 2026), "Crowded Embedding Space" (ICML 2026, theory of minority expulsion in dense top-k) | Wasserstein and JSD between the retrieved stance mix and the corpus stance mix; minority recall |

Per-source licence, size and access are in the survey tables in `sources/`. Gated or >500 MB datasets (SciRIFF, SPIQA, LitSearch, ArxivQA, MSEarth, CPIQA, ClimateGPT eval) were **not downloaded**.

## 4. Recommendation table (implemented in Phase E)

| Layer | Metric | Tool | Effort | What it adds |
|---|---|---|---|---|
| Baseline | Closed-book condition (`closed_book: true`) | `rag.CLOSED_BOOK_PROMPTS`, `snapshot.py` | S | Separates parametric memory from retrieval |
| Retrieval | recall@k (all gold / available gold), MRR, nDCG, RBO next to Jaccard | `quality.py` | S | Retrieval quality, not just stability |
| Grounding | 3-level support + abstention justified; local judge qwen3.5:9b, prompt version g1 | `grade.py` | M | Grounding of every answer, without API cost |
| Grounding (non-LLM) | MiniCheck claim support; judge–NLI disagreement list | `nli.py` | M | A second signal whose errors are not the judge's |
| Correctness | CRAG truthfulness, accuracy, hallucination; abstention precision/recall; temporal violations | `quality.py`, `grade.py --task correctness` | S | Correctness with an abstention penalty |
| Uncertainty | Discrete semantic entropy over T = 0.7 draws; claim retention/novelty between snapshots | `nli.py` | M | Meaning-level noise floor, replacing cosine drift |
| Deletion | PRE/POST leakage (USCR*), abstention, KeepClean retrieval utility | `nli.py`, `quality.py` | S | Exposure, leakage and utility measured separately |
| Stance | Retrieved vs corpus stance (JSD, ordinal Wasserstein), minority recall, retrieval and generation amplification, corpus stance curve | `quality.py`, `grade.py --task stance` | M | The diachronic stance question |
| Judge validity | Blind stratified sheets; κ, weighted κ, Krippendorff α (ordinal), Gwet AC1, ρ², PPI++ | `calibrate.py` | S | Judge numbers with honest intervals |
| Statistics | Mixed model with a question random intercept; Holm / BH; simulated power | `stats.py` | S | Valid inference over correlated cells |

## 5. Statistics plan

1. **Paired design throughout.** Every contrast compares the same question across snapshots: paired bootstrap intervals (existing) and paired t tests (`stats.condition_contrasts`).
2. **Mixed effects.** `outcome ~ snapshot kind + category (+ year bin)` with a random intercept per question (MixedLM, REML). Booleans are linear-probability models, so read coefficients as risk differences. ICC is reported.
3. **Multiplicity.** Holm for the confirmatory family: one primary outcome × topic or condition contrasts. Benjamini–Hochberg for exploratory tables.
4. **Power.** `stats.min_detectable_effect` with the observed SD of per-question differences. This is reported in every report (section 14): with 8 questions per topic, only large effects are detectable. That is why v3 pools by category and why the stance arms use at least 12 questions per topic.
5. **Judge-derived outcomes.** Report raw judge rates (marked uncalibrated) and PPI++ estimates once hand labels exist. Use stratum-specific rectifiers, because a judge biased differently in `remove_X` vs `control_all_X` does not cancel in the gap (`sources/B2` §7).
6. **Pre-registered primary endpoints.**
   - Abstention gap and `answer_change` gap against `control_all` (as in v2).
   - Truthfulness on gold-grounded questions vs `full`.
   - Leak rate in POST cells.
   - Minority share of answers vs pool minority share in the stance sweep.

## 6. Verification log (this session)

| Source | Opened | Result |
|---|---|---|
| CounterMem | ACL Anthology abstract | Exists; deletion/answer-change claim partly supported |
| Factual Yet One-Sided | arXiv abstract | Exists; monotonic stance shift supported; corpus is ProCon injections |
| Deletion Isn't Enough | Author PDF pp. 1–3, 6–7 | PRE/POST/FILT definitions confirmed verbatim |
| Morita et al. | ACL Anthology abstract | Supported |
| CRAG | arXiv HTML §4.1–4.2 | Scoring rule confirmed |
| MiniCheck | arXiv abstract, HF card, GitHub inference code | Confirmed; model card says MIT, repo says Apache-2.0 |
| Semantic entropy | PMC full text | Confirmed, including the discrete variant |
| PPI++ | arXiv abstract | Exists; "power-tuned" and "asymptotically" are the survey's words, not the abstract's |
| RAGStress, WARP | arXiv abstracts | Supported |
| Everything else in `sources/` | Opened by the survey agents only | **Unverified by me** |
