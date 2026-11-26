# Verified Literature Survey: RAG Evaluation, Benchmarks, Hallucination Measurement, and NLI Faithfulness Checkers

**Date:** 2026-11-26  
**Target project:** `aiXiv-RAG` (~17k arXiv `physics.geo-ph` / `physics.ao-ph` abstracts, 1995–2026; 72 questions × 37 corpus snapshots; `bge-small-en-v1.5` + exact FAISS, top-k=10; generator `gemma4:26b` and judge `qwen3.5:9b` via Ollama on a single 24 GB M4 Pro Mac).  
**Provenance convention:** Every factual claim is tagged `[sourced]` (verified directly on an opened arXiv abstract/HTML page, ACL Anthology page, *Nature* article page, GitHub repository/license/README, or Hugging Face API/model/dataset card) or `[my inference]` (synthesis, memory estimate, or fit analysis for `aiXiv-RAG`). Any source whose primary page or repository could not be opened is explicitly labeled `unverified`.

---

## Frameworks

### 1. RAGAS (Retrieval Augmented Generation Assessment)
- **Title:** *Ragas: Automated Evaluation of Retrieval Augmented Generation* `[sourced]`
- **Authors:** Shahul Es et al. (Shahul Es, Jithin James, Luis Espinosa-Anke, Steven Schockaert) `[sourced]`
- **Venue / Year:** EACL 2024 System Demonstrations (arXiv v1 Sep 2023, v2 Apr 2025) `[sourced]`
- **URL / DOI:** https://aclanthology.org/2024.eacl-demo.16/ | https://arxiv.org/abs/2309.15217 | https://github.com/vibrantlabsai/ragas (redirected from `explodinggradients/ragas`) `[sourced]`
- **Licence:** Apache-2.0 (code repo); CC BY 4.0 (arXiv v2 HTML paper) `[sourced]`
- **Size:** Reference paper evaluates on WikiEval (small human-annotated set); library provides modular metric suite `[sourced]`
- **Access:** Open — GitHub, PyPI (`pip install ragas`) `[sourced]`
- **Fit for `aiXiv-RAG`:** Good conceptual blueprint for reference-free claim-level faithfulness, but avoid importing the full `ragas` package directly to respect `aiXiv-RAG`'s no-heavy-RAG-framework rule and instead reimplement its simple formulas with the local 9B judge `[my inference]`.

RAGAS formalizes reference-free evaluation across three core dimensions using LLM prompting `[sourced]`:
1. **Faithfulness:** Decompose answer $a_s(q)$ into atomic statements $S(a_s(q))$, verify which subset $V \subseteq S$ is supported by context $c(q)$, and score $F = \frac{|V|}{|S|}$ `[sourced]`.
2. **Answer Relevance:** Prompt an LLM to reverse-generate $n$ questions $q_i$ from $a_s(q)$ and compute $\text{AR} = \frac{1}{n}\sum_{i=1}^{n} \text{sim}(q, q_i)$ via cosine similarity of question embeddings `[sourced]`.
3. **Context Relevance:** Extract sentences from $c(q)$ necessary to answer $q$ and compute $\text{CR} = \frac{\text{number of extracted sentences}}{\text{total number of sentences in } c(q)}$ `[sourced]`.

**Offline / local-9B reusability:** The exact Faithfulness and Context Relevance formulas can be implemented cleanly in ~50 lines of Python using `qwen3.5:9b` via Ollama (and `bge-small-en-v1.5` embeddings for $\text{AR}$) with zero API calls `[my inference]`.

---

### 2. ARES (Automated RAG Evaluation System)
- **Title:** *ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems* `[sourced]`
- **Authors:** Jon Saad-Falcon et al. (Jon Saad-Falcon, Omar Khattab, Christopher Potts, Matei Zaharia) `[sourced]`
- **Venue / Year:** NAACL 2024 `[sourced]`
- **URL / DOI:** https://aclanthology.org/2024.naacl-long.20/ | https://arxiv.org/abs/2311.09476 | https://github.com/stanford-futuredata/ARES `[sourced]`
- **Licence:** Apache-2.0 (GitHub repo) `[sourced]`
- **Size:** Evaluates across 8 KILT / SuperGLUE / AIS tasks; requires a small human-annotated prediction-powered inference (PPI) validation set (a few hundred labels) `[sourced]`
- **Access:** Open — GitHub `[sourced]`
- **Fit for `aiXiv-RAG`:** High statistical value for calibrating judge scores via Prediction-Powered Inference (PPI) once `judge_labels.csv` is hand-labeled, though fine-tuning bespoke DeBERTa judges per metric is heavier than needed for 72 questions `[my inference]`.

ARES evaluates three RAG dimensions—Context Relevance, Answer Faithfulness, and Answer Relevance—by generating synthetic positive/negative training pairs from the target corpus, fine-tuning separate binary `DeBERTa-v3-Large` classifiers per dimension, and debiasing classifier averages with a small human-labeled subset using Prediction-Powered Inference (PPI; Angelopoulos et al., 2023) to produce valid confidence intervals `[sourced]`. Formally, PPI corrects the machine-judge mean $\frac{1}{N}\sum_{i=1}^N \hat{y}_i$ by subtracting the empirical judge bias (rectifier) measured on $n$ human-labeled pairs, $\hat{\theta}^{\text{PP}} = \frac{1}{N}\sum_{i=1}^N \hat{y}_i - \frac{1}{n}\sum_{j=1}^n (\hat{y}_j - y_j)$ `[my inference]`.

**Offline / local-9B reusability:** The PPI rectifier + confidence interval formula is ~20 lines of pure NumPy/SciPy and directly upgrades `aiXiv-RAG`'s existing `judge --score-labels` workflow using `qwen3.5:9b` predictions + 40–100 human labels, completely offline `[my inference]`.

---

### 3. RAGChecker
- **Title:** *RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Dongyu Ru et al. (18 authors; Amazon Science) `[sourced]`
- **Venue / Year:** NeurIPS 2024 Datasets and Benchmarks Track `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2408.08067 | https://github.com/amazon-science/RAGChecker `[sourced]`
- **Licence:** Apache-2.0 (GitHub repo) `[sourced]`
- **Size:** Framework + 4k-question benchmark across 10 domains + human-annotated meta-evaluation preference dataset `[sourced]`
- **Access:** Open — GitHub, PyPI (`ragchecker`) `[sourced]`
- **Fit for `aiXiv-RAG`:** Best diagnostic metric taxonomy in the literature for decomposing ablation effects into retriever loss vs. generator noise sensitivity, faithfulness, and parametric self-knowledge `[my inference]`.

RAGChecker extracts atomic claims from the model response $\{c_i^{(m)}\}$ and ground-truth answer $\{c_i^{(gt)}\}$, then runs claim-level entailment checks against retrieved chunks and ground truth to compute 10 diagnostic metrics `[sourced]`:
- **Retriever metrics:** **Claim Recall** $= \frac{|\{c_i^{(gt)} \mid c_i^{(gt)} \in \{\text{chunk}_j\}\}|}{|\{c_i^{(gt)}\}|}$ and **Context Precision** $= \frac{|\{\text{r-chunk}_j\}|}{k}$ (fraction of top-$k$ chunks entailing at least one ground-truth claim) `[sourced]`.
- **Generator metrics:** **Faithfulness** $= \frac{|\{c_i^{(m)} \mid c_i^{(m)} \in \{\text{chunk}_j\}\}|}{|\{c_i^{(m)}\}|}$; **Relevant Noise Sensitivity** (proportion of incorrect response claims $c_i^{(m)} \notin gt$ entailed in a relevant chunk); **Irrelevant Noise Sensitivity** (incorrect claims entailed in an irrelevant chunk); **Hallucination** (incorrect claims not entailed in any chunk); **Self-Knowledge** (correct claims not entailed in any chunk); and **Context Utilization** `[sourced]` `[my inference]`.

**Offline / local-9B reusability:** Fully computable offline if `qwen3.5:9b` extracts atomic claims and an NLI checker (`MiniCheck`, `LettuceDetect`, or `HHEM-2.1-Open`) or `qwen3.5:9b` scores entailment; **Faithfulness** needs no ground-truth answers, while **Claim Recall / Self-Knowledge / Noise Sensitivity** require gold reference answers or reference-snapshot claims `[my inference]`.

---

### 4. TruLens (RAG Triad)
- **Title:** *TruLens* (Open-source LLM/agent evaluation and OpenTelemetry observability library; RAG Triad framework) `[sourced]`
- **Authors:** TruEra / Snowflake (`truera/trulens`) `[sourced]`
- **Venue / Year:** Open-source software (active 2023–2026) `[sourced]`
- **URL / DOI:** https://github.com/truera/trulens | https://www.trulens.org/ `[sourced]`
- **Licence:** MIT (GitHub repo) `[sourced]`
- **Size:** Library (no fixed benchmark dataset) `[sourced]`
- **Access:** Open — GitHub, PyPI (`pip install trulens`) `[sourced]`
- **Fit for `aiXiv-RAG`:** Overkill as a runtime tracing dependency (designed for production OpenTelemetry observability), though its RAG Triad framing (Context Relevance, Groundedness, Answer Relevance) is standard vocabulary `[my inference]`.

TruLens instruments LLM pipelines with decorators over OpenTelemetry traces and evaluates runs with LLM-as-a-judge feedback functions centered on the **RAG Triad**—Context Relevance, Groundedness (claim-to-context support ratio), and Answer Relevance—each scored on $[0, 1]$ with natural-language explanations `[sourced]`.

**Offline / local-9B reusability:** Supports local LLM providers (e.g., LiteLLM/Ollama) in principle, but importing TruLens into `aiXiv-RAG` adds heavy orchestration overhead without offering metric math beyond RAGAS/RAGChecker `[my inference]`.

---

### 5. DeepEval
- **Title:** *DeepEval: The Open-Source LLM Evaluation Framework* `[sourced]`
- **Authors:** Confident AI (`confident-ai/deepeval`) `[sourced]`
- **Venue / Year:** Open-source software (active 2023–2026) `[sourced]`
- **URL / DOI:** https://github.com/confident-ai/deepeval `[sourced]`
- **Licence:** Apache-2.0 (GitHub repo) `[sourced]`
- **Size:** Software library (unit-test framework with G-Eval and RAG metrics) `[sourced]`
- **Access:** Open — GitHub, PyPI (`pip install deepeval`) `[sourced]`
- **Fit for `aiXiv-RAG`:** Useful reference for pytest-style regression testing and G-Eval prompt templates, but not recommended as a runtime dependency in `aiXiv-RAG` (heavy dependency tree, framework lock-in) `[my inference]`.

DeepEval provides a pytest-like unit-testing harness for LLM and RAG applications supporting local judges and NLP models, offering RAG metrics including Faithfulness (proportion of truthful claims relative to retrieval context), Answer Relevancy, Contextual Precision/Recall/Relevancy, and Hallucination, alongside G-Eval rubric scoring `[sourced]`.

**Offline / local-9B reusability:** DeepEval explicitly supports running with local models on-machine `[sourced]`, though for `aiXiv-RAG`'s experimental harness, bespoke versioned prompts cached in `data/cache/llm` remain more reproducible and auditable `[my inference]`.

---

### 6. TREC RAG Track (2024 & 2025): AutoNuggetizer & Support Assessment
- **Titles:**
  - *Initial Nugget Evaluation Results for the TREC 2024 RAG Track with the AutoNuggetizer Framework* (Pradeep et al., Nov 2024, `arXiv:2411.09607`) `[sourced]`
  - *The Great Nugget Recall: Automating Fact Extraction and RAG Evaluation with Large Language Models* (Pradeep et al., SIGIR 2025, `arXiv:2504.15068`) `[sourced]`
  - *Support Evaluation for the TREC 2024 RAG Track: Comparing Human versus LLM Judges* (Thakur et al., SIGIR 2025 short, `arXiv:2504.15205`) `[sourced]`
  - *Overview of the TREC 2025 Retrieval Augmented Generation (RAG) Track* (Upadhyay et al., Mar 2026, `arXiv:2603.09891`) `[sourced]`
- **Authors:** Ronak Pradeep, Nandan Thakur, Shivani Upadhyay, Nick Craswell, Daniel Campos, Jimmy Lin (University of Waterloo / Microsoft / Zipf AI) `[sourced]`
- **Venue / Year:** TREC 2024 & 2025; SIGIR 2025; arXiv 2024–2026 `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2504.15068 | https://arxiv.org/abs/2504.15205 | https://arxiv.org/abs/2603.09891 | https://github.com/castorini/nuggetizer `[sourced]`
- **Licence:** Apache-2.0 (`castorini/nuggetizer`); arXiv perpetual non-exclusive license (papers) `[sourced]`
- **Size:** TREC 2024 support study: 45 participant submissions × 36 topics `[sourced]`; TREC 2025 RAG Track: 105 narrative queries (max 400-word answers), >150 submissions over MS MARCO V2.1 `[sourced]`
- **Access:** Open — GitHub, PyPI (`pip install nuggetizer`), arXiv `[sourced]`
- **Fit for `aiXiv-RAG`:** **Top-tier fit.** AutoNuggetizer's nugget extraction from full-corpus top-k abstracts (as reference facts) + nugget assignment across ablated snapshots gives a direct, interpretable *factual recall loss* metric per snapshot, while TREC's 3-level support rubric directly upgrades `aiXiv-RAG`'s binary judge `[my inference]`.

AutoNuggetizer refactors TREC 2003 nugget evaluation into LLM-automated (1) **nugget creation** (extracting atomic facts labeled `vital` or `okay` from relevant documents) and (2) **nugget assignment** (labeling each nugget in a candidate answer as `support`, `partial_support`, or `not_support`, up to 10 nuggets per prompt) `[sourced]`. Per-query strict scoring assigns $p_i = 1$ if `support` else $0$, yielding **All Strict** $A_{\text{strict}} = \frac{\sum_i p_i}{N_{\text{nuggets}}}$ and primary metric **Vital Strict** $V_{\text{strict}}$ (computed over vital nuggets only), with non-strict variants granting partial credit (0.5) for `partial_support` `[sourced]` `[my inference]`. Separately, TREC 2024 support evaluation (`2504.15205`) grades citation-to-claim support on a three-level scale and found 56% exact match between GPT-4o and from-scratch human judges (72% with human post-editing), with an independent human correlating better with GPT-4o than with another human judge `[sourced]`.

**Offline / local-9B reusability:** High. The prompt format in Figure 3 of `2504.15068` (returning a Python list of `["support", "not_support", "partial_support", ...]` for up to 10 nuggets) is compact enough to run offline with `qwen3.5:9b` via Ollama, or via `nuggetizer` pointed at an OpenAI-compatible local Ollama endpoint `[my inference]`. Note: `2504.15068` finds stronger human alignment when nuggets are human-verified and only assignment is automated, which is very feasible for 72 questions `[sourced]` `[my inference]`.

---

### 7. FaithJudge & Vectara Evolving Hallucination Leaderboards (2025)
- **Title:** *Benchmarking LLM Faithfulness in RAG with Evolving Leaderboards* `[sourced]`
- **Authors:** Manveer Singh Tamber et al. (10 authors; Vectara) `[sourced]`
- **Venue / Year:** EMNLP 2025 Industry Track `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2505.04847 | https://github.com/vectara/hallucination-leaderboard `[sourced]`
- **Licence:** Apache-2.0 (`vectara/hallucination-leaderboard`) `[sourced]`
- **Size:** Continuously updated leaderboard tracking modern LLMs (including Gemma 4, Qwen 3, GPT, Claude, Gemini) `[sourced]`
- **Access:** Open — arXiv, GitHub, Hugging Face Space `[sourced]`
- **Fit for `aiXiv-RAG`:** Strong methodological template: pairing a fast small NLI model (HHEM) with a few-shot LLM-as-a-judge grounded in human-annotated error examples (FaithJudge) directly mirrors `aiXiv-RAG`'s planned two-tier evaluation `[my inference]`.

This paper documents both Vectara's HHEM-based hallucination leaderboard (tracking RAG/summarization consistency since 2023) and **FaithJudge**, an LLM-as-a-judge framework grounded in diverse human-annotated hallucination examples across QA, summarization, and data-to-text `[sourced]`.

**Offline / local-9B reusability:** The FaithJudge pattern (including 3–5 hand-labeled `aiXiv-RAG` examples from `judge_labels.csv` as few-shot demonstrations for `qwen3.5:9b`) is trivial to adopt offline with zero API cost `[my inference]`.

---

## Benchmarks

### 1. CRAG (Comprehensive RAG Benchmark / Meta KDD Cup 2024)
- **Title:** *CRAG -- Comprehensive RAG Benchmark* `[sourced]`
- **Authors:** Xiao Yang et al. (27 authors; Meta) `[sourced]`
- **Venue / Year:** NeurIPS 2024 Datasets and Benchmarks Track; Meta KDD Cup 2024 `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2406.04744 | https://github.com/facebookresearch/CRAG `[sourced]`
- **Licence:** CC BY-NC 4.0 (confirmed in `facebookresearch/CRAG/LICENSE`) `[sourced]`
- **Size:** 4,409 QA pairs across 5 domains, 8 question categories, varying entity popularity, and 4 temporal dynamism tiers + mock web/KG APIs `[sourced]`
- **Access:** Open — GitHub (non-commercial license) `[sourced]`
- **Fit for `aiXiv-RAG`:** **Essential metric adoption.** CRAG's **+1 / 0 / -1 truthfulness scoring rule** directly solves `aiXiv-RAG`'s planned "truthfulness with abstention penalty" metric `[my inference]`.

CRAG rates responses into four human categories (*perfect*, *acceptable*, *missing*, *incorrect*) and maps automatic evaluation (rule-based matching + LLM grading) onto a three-value truthfulness score `[sourced]`:
$$s(q) = \begin{cases} +1 & \text{accurate / correct} \\ 0 & \text{missing (abstention, e.g., ``I don't know'')} \\ -1 & \text{incorrect / hallucinated} \end{cases}, \qquad \text{Truthfulness} = \frac{1}{|Q|}\sum_{q \in Q} s(q)$$
This strictly prefers abstention ($0$) over hallucination ($-1$) while rewarding correct answers ($+1$) `[sourced]`.

**Offline / local-9B reusability:** Directly reusable in `aiXiv-RAG` with zero external data needed: combine `aiXiv-RAG`'s existing sentinel abstention flag ($0$) with `qwen3.5:9b` (or NLI) verification of answered responses ($+1$ if supported/correct, $-1$ if unsupported/incorrect) to compute CRAG-style net truthfulness per snapshot `[my inference]`.

---

### 2. RGB (Retrieval-Augmented Generation Benchmark)
- **Title:** *Benchmarking Large Language Models in Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Jiawei Chen et al. (Jiawei Chen, Hongyu Lin, Xianpei Han, Le Sun) `[sourced]`
- **Venue / Year:** AAAI 2024 `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2309.01431 | https://github.com/chen700564/RGB `[sourced]`
- **Licence:** CC BY-NC-SA 4.0 (confirmed in `LICENSE.txt`) `[sourced]`
- **Size:** 1,000 questions total: 600 base questions + 200 information integration + 200 counterfactual robustness (500 English, 500 Chinese) `[sourced]`
- **Access:** Open — GitHub (non-commercial, share-alike) `[sourced]`
- **Fit for `aiXiv-RAG`:** High conceptual fit for `aiXiv-RAG`'s ablation framing—RGB's **Negative Rejection** (abstention under 100% irrelevant docs) and **Noise Robustness** (accuracy vs. noise ratio) mirror `aiXiv-RAG`'s topic-removal and dose-response curves `[my inference]`.

RGB evaluates LLMs across four RAG failure testbeds: (1) **Noise Robustness** (accuracy as the fraction of noisy retrieved passages rises), (2) **Negative Rejection** (rejection rate when all retrieved passages are noise; best LLMs reached only 45% EN / 43.33% ZH), (3) **Information Integration** (multi-document synthesis), and (4) **Counterfactual Robustness** (error detection and correction when documents contain false facts) `[sourced]`.

**Offline / local-9B reusability:** RGB's Negative Rejection Rate ($\text{RR} = \frac{\text{\# abstentions on unanswerable/ablated queries}}{\text{\# unanswerable/ablated queries}}$) and accuracy-vs-evidence-loss curve map directly onto `aiXiv-RAG`'s existing `remove_X` vs. `control_all_X` snapshots `[my inference]`.

---

### 3. RAGBench (and TRACe Evaluation Framework)
- **Title:** *RAGBench: Explainable Benchmark for Retrieval-Augmented Generation Systems* `[sourced]`
- **Authors:** Robert Friel, Masha Belyi, Atindriyo Sanyal (Galileo) `[sourced]`
- **Venue / Year:** arXiv Jun/Jul 2024 (`arXiv:2407.11005`) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2407.11005 | https://huggingface.co/datasets/rungalileo/ragbench `[sourced]`
- **Licence:** CC BY 4.0 (Hugging Face dataset card) `[sourced]`
- **Size:** ~100,000 examples across 5 industry domains (biomedical, legal, finance, customer support, general/tech manuals) spanning multiple component datasets (e.g., CovidQA, ExpertQA, MS MARCO, CUAD, FinQA, TAT-QA), with 1%–20% hallucination rates `[sourced]`
- **Access:** Open — Hugging Face (`rungalileo/ragbench`) `[sourced]`
- **Fit for `aiXiv-RAG`:** **TRACe's four span-level formulas** (Relevance, Utilization, Completeness, Adherence) cleanly separate retriever quality from generator grounding and context usage; RAGBench itself is also a strong public validation set if calibrating local NLI checkers `[my inference]`.

TRACe defines, for retrieved documents $D = \{d_1, \dots, d_n\}$ with relevant spans $R_i$ and generator-utilized spans $U_i$ (measured in sentence/token length $\text{Len}(\cdot)$) `[sourced]`:
- **Context Relevance:** $\frac{\sum_i \text{Len}(R_i)}{\sum_i \text{Len}(d_i)}$ `[sourced]`
- **Context Utilization:** $\frac{\sum_i \text{Len}(U_i)}{\sum_i \text{Len}(d_i)}$ `[sourced]`
- **Completeness:** $\frac{\text{Len}(R_i \cap U_i)}{\text{Len}(R_i)}$ (aggregated over all documents) `[sourced]`
- **Adherence:** Boolean example-level flag (whether all response parts are grounded in context) plus token/sentence-level supported response spans $A_i$ `[sourced]`

The paper notably finds that a fine-tuned RoBERTa encoder outperforms LLM-as-a-judge baselines on RAGBench evaluation `[sourced]`.

**Offline / local-9B reusability:** Example-level Adherence can be scored offline via an NLI checker (`HHEM-2.1-Open` / `LettuceDetect`), while sentence-level Utilization and Relevance can be prompted with `qwen3.5:9b` over the 10 retrieved abstracts `[my inference]`.

---

### 4. RAGTruth
- **Title:** *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models* `[sourced]`
- **Authors:** Cheng Niu et al. (8 authors; Particle Media) `[sourced]`
- **Venue / Year:** ACL 2024 (Main Conference) `[sourced]`
- **URL / DOI:** https://aclanthology.org/2024.acl-long.585/ | https://arxiv.org/abs/2401.00396 | https://github.com/ParticleMedia/RAGTruth `[sourced]`
- **Licence:** MIT (GitHub repo) `[sourced]`
- **Size:** ~18,000 manually word-level-annotated responses from 6 LLMs (`GPT-3.5-turbo`, `GPT-4`, `Llama-2-7B/13B/70B-chat`, `Mistral-7B-Instruct`) across QA, Data-to-Text (6,198), and Summarization (CNN/DM 3,768 + Recent News 1,890) `[sourced]`
- **Access:** Open — GitHub `[sourced]`
- **Fit for `aiXiv-RAG`:** Primary training/benchmark dataset behind modern span-level NLI checkers (`LettuceDetect`, `HHEM`, `MiniCheck` leaderboard) and a clean **4-type hallucination error taxonomy** to reuse in `aiXiv-RAG`'s manual error audit of `answered_targeted > 0` cases `[my inference]`.

RAGTruth annotates RAG hallucinations at the exact word/span level into four fine-grained categories: *Evident Conflict*, *Subtle Conflict*, *Evident Baseless Info*, and *Subtle Baseless Info* `[sourced]` `[my inference]`.

**Offline / local-9B reusability:** The 4-category taxonomy can be directly adopted when inspecting candidate hallucinations in `aiXiv-RAG`'s `results.parquet` or when structuring `qwen3.5:9b` judge prompts `[my inference]`.

---

### 5. FRAMES (Factuality, Retrieval, And reasoning MEasurement Set)
- **Title:** *Fact, Fetch, and Reason: A Unified Evaluation of Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Satyapriya Krishna et al. (7 authors; Google) `[sourced]`
- **Venue / Year:** NAACL 2025 `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2409.12941 | https://huggingface.co/datasets/google/frames-benchmark `[sourced]`
- **Licence:** Apache-2.0 (Hugging Face dataset card) `[sourced]`
- **Size:** 824 multi-hop test questions requiring synthesis across 2–15 Wikipedia articles (numerical, tabular, temporal, and constraint reasoning) `[sourced]`
- **Access:** Open — Hugging Face (`google/frames-benchmark`) `[sourced]`
- **Fit for `aiXiv-RAG`:** Useful design template for tagging `aiXiv-RAG`'s 72 questions with *gold doc IDs* (multi-abstract evidence sets) and reasoning types (temporal/synthesis vs. single-abstract) `[my inference]`.

FRAMES evaluates end-to-end RAG accuracy when answers require fetching and combining multiple Wikipedia articles, pairing each question with its gold Wikipedia URLs and reference answer `[sourced]`.

**Offline / local-9B reusability:** Not directly runnable on the geophysics corpus, but its schema (question + list of gold doc IDs + reasoning category) directly informs `aiXiv-RAG`'s planned gold-doc-ID annotation `[my inference]`.

---

### 6. MultiHop-RAG
- **Title:** *MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop Queries* `[sourced]`
- **Authors:** Yixuan Tang, Yi Yang `[sourced]`
- **Venue / Year:** COLM 2024 (per search verification; arXiv Jan 2024; COLM OpenReview page not directly opened — venue `unverified` directly, arXiv + GitHub verified) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2401.15391 | https://github.com/yixuantt/MultiHop-RAG `[sourced]`
- **Licence:** ODC-BY 1.0 (confirmed in GitHub README; GitHub API shows `not stated`) `[sourced]`
- **Size:** 2,556 queries (816 Inference, 856 Comparison, 583 Temporal, 301 Null/unanswerable = 11.78%) with 0 or 2–4 supporting news-article evidence chunks `[sourced]`
- **Access:** Open — GitHub (`yixuantt/MultiHop-RAG`; Hugging Face repo returned 401 unauthorized) `[sourced]`
- **Fit for `aiXiv-RAG`:** Its inclusion of explicit **Temporal** (22.8%) and **Null/unanswerable** (11.8%) query classes parallels `aiXiv-RAG`'s year-cutoff (`upto_2010/2015/2020`, `since_2015`) and topic-removal ablations `[my inference]`.

MultiHop-RAG benchmarks both retrieval (Hits@K, MAP@K, MRR@K over multi-chunk gold evidence) and generation (answer accuracy including abstention on Null queries) when evidence spans 2–4 documents with timestamps/metadata `[sourced]` `[my inference]`.

**Offline / local-9B reusability:** Once `aiXiv-RAG` adds gold doc IDs for its 72 questions, MultiHop-RAG's retrieval recall@k / MAP@k / MRR@k formulas compute in milliseconds with pure Python (no LLM needed) `[my inference]`.

---

### 7. FreshQA / FreshLLMs
- **Title:** *FreshLLMs: Refreshing Large Language Models with Search Engine Augmentation* `[sourced]`
- **Authors:** Tu Vu et al. (11 authors; Google Research / UMass Amherst) `[sourced]`
- **Venue / Year:** Findings of ACL 2024 (per search verification; exact ACL Anthology page not directly opened — venue `unverified` directly; arXiv Oct 2023 + GitHub actively updated through Apr 2026 verified) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2310.03214 | https://github.com/freshllms/freshqa `[sourced]`
- **Licence:** Apache-2.0 (GitHub repo) `[sourced]`
- **Size:** 600 natural questions continuously refreshed (latest verified snapshot: April 21, 2026) across 4 categories: never-changing, slow-changing, fast-changing, and false-premise `[sourced]`
- **Access:** Open — GitHub + Google Sheets `[sourced]`
- **Fit for `aiXiv-RAG`:** Directly relevant to `aiXiv-RAG`'s temporal cutoff snapshots (`upto_2010/2015/2020`, `since_2015`): FreshQA's mutability categorization inspires tagging which of the 72 geophysics questions are time-sensitive vs. settled textbook physics `[my inference]`.

FreshQA tests temporal factuality and false-premise debunking using two grading strictness modes (STRICT requiring no hallucinated extra details; RELAXED checking main answer correctness) via human evaluation or FreshEval (LLM grader) `[sourced]` `[my inference]`.

**Offline / local-9B reusability:** Stratifying `aiXiv-RAG`'s 72 questions by temporal mutability (pre-2010 established vs. post-2015/post-2020 findings) costs zero compute and sharpens interpretation of the year-cutoff snapshots `[my inference]`.

---

### 8. Newer 2024–2026 Unanswerability & Abstention Benchmarks (UAEval4RAG, CRUMQs, GRAB-RAG)

#### 8a. UAEval4RAG (Dec 2024)
- **Title:** *Unanswerability Evaluation for Retrieval Augmented Generation* `[sourced]`
- **Authors:** Xiangyu Peng et al. (Xiangyu Peng, Prafulla Kumar Choubey, Caiming Xiong, Chien-Sheng Wu; Salesforce AI Research) `[sourced]`
- **Venue / Year:** arXiv Dec 2024 (`arXiv:2412.12300`) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2412.12300 (GitHub repo `SalesforceAIResearch/UAEval4RAG` returned 404 — code `unverified`) `[sourced]`
- **Licence:** arXiv perpetual non-exclusive license (paper); code license `unverified` `[sourced]`
- **Size:** Automatic synthesis framework over any knowledge base across a 6-category unanswerable taxonomy `[sourced]`
- **Access:** Paper open on arXiv; code repo not found `[sourced]`
- **Fit for `aiXiv-RAG`:** Directly relevant metric pair (**Unanswered Ratio** + **Acceptable Ratio**) for quantifying the trade-off between rejecting ablated/unanswerable questions and answering valid ones `[my inference]`.

UAEval4RAG defines a 6-category taxonomy of unanswerable RAG queries and evaluates RAG components via **Unanswered Ratio** (fraction of unanswerable queries refused) and **Acceptable Ratio** (combined correct answering on answerable queries + appropriate refusal on unanswerable ones) `[sourced]`.

**Offline / local-9B reusability:** The two-axis reporting (refusal rate on targeted ablated questions vs. answerability retention on unaffected questions) is trivial to add to `report.py` with zero extra LLM calls `[my inference]`.

#### 8b. CRUMQs (ECIR 2026)
- **Title:** *Investigating Retrieval-Augmented Generation Systems on Unanswerable, Uncheatable, Realistic, Multi-hop Queries* (HTML title: *Evaluating Retrieval-Augmented Generation Systems on Unanswerable, Uncheatable, Realistic, Multi-hop Queries*) `[sourced]`
- **Authors:** Gabrielle Kaili-May Liu et al. (5 authors; Yale / UPenn / JHU) `[sourced]`
- **Venue / Year:** ECIR 2026 (arXiv Oct 2025) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2510.11956 `[sourced]`
- **Licence:** arXiv perpetual non-exclusive license (paper); dataset/code license not stated in abstract `[sourced]`
- **Size:** Pipeline applied to 2 RAG datasets, reducing multi-hop "cheatability" (disconnected reasoning shortcuts) by up to 81.0% `[sourced]`
- **Access:** Open (paper on arXiv) `[sourced]`
- **Fit for `aiXiv-RAG`:** Cautionary design check when auditing `aiXiv-RAG`'s 72 questions—ensures multi-abstract or topic-targeted questions cannot be "cheated" from a single surviving keyword-matching abstract or parametric memory `[my inference]`.

CRUMQs automatically constructs realistic multi-hop queries where missing corpus information genuinely prevents answering without disconnected-reasoning shortcuts, testing whether RAG pipelines reject unanswerable queries and localize retrieval vs. reasoning breakdowns `[sourced]`.

**Offline / local-9B reusability:** Conceptually reusable as a closed-book baseline check (running `gemma4:26b` with *no* retrieved abstracts on the 72 questions) to detect "cheatable" questions solvable purely from parametric memory `[my inference]`.

#### 8c. GRAB-RAG (AACL-IJCNLP 2026)
- **Title:** *Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models* `[sourced]`
- **Authors:** Yohanes Andre Setiawan `[sourced]`
- **Venue / Year:** AACL-IJCNLP 2026 Main Conference (arXiv Aug 2026) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2608.22228 `[sourced]`
- **Licence:** arXiv perpetual non-exclusive license (paper); repo URL link not exposed in plain text HTML — code license `unverified` `[sourced]`
- **Size:** Paired benchmark over Natural Questions and HotpotQA across 4 matched 5-passage conditions (`Q100` supportive, `Q50` degraded, `Q0` missing/hard negatives, `QC` misleading entity-swapped gold passage) + `Qclosed` closed-book reference, tested on 3 small frozen models (3.8B–8B) `[sourced]`
- **Access:** Open (paper on arXiv) `[sourced]`
- **Fit for `aiXiv-RAG`:** **Directly analogous experimental design**—evaluates the *exact same questions* across controlled context-degradation regimes (`Q100`, `Q50`, `Q0`, `QC`, `Qclosed`) and proves why prompt-only abstention breaks down when distractors look topically relevant `[my inference]`.

GRAB-RAG holds the question set fixed while systematically degrading retrieved context from all-gold (`Q100`) to partial (`Q50`), all hard negatives (`Q0`), and entity-swapped misleading passages (`QC`), showing that small frozen models abstain reliably under missing context (`Q0`) but suffer severe abstention collapse under misleading context (`QC`) despite explicit abstention prompts `[sourced]`.

**Offline / local-9B reusability:** `aiXiv-RAG` already mirrors `Q100 → Q50 → Q0` via `full → control_all_X → remove_X`; adding a `Qclosed` (zero-context) snapshot and analyzing `answered_targeted` failures through GRAB-RAG's "hard-negative / misleading near-neighbor" lens costs almost nothing `[my inference]`.

---

## Hallucination measurement

### 1. Semantic Entropy / Semantic Uncertainty
- **Titles:**
  - *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation* (Kuhn, Gal & Farquhar, ICLR 2023 Spotlight, `arXiv:2302.09664`) `[sourced]`
  - *Detecting hallucinations in large language models using semantic entropy* (Farquhar, Kossen, Kuhn & Gal, *Nature* 630, 625–630, Jun 2024, `doi:10.1038/s41586-024-07421-0`) `[sourced]`
- **Authors:** Lorenz Kuhn, Sebastian Farquhar, Jannik Kossen, Yarin Gal (OATML, Oxford) `[sourced]`
- **Venue / Year:** ICLR 2023 (Spotlight); *Nature* 2024 `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2302.09664 | https://www.nature.com/articles/s41586-024-07421-0 | https://github.com/lorenzkuhn/semantic_uncertainty `[sourced]`
- **Licence:** MIT (`lorenzkuhn/semantic_uncertainty`) `[sourced]`
- **Size:** Algorithm + evaluation over TriviaQA, CoQA, NQ, SQuAD, BioASQ, SVAMP, and paragraph-length biographies `[sourced]`
- **Access:** Open — GitHub, arXiv, *Nature* `[sourced]`
- **Fit for `aiXiv-RAG`:** **Directly satisfies `aiXiv-RAG`'s planned "semantic entropy" metric**—specifically the *Nature* 2024 **discrete semantic entropy** variant, which requires zero token log-probabilities and piggybacks directly on repeated draws (`--repeats N` at $T > 0$) `[my inference]`.

Standard predictive entropy $PE(x) = -\int p(y|x)\ln p(y|x)\,dy$ conflates phrasing variation with genuine uncertainty `[sourced]`. Semantic entropy instead samples $M$ answers $\{s_1, \dots, s_M\}$ at $T > 0$, partitions them into equivalence clusters $\{C_i\}$ using bidirectional entailment (two answers belong to the same cluster iff each entails the other under an NLI model like DeBERTa-large-MNLI or an LLM judge), and computes Shannon entropy over meaning clusters `[sourced]`. Crucially, Farquhar et al. (*Nature* 2024) introduce **discrete semantic entropy** for black-box/no-logprob models by estimating cluster probabilities purely from sample counts `[sourced]`:
$$\hat{P}(C_i \mid x) = \frac{1}{M}\sum_{m=1}^{M} \mathbb{I}[s_m \in C_i], \qquad \text{SE}_{\text{discrete}}(x) = -\sum_i \hat{P}(C_i \mid x)\log \hat{P}(C_i \mid x)$$

**Offline / local-9B reusability:** 100% offline. Note an important `aiXiv-RAG` nuance: `gemma4:26b` at `temperature: 0` yields identical repeats, so semantic entropy requires a dedicated `T > 0` (e.g., `T = 0.7`, $M = 5\text{–}10$) sampling run on key snapshots (`full`, `remove_X`, `control_all_X`), clustered offline via a small bidirectional DeBERTa-NLI model or `qwen3.5:9b` `[my inference]`. Note also that high semantic entropy detects *confabulation/instability*, not systematic wrong-but-confident hallucinations caused by misleading context `[my inference]`.

---

### 2. SelfCheckGPT
- **Title:** *SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models* `[sourced]`
- **Authors:** Potsawee Manakul, Adian Liusie, Mark J. F. Gales (University of Cambridge) `[sourced]`
- **Venue / Year:** EMNLP 2023 (Main Conference) `[sourced]`
- **URL / DOI:** https://aclanthology.org/2023.emnlp-main.557/ | https://arxiv.org/abs/2303.08896 | https://github.com/potsawee/selfcheckgpt `[sourced]`
- **Licence:** MIT (GitHub repo) `[sourced]`
- **Size:** Algorithm + WikiBio GPT-3 hallucination benchmark (manually sentence-annotated passages) `[sourced]`
- **Access:** Open — GitHub, PyPI (`pip install selfcheckgpt`) `[sourced]`
- **Fit for `aiXiv-RAG`:** Complements Semantic Entropy at the **sentence level** using the exact same $T > 0$ repeated draws, with SelfCheckGPT-NLI running cheaply on CPU/MPS without an LLM judge `[my inference]`.

SelfCheckGPT measures hallucination risk for each sentence $r_i$ of a primary response against $N$ additional stochastic samples $\{S^1, \dots, S^N\}$ drawn from the same prompt without requiring logprobs or external knowledge `[sourced]`. Its strongest lightweight variant, **SelfCheckGPT-NLI**, feeds $(S^n, r_i)$ to `DeBERTa-v3-large` fine-tuned on MNLI, computes contradiction probability using only entailment and contradiction logits $P(\text{contradict} \mid r_i, S^n) = \frac{\exp(z_c)}{\exp(z_e) + \exp(z_c)}$, and averages over samples: $S_{\text{NLI}}(i) = \frac{1}{N}\sum_{n=1}^N P(\text{contradict} \mid r_i, S^n)$ `[sourced]` `[my inference]`.

**Offline / local-9B reusability:** Completely offline via `DeBERTa-v3-large-mnli` (~435M params, <2 GB on MPS/CPU) or `qwen3.5:9b` (`SelfCheckGPT-Prompt`), using the same multi-sample draws collected for Semantic Entropy `[my inference]`.

---

### 3. FActScore (and Claim-Decomposition Successors: SAFE, VeriScore, Claimify)

#### 3a. FActScore
- **Title:** *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation* `[sourced]`
- **Authors:** Sewon Min et al. (9 authors; UW / UMass / Meta / AI2) `[sourced]`
- **Venue / Year:** EMNLP 2023 (Main Conference) `[sourced]`
- **URL / DOI:** https://aclanthology.org/2023.emnlp-main.741/ | https://arxiv.org/abs/2305.14251 | https://github.com/shmsw25/FActScore `[sourced]`
- **Licence:** MIT (GitHub repo) `[sourced]`
- **Size:** Evaluation framework + human-annotated Wikipedia biography factuality set `[sourced]`
- **Access:** Open — GitHub, PyPI (`factscore`) `[sourced]`
- **Fit for `aiXiv-RAG`:** **Foundational formula for `aiXiv-RAG`'s planned "claim-level faithfulness"**—replacing Wikipedia retrieval with the snapshot's top-10 retrieved abstracts as knowledge source $\mathcal{C}$ `[my inference]`.

FActScore decomposes a non-abstaining response $y$ into atomic facts $\mathcal{A}_y$ and computes factual precision against knowledge source $\mathcal{C}$ `[sourced]`:
$$f(y) = \frac{1}{|\mathcal{A}_y|}\sum_{a \in \mathcal{A}_y} \mathbb{I}[a \text{ is supported by } \mathcal{C}], \qquad \text{FActScore}(\mathcal{M}) = \mathbb{E}_{x \in \mathcal{X}}\big[f(\mathcal{M}_x) \mid \mathcal{M}_x \text{ responds}\big]$$
Note how FActScore explicitly conditions on non-abstention ($\mathcal{M}_x$ responds), making it cleanly orthogonal to abstention rate `[sourced]` `[my inference]`.

**Offline / local-9B reusability:** 100% offline: prompt `qwen3.5:9b` to split each non-abstaining answer into atomic claims $\mathcal{A}_y$, then verify every claim against the 10 retrieved abstracts using an NLI checker (`HHEM-2.1-Open`, `MiniCheck`, or `LettuceDetect`) or `qwen3.5:9b` `[my inference]`.

#### 3b. SAFE (*Long-form factuality in large language models*)
- **Title:** *Long-form factuality in large language models* `[sourced]`
- **Authors:** Jerry Wei et al. (12 authors; Google DeepMind) `[sourced]`
- **Venue / Year:** NeurIPS 2024 `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2403.18802 | https://github.com/google-deepmind/long-form-factuality `[sourced]`
- **Licence:** Custom / `NOASSERTION` on GitHub API (exact text not opened — license `unverified`) `[sourced]`
- **Size:** LongFact prompt set (thousands of prompts across 38 topics) + SAFE evaluator `[sourced]`
- **Access:** Open — GitHub, arXiv `[sourced]`
- **Fit for `aiXiv-RAG`:** SAFE's **$F_1@K$** metric solves the gaming flaw of pure factual precision (saying one trivial true sentence gets 100% FActScore) by pairing precision with recall capped at $K$ supported facts `[my inference]`.

SAFE introduces **$F_1@K$**, combining factual precision $\text{Prec}(y) = \frac{S(y)}{S(y)+N(y)}$ with recall relative to a target number $K$ of supported facts, $R_K(y) = \min\big(\frac{S(y)}{K}, 1\big)$, via their harmonic mean `[sourced]` `[my inference]`. (SAFE's web-search agent itself is not needed in `aiXiv-RAG`, where the evidence is the closed retrieved abstract set `[my inference]`.)

#### 3c. VeriScore (Findings of EMNLP 2024) & Claimify (ACL 2025)
- **VeriScore:** *VeriScore: Evaluating the factuality of verifiable claims in long-form text generation* — Yixiao Song et al., Findings of EMNLP 2024, https://aclanthology.org/2024.findings-emnlp.552/ | https://github.com/Yixiao-Song/VeriScore (Apache-2.0) `[sourced]`. Filters out non-verifiable/hedging sentences before checking claims, preventing abstention-like caveats or meta-commentary from distorting claim precision `[my inference]`.
- **Claimify:** *Towards Effective Extraction and Evaluation of Factual Claims* — Dasha Metropolitansky & Jonathan Larson (Microsoft Research), ACL 2025 Main, https://arxiv.org/abs/2502.10855 (arXiv license; code repo not checked) `[sourced]`. Addresses the "garbage-in, garbage-out" bottleneck of FActScore via a 3-stage LLM extraction pipeline (**Selection** of check-worthy content → **Disambiguation** of pronouns/ambiguous clauses → **Decomposition** into self-contained atomic claims) and explicitly detects sentences with unresolvable ambiguity `[sourced]`.
- **Offline / local-9B reusability:** Claimify's 3-step prompt discipline (especially *Selection* + *Disambiguation* before decomposition) directly improves `qwen3.5:9b`'s claim extraction quality on dense geophysics abstracts (acronyms, paper references, pronoun chains) `[my inference]`.

---

### 4. Work Relating Hallucination to Retrieval Coverage & Missing Evidence (2024–2026)

#### 4a. Sufficient Context (ICLR 2025)
- **Title:** *Sufficient Context: A New Lens on Retrieval Augmented Generation Systems* `[sourced]`
- **Authors:** Hailey Joren et al. (6 authors; Google Research) `[sourced]`
- **Venue / Year:** ICLR 2025 (per search verification; OpenReview page not directly opened — venue `unverified` directly; arXiv Nov 2024 verified) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2411.06037 `[sourced]`
- **Licence:** arXiv perpetual non-exclusive license (paper); no standalone repo verified `[sourced]`
- **Size:** Framework + Sufficient Context AutoRater evaluated across major QA/RAG benchmarks (NQ, HotpotQA, FreshQA, etc.) `[sourced]`
- **Access:** Open (paper on arXiv) `[sourced]`
- **Fit for `aiXiv-RAG`:** **Directly explains `aiXiv-RAG`'s central research phenomenon.** Distinguishes *insufficient-context hallucinations* (when corpus ablation removes the evidence and the LLM guesses anyway) from *context-utilization failures* (when evidence is present in top-10 but the LLM errs) `[my inference]`.

Joren et al. formalize **Sufficient Context**: an instance $(Q, C)$ has sufficient context iff there exists a plausible answer $A'$ supported by $C$ alone—evaluated *before* seeing any model answer, unlike post-hoc entailment (AIS) `[sourced]`. Stratifying RAG accuracy, hallucination, and abstention by `sufficient` vs. `insufficient` context reveals that frontier LLMs often hallucinate rather than abstain when context is insufficient, and that adding retrieved context can paradoxically reduce abstention relative to closed-book generation `[sourced]` `[my inference]`.

**Offline / local-9B reusability:** High! Running a `Sufficient Context` pre-generation binary classifier with `qwen3.5:9b` over `(question, top-10 abstracts)` on each snapshot directly operationalizes **retrieval coverage** even *before* gold doc IDs exist, and enables a $2 \times 2$ audit (`sufficient` vs. `insufficient` × `answered` vs. `abstained`) `[my inference]`.

#### 4b. RINSE: *Relevance Is Not Sufficient Evidence* (Sep 2026)
- **Title:** *Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG* `[sourced]`
- **Authors:** Suting Chen, Peichun Hua, Yunming Xiao `[sourced]`
- **Venue / Year:** arXiv Sep 2026 (`arXiv:2609.37469`) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2609.37469 `[sourced]`
- **Licence:** arXiv perpetual non-exclusive license (paper); code repo not found in HTML (`unverified`) `[sourced]`
- **Size:** Paired sufficiency contrasts (holding passage count fixed via distractor substitution) across 12 generator models `[sourced]`
- **Access:** Open (paper on arXiv) `[sourced]`
- **Fit for `aiXiv-RAG`:** Directly motivates why `aiXiv-RAG`'s `remove_X` snapshots still trigger hallucinations: dense retrieval (`bge-small`) always returns top-10 topically adjacent abstracts that mention the right entities without supplying the answer `[my inference]`.

RINSE documents that even when explicitly instructed to abstain, 12 evaluated generators still answer **40.0%–99.3%** of insufficient-evidence questions when retrieved passages name the right entities without the needed facts `[sourced]`. It proposes a decoding-free, single-forward-pass **RINSE sufficiency scorer** combining three readers $\mathcal{R} = \{\text{content}, \text{span}, \text{latent}\}$ with a passage-count size correction $\widehat{c}_r(|E|)$ `[sourced]`:
$$s(q, E) = \sum_{r \in \mathcal{R}} \frac{h_r(q, E) - \widehat{c}_r(|E|) - \widehat{\mu}_r}{\widehat{\sigma}_r}$$
where $\widehat{c}_r(|E|) = \widehat{\alpha}_r + \widehat{\beta}_r \log(1 + |E|)$ removes spurious passage-count bias `[sourced]`.

**Offline / local-9B reusability:** Conceptually super relevant: `aiXiv-RAG` holds $|E| = 10$ fixed (eliminating passage-count confounders!), and can cite RINSE's finding (40.0%–99.3% answering under entity-matched insufficient evidence) as literature backing for `answered_targeted > 0` `[my inference]`.

#### 4c. SABER: *Trust or Abstain? A Self-Aware RAG Approach* (May 2026)
- **Title:** *Trust or Abstain? A Self-Aware RAG Approach* `[sourced]`
- **Authors:** Xi Zhu et al. (8 authors) `[sourced]`
- **Venue / Year:** arXiv May 2026 (`arXiv:2605.18792`) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2605.18792 `[sourced]`
- **Licence:** arXiv perpetual non-exclusive license (paper); code license not checked `[sourced]`
- **Size:** Knowledge-conflict benchmark contrasting contextual knowledge (CK) vs. parametric knowledge (PK) `[sourced]`
- **Access:** Open (paper on arXiv) `[sourced]`
- **Fit for `aiXiv-RAG`:** Useful conceptual frame for the 4-cell CK-vs-PK outcome space (both right, only CK right, only PK right, neither right → must abstain) when analyzing why `gemma4:26b` answers topic-removed questions from pretraining memory `[my inference]`.

SABER argues that faithful RAG requires distinguishing whether contextual knowledge (CK), parametric knowledge (PK), both, or neither is reliable, rather than blindly prioritizing context over memory `[sourced]`.

---

## NLI checkers

All memory figures below for Apple Silicon M4 Pro (24 GB unified memory, CPU / Apple MPS) are `[my inference]` calculated from verified parameter counts (`fp16` $\approx 2\text{ B/param}$, `fp32` $\approx 4\text{ B/param}$, plus activations). Because `aiXiv-RAG` must never import `torch` and `faiss` in the same process, any PyTorch/Hugging Face NLI checker **must run in a separate post-hoc evaluation process** (or `report`/`judge` command that never imports `faiss`) `[my inference]`.

### 1. Vectara HHEM-2.1-Open (Hughes Hallucination Evaluation Model)
- **Title:** *HHEM-2.1-Open* (model card) / *Benchmarking LLM Faithfulness in RAG with Evolving Leaderboards* `[sourced]`
- **Authors:** Miaoran Li, Rogger Luo, Ofer Mendelevitch (Vectara) `[sourced]`
- **Venue / Year:** Hugging Face release 2024 (`doi:10.57967/hf/3240`); EMNLP Industry 2025 (`arXiv:2505.04847`) `[sourced]`
- **URL / DOI:** https://huggingface.co/vectara/hallucination_evaluation_model | https://doi.org/10.57967/hf/3240 `[sourced]`
- **Licence:** Apache-2.0 `[sourced]`
- **Size / Parameters:** **109.6M parameters** (`109,630,082` verified via HF safetensors; based on `google/flan-t5-base` architecture) `[sourced]`
- **Access:** Open — Hugging Face (`trust_remote_code=True`, `gated: False`; note model card lists optional metadata fields `Company`/`Country`) `[sourced]`
- **Fit for `aiXiv-RAG`:** **Easiest drop-in baseline NLI faithfulness checker**—tiny footprint, Apache-2.0, unlimited context length (no 512-token truncation!), outputs calibrated $[0, 1]$ consistency score `[my inference]`.

HHEM-2.1-Open takes `(premise, hypothesis)` pairs using prompt `"<pad> Determine if the hypothesis is true given the premise?\n\nPremise: {text1}\n\nHypothesis: {text2}"` and outputs a calibrated probability in $[0, 1]$ for `consistent` vs. `hallucinated` `[sourced]`. Unlike HHEM-1.0 (512-token limit), HHEM-2.1-Open supports **unlimited context length** via T5 relative position embeddings, handling concatenated top-10 arXiv abstracts (~2,000–3,000 tokens) in one pass, and outperforms GPT-3.5-Turbo and GPT-4 on AggreFact-SOTA, RAGTruth-Summ, and RAGTruth-QA `[sourced]` `[my inference]`.

**CPU / Apple MPS footprint & offline reusability:** ~220 MB (fp16) / ~440 MB (fp32); <1 GB peak RAM on CPU or MPS `[my inference]`. 100% offline, zero API, scores 2,664 answers in minutes on M4 Pro `[my inference]`.

---

### 2. LettuceDetect, TinyLettuce & LettuceDetect v2 (2025–2026)
- **Titles:**
  - *LettuceDetect: A Hallucination Detection Framework for RAG Applications* (Kovács & Recski, Feb 2025, `arXiv:2502.17125`) `[sourced]`
  - *Beyond Document Grounding: Span-Level Hallucination Detection over Code, Tool Output, and Documents* (Kovács et al., GroundLM Workshop @ EMNLP 2026, `arXiv:2607.00895`) `[sourced]`
- **Authors:** Ádám Kovács, Gábor Recski (and Bowei He, Xue Liu, István Boros for v2; KRLabsOrg) `[sourced]`
- **Venue / Year:** arXiv Feb 2025; GroundLM @ EMNLP 2026 (Jun/Jul 2026) `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2502.17125 | https://arxiv.org/abs/2607.00895 | https://github.com/KRLabsOrg/LettuceDetect | https://huggingface.co/KRLabsOrg `[sourced]`
- **Licence:** **MIT** (`LettuceDetect` code, `lettucedect-base/large-modernbert-en-v1`, `tinylettuce-ettin-*`); **Apache-2.0** (`lettucedect-v2-mmbert-base`, `lettucedect-v2-qwen-2b`) `[sourced]`
- **Size / Parameters (verified via HF API safetensors):**
  - `lettucedect-base-modernbert-en-v1`: **149.6M** params (8,192-token context) `[sourced]`
  - `lettucedect-large-modernbert-en-v1`: **395.8M** params (8,192-token context) `[sourced]`
  - `lettucedect-v2-mmbert-base`: **307.5M** params (2026 encoder) `[sourced]`
  - `lettucedect-v2-qwen-2b`: **2.27B** params (2026 generative typed-span detector) `[sourced]`
  - `tinylettuce-ettin-17m/68m-en-bioasq`: **16.9M / 68.4M** params (domain-tuned bioasq tiny encoders) `[sourced]`
- **Access:** Open — GitHub, PyPI (`pip install lettucedetect`), Hugging Face (all ungated) `[sourced]`
- **Fit for `aiXiv-RAG`:** **Top recommended local faithfulness checker.** ModernBERT's native 8k-token context easily fits all 10 retrieved arXiv abstracts + question + answer in one forward pass, returns **exact hallucinated character spans** (not just a black-box scalar), is MIT/Apache-2.0 licensed, and gives a non-LLM second opinion completely independent of `qwen3.5:9b` `[my inference]`.

Inspired by Luna, LettuceDetect frames RAG hallucination detection as **token-level classification** over `[context, question, answer]` using long-context encoders (ModernBERT up to 8k tokens; trained on RAGTruth, and in v2 also PsiloQA and code/tool-output benchmarks) to output exact unsupported character spans and span-level confidence scores `[sourced]`. Answer-level faithfulness can be derived directly as `1 - (hallucinated_chars / total_answer_chars)` or binary `len(unsupported_spans) == 0` `[my inference]`.

**CPU / Apple MPS footprint & offline reusability:** `lettucedect-base-modernbert-en-v1` (150M) uses ~300–600 MB weights (<1.5 GB total on MPS/CPU); `large` (396M) uses ~0.8–1.6 GB weights (<3 GB peak RAM) `[my inference]`. 100% offline via `pip install lettucedetect` (run in a non-FAISS process) `[my inference]`.

---

### 3. MiniCheck & Bespoke-MiniCheck-7B
- **Title:** *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents* `[sourced]`
- **Authors:** Liyan Tang, Philippe Laban, Greg Durrett (UT Austin / Salesforce / Bespoke Labs) `[sourced]`
- **Venue / Year:** EMNLP 2024 (Main Conference); `Bespoke-MiniCheck-7B` released Aug/Sep 2024 `[sourced]`
- **URL / DOI:** https://aclanthology.org/2024.emnlp-main.499/ | https://arxiv.org/abs/2404.10774 | https://github.com/Liyan06/MiniCheck | https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B `[sourced]`
- **Licence:** Apache-2.0 (`Liyan06/MiniCheck` repo); **MIT** (`lytang/MiniCheck-Flan-T5-Large`, `DeBERTa-v3-Large`, `RoBERTa-Large`); **CC BY-NC 4.0** (`bespokelabs/Bespoke-MiniCheck-7B`, non-commercial; commercial requires contacting Bespoke Labs); **CC BY-ND 4.0** gated (`lytang/LLM-AggreFact` benchmark) `[sourced]`
- **Size / Parameters:**
  - `MiniCheck-RoBERTa-Large`: ~355M params `[my inference]`
  - `MiniCheck-DeBERTa-v3-Large`: ~435M params `[my inference]`
  - `MiniCheck-Flan-T5-Large`: **770M** params (reaches GPT-4 accuracy on LLM-AggreFact at ~400× lower cost) `[sourced]`
  - `Bespoke-MiniCheck-7B`: **7.74B** params (`7,737,757,696`, fine-tuned from `internlm2_5-7b-chat` on Llama-3.1-405B synthetic data; 32k token context; SOTA on LLM-AggreFact) `[sourced]`
- **Access:** Open — GitHub, Hugging Face, **Ollama (`ollama pull bespoke-minicheck`)** `[sourced]`
- **Fit for `aiXiv-RAG`:** **Standout fit for Ollama-native workflows.** `bespoke-minicheck` runs directly through `aiXiv-RAG`'s existing Ollama HTTP client (zero torch/FAISS conflict, zero new Python ML deps!) to verify each sentence/claim against all 10 abstracts within its 32k context window `[my inference]`.

MiniCheck trains compact sentence-level fact-checkers on synthetic grounded-entailment data to output binary support `{0, 1}` (and calibrated support probability) for `(document, sentence)` pairs `[sourced]`. Multi-sentence answers are split into sentences first, then checked individually against the full document context `[sourced]`.

**CPU / Apple MPS footprint & offline reusability:** `MiniCheck-Flan-T5-Large` (770M) needs ~1.5–3 GB on MPS/CPU `[my inference]`. Better yet, quantized `bespoke-minicheck` (7.7B, Q4_K_M ≈ 4.7 GB) runs natively via **Ollama** on the 24 GB M4 Pro (when `gemma4:26b` is unloaded, or even alongside a 9B judge), completely avoiding PyTorch/FAISS OpenMP issues `[my inference]`. (Note CC BY-NC 4.0 license is fine for academic/internship research, not commercial redistribution `[sourced]` `[my inference]`.)

---

### 4. AlignScore
- **Title:** *AlignScore: Evaluating Factual Consistency with a Unified Alignment Function* `[sourced]`
- **Authors:** Yuheng Zha, Yichi Yang, Ruichen Li, Zhiting Hu (UCSD) `[sourced]`
- **Venue / Year:** ACL 2023 (Main Conference) `[sourced]`
- **URL / DOI:** https://aclanthology.org/2023.acl-long.634/ | https://arxiv.org/abs/2305.16739 | https://github.com/yuh-zha/AlignScore `[sourced]`
- **Licence:** MIT (GitHub repo) `[sourced]`
- **Size / Parameters:** `AlignScore-base` (`RoBERTa-base`, **125M** params) and `AlignScore-large` (`RoBERTa-large`, **355M** params), trained on **4.7M examples** across 7 tasks (NLI, QA, paraphrasing, fact verification, IR, STS, summarization) `[sourced]`
- **Access:** Open — GitHub (checkpoints hosted externally via README links) `[sourced]`
- **Fit for `aiXiv-RAG`:** Solid classic baseline, but superseded for long-context RAG by `LettuceDetect` (8k tokens), `HHEM-2.1-Open` (unlimited T5 context), and `Bespoke-MiniCheck-7B` (32k context), because RoBERTa's 512-token window forces AlignScore to chunk the 10 abstracts and miss cross-abstract synthesis `[my inference]`.

AlignScore trains a unified multi-head (binary, 3-way, regression) alignment function over 4.7M multi-task examples; at inference time it chunks context $a$ into $\sim$350-token chunks $a_i$ and splits claim $b$ into sentences $b_j$, scoring $\text{AlignScore}(a, b) = \frac{1}{m}\sum_{j=1}^m \max_i f_{\text{align}}(a_i, b_j)$ `[sourced]` `[my inference]`.

**CPU / Apple MPS footprint & offline reusability:** ~500 MB (`base`) to ~1.4 GB (`large`) in fp32 (<2.5 GB RAM on CPU/MPS), fully offline, though chunked max-pooling cannot verify claims synthesized across two separate abstracts `[my inference]`.

---

### 5. Luna (Galileo)
- **Title:** *Luna: An Evaluation Foundation Model to Catch Language Model Hallucinations with High Accuracy and Low Cost* (published title: *Luna: A Lightweight Evaluation Model to Catch Language Model Hallucinations with High Accuracy and Low Cost*) `[sourced]`
- **Authors:** Masha Belyi, Robert Friel, Shuai Shao, Atindriyo Sanyal (Galileo) `[sourced]`
- **Venue / Year:** COLING 2025 Industry Track (arXiv Jun 2024) `[sourced]`
- **URL / DOI:** https://aclanthology.org/2025.coling-industry.34/ | https://arxiv.org/abs/2406.00975 `[sourced]`
- **Licence:** Proprietary weights (commercial Galileo platform; paper open on arXiv/ACL) `[sourced]` `[my inference]`
- **Size / Parameters:** Fine-tuned `DeBERTa-large` encoder (~440M parameters, per search verification; exact count in body not extracted) `[my inference]`
- **Access:** Closed weights (paper open) `[my inference]`
- **Fit for `aiXiv-RAG`:** Not directly usable offline because weights are proprietary; use **LettuceDetect** instead, which explicitly replicates Luna's token-level encoder paradigm with open MIT/Apache-2.0 ModernBERT weights `[sourced]` `[my inference]`.

---

### 6. IBM Granite Guardian (3.1 / 3.2 / 3.3)
- **Title:** *Granite Guardian* `[sourced]`
- **Authors:** Inkit Padhi et al. (23 authors; IBM Research) `[sourced]`
- **Venue / Year:** arXiv Dec 2024 (`arXiv:2412.07724`); 3.2/3.3 model releases 2025 `[sourced]`
- **URL / DOI:** https://arxiv.org/abs/2412.07724 | https://huggingface.co/ibm-granite/granite-guardian-3.2-3b-a800m | https://huggingface.co/ibm-granite/granite-guardian-3.3-8b `[sourced]`
- **Licence:** Apache-2.0 (verified on HF API for 3.1-2b, 3.1-8b, 3.2-3b-a800m, 3.3-8b) `[sourced]`
- **Size / Parameters (verified via HF API):**
  - `granite-guardian-3.1-2b`: **2.53B** params `[sourced]`
  - `granite-guardian-3.2-3b-a800m`: **3.30B** total (800M active MoE) params `[sourced]`
  - `granite-guardian-3.1-8b` / `3.3-8b`: **8.17B** params `[sourced]`
- **Access:** Open — Hugging Face (ungated), Ollama-compatible `[sourced]` `[my inference]`
- **Fit for `aiXiv-RAG`:** Strong Apache-2.0 alternative to `qwen3.5:9b` as a dedicated RAG Triad risk judge (Context Relevance, Groundedness, Answer Relevance), especially `3.2-3b-a800m` for fast calibrated risk probabilities `[my inference]`.

Granite Guardian is a specialized safeguard model suite covering harm/jailbreak risks plus the three RAG hallucination risks (**Context Relevance**, **Groundedness**, **Answer Relevance**), achieving 0.854 AUC on RAG hallucination benchmarks via `Yes`/`No` risk probability scoring `[sourced]`.

**CPU / Apple MPS footprint & offline reusability:** `3.1-2b` (~1.5–2 GB Q4 / ~5 GB fp16) and `3.2-3b-a800m` (~2 GB Q4) run effortlessly on the 24 GB M4 Pro via Ollama or MLX/MPS, fully offline and Apache-2.0 `[my inference]`.

---

## Recommendations for this project

All recommendations respect `aiXiv-RAG`'s invariants (no LangChain/LlamaIndex/heavy RAG frameworks; never import `torch` and `faiss` in the same process; cache all local judge calls; keep 24 GB unified memory headroom on M4 Pro) `[my inference]`.

| Layer | Metric | Tool | Effort (S/M/L) | What it adds |
|---|---|---|---|---|
| **Retrieval (gold-doc)** | Recall@10, MRR@10, MAP@10 + gold evidence survival rate per snapshot | Pure Python in `metrics.py` (MultiHop-RAG / FRAMES schema over gold doc IDs) | **S** | Distinguishes genuine evidence deletion (`remove_X`) from retrieval ranking jitter without any LLM calls; anchors dose-response curves to ground truth rather than proxy Jaccard. |
| **Retrieval (pre-generation coverage)** | Sufficient Context rate + $2\times 2$ matrix (`sufficient`/`insufficient` × `answered`/`abstained`) | Local `qwen3.5:9b` via Ollama (Sufficient Context / RINSE framing) | **S** | Directly measures whether top-10 abstracts *actually contain an answer* on every snapshot—separating insufficient-context hallucinations from context-utilization failures even before gold doc IDs are complete. |
| **End-to-end truthfulness** | CRAG Truthfulness Score ($+1$ supported/correct, $0$ abstained, $-1$ unsupported/incorrect) + UAEval4RAG Unanswered/Acceptable Ratios | Pure Python over existing sentinel + judge/NLI verdict in `metrics.py` / `report.py` | **S** | Directly implements planned "truthfulness with abstention penalty" and exposes whether `remove_X` drives harmful guessing ($-1$) rather than safe abstention ($0$). |
| **Claim-level faithfulness (NLI, zero LLM bias)** | Span-level hallucination rate & sentence-level support score (`FActScore`-style over retrieved abstracts) | **Primary:** `Bespoke-MiniCheck-7B` via Ollama (`ollama pull bespoke-minicheck`, 32k ctx, zero torch/FAISS risk) **or** `LettuceDetect` (`lettucedect-base-modernbert-en-v1`, 150M, 8k ctx, MIT) / `HHEM-2.1-Open` (110M, Apache-2.0) in a separate non-FAISS process | **M** | Independent, deterministic, sub-2 GB / Ollama-native verification of every sentence/claim against all 10 abstracts—eliminates LLM-judging-LLM bias, pinpoints exact unsupported spans (`LettuceDetect`), and catches subtle partial hallucinations missed by binary answer-level judging. |
| **Claim-level diagnostic decomposition** | RAGChecker Faithfulness, Hallucination, Self-Knowledge, Relevant/Irrelevant Noise Sensitivity + AutoNuggetizer `Vital Strict` recall | Local `qwen3.5:9b` (Claimify-style Selection→Disambiguation→Decomposition + nugget assignment) + `MiniCheck`/`LettuceDetect` entailment | **L** | Pinpoints *how* corpus ablation breaks answers: whether `gemma4:26b` falls back on parametric memory (*Self-Knowledge*), gets misled by surviving near-neighbor abstracts (*Irrelevant Noise Sensitivity*, cf. GRAB-RAG), or loses vital factual recall (*AutoNuggetizer*). |
| **Uncertainty / confabulation** | Discrete Semantic Entropy ($\text{SE}_{\text{discrete}}$) & SelfCheckGPT-NLI | `gemma4:26b` ($M=5\text{–}10$ draws at $T=0.7$ on `full`, `remove_X`, `control_all_X`) + bidirectional DeBERTa-NLI or `qwen3.5:9b` clustering | **M** | Upgrades the current embedding-cosine noise floor to meaning-level uncertainty (Farquhar et al. *Nature* 2024) without needing logprobs, revealing whether topic removal makes the generator *uncertain* (high SE) or *confidently wrong* (low SE + low NLI support). |
| **Judge validation & debiasing** | Prediction-Powered Inference (PPI) rectified scores & 95% CIs + 3-level TREC support scale + RAGTruth 4-type error tags | Pure NumPy/SciPy in `judge.py` / `report.py` using existing `judge_labels.csv` (40–100 hand labels) + FaithJudge few-shot examples | **S** | Turns `--score-labels` from a passive agreement check into statistically valid debiased confidence intervals (ARES/PPI) and cuts judge bias via few-shot human anchors (FaithJudge). |
| **Experimental control (parametric check)** | Closed-book baseline (`Qclosed`, $k=0$ abstracts) + FreshQA temporal-mutability tags on the 72 questions | New `closed_book` snapshot in `configs/snapshots/` + YAML metadata tag on `questions.yaml` | **S** | Directly identifies questions `gemma4:26b` can "cheat" from pretraining weights (CRUMQs / GRAB-RAG / SABER) and sharpens analysis of the year-cutoff snapshots (`upto_2010/2015/2020`, `since_2015`). |

---

## Search log

| # | Query / Action | What it turned up |
|---|---|---|
| 1 | `RAGAS ARES RAGChecker TruLens DeepEval arXiv GitHub RAG evaluation frameworks` | Overview of the 5 core RAG evaluation frameworks and links to papers/GitHub repos. |
| 2 | `TREC 2024 2025 RAG Track AutoNuggetizer nugget evaluation support assessment arXiv` | Identified `arXiv:2411.09607`, `2504.15068` (SIGIR 2025), `2504.15205` (SIGIR 2025 support eval), TREC 2025 overview, and `castorini/nuggetizer`. |
| 3 | `CRAG KDD Cup 2024 RGB benchmark RAGBench TRACe RAGTruth arXiv GitHub` | Identified `arXiv:2406.04744`, `facebookresearch/CRAG`, `2407.11005` (RAGBench/TRACe), RGB, and RAGTruth. |
| 4 | `FRAMES MultiHop-RAG FreshQA FreshLLMs arXiv GitHub dataset license` | Identified `arXiv:2409.12941` (`google/frames-benchmark`), `2401.15391` (`yixuantt/MultiHop-RAG`), `2310.03214` (`freshllms/freshqa`). |
| 5 | `semantic entropy Farquhar Nature 2024 Kuhn ICLR 2023 SelfCheckGPT FActScore arXiv GitHub` | Identified `arXiv:2302.09664`, *Nature* 630:625–630, `lorenzkuhn/semantic_uncertainty`, SelfCheckGPT, FActScore. |
| 6 | `MiniCheck AlignScore Vectara HHEM LettuceDetect hallucination faithfulness NLI model HuggingFace GitHub` | Identified `Liyan06/MiniCheck`, `Bespoke-MiniCheck-7B`, `vectara/hallucination_evaluation_model`, `KRLabsOrg/LettuceDetect`, TinyLettuce. |
| 7 | `RAG hallucination retrieval coverage missing evidence unanswerable abstention 2024 2025 2026 arXiv` | Surfaced 2024–2026 retrieval-coverage & abstention papers: *Sufficient Context* (ICLR 2025), *UAEval4RAG* (Dec 2024), *CRUMQs* (ECIR 2026), *GRAB-RAG* (AACL-IJCNLP 2026), *RINSE* (Sep 2026). |
| 8 | `RAG evaluation benchmark framework 2025 2026 arXiv faithfulness abstention temporal scientific` | Surfaced *FaithJudge* (`arXiv:2505.04847`, EMNLP Industry 2025) and 2026 RAG system/faithfulness preprints. |
| 9 | `hallucination detection NLI small model 2025 2026 ModernBERT DeBERTa Luna Granite Guardian Bespoke MiniCheck arXiv HuggingFace` | Surfaced ModernBERT/DeBERTa checkers, `Bespoke-MiniCheck-7B` on Ollama, IBM Granite Guardian, and Luna. |
| 10 | `"RAGAS" "ARES" "RAGChecker" "RGB" "RAGTruth" arXiv paper ID GitHub repository license` | Exact arXiv IDs (`2309.15217`, `2311.09476`, `2408.08067`, `2309.01431`, `2401.00396`) and GitHub slugs for direct verification. |
| 11 | `"SelfCheckGPT" "FActScore" "MiniCheck" "AlignScore" "LettuceDetect" arXiv paper ID GitHub license` | Exact arXiv IDs (`2303.08896`, `2305.14251`, `2404.10774`, `2305.16739`, `2502.17125`) and GitHub slugs for direct verification. |
| 12 | `"TruLens" "DeepEval" GitHub repository license RAG triad metrics formula` | Verified slugs `truera/trulens` and `confident-ai/deepeval` and RAG Triad definitions. |
| 13 | `"Sufficient Context: A New Lens on Retrieval-Augmented Generation" "GRAB-RAG" "Relevance Is Not Sufficient Evidence" "UAEval4RAG" arXiv ID` | Exact arXiv IDs: `2411.06037`, `2608.22228`, `2609.37469`, `2412.12300`. |
| 14 | `"Overview of the TREC 2025" RAG Track arXiv "AutoNuggetizer" "castorini/nuggetizer"` | Confirmed `castorini/nuggetizer` and TREC 2025 RAG Track details. |
| 15 | `"Granite Guardian" "Luna" DeBERTa hallucination RAG "Bespoke-MiniCheck" "TinyLettuce" arXiv HuggingFace license parameters` | Confirmed `arXiv:2406.00975` (Luna), `arXiv:2412.07724` (Granite Guardian), and HF slugs. |
| 16 | `"Claimify" "VeriScore" "SAFE" FActScore claim decomposition faithfulness hallucination 2024 2025 arXiv GitHub` | Identified `Yixiao-Song/VeriScore`, Claimify, and SAFE. |
| 17 | `"CRUMQs" OR "knowledge-gap" OR "abstention" RAG benchmark 2025 2026 arXiv` | Confirmed `arXiv:2510.11956` (CRUMQs), `2608.22228` (GRAB-RAG), `2605.18792` (SABER). |
| 18 | `"Luna: A Simple and Effective Encoder-Based Model for Hallucination Detection" OR "Granite Guardian" arXiv ID HuggingFace` | Confirmed `ibm-granite/granite-guardian-*` HF model slugs and Luna `arXiv:2406.00975`. |
| 19 | `"Overview of the TREC 2024" "Overview of the TREC 2025" "Retrieval-Augmented Generation" OR "RAG Track" arXiv ID` | Confirmed `arXiv:2603.09891` (TREC 2025 RAG Track Overview). |
| 20 | `"Claimify" "VeriScore" "Long-form factuality in large language models" SAFE arXiv ID` | Confirmed `arXiv:2403.18802` (SAFE), `aclanthology.org/2024.findings-emnlp.552/` (VeriScore), `arXiv:2502.10855` (Claimify). |
| 21 | `"Detecting hallucinations in large language models using semantic entropy" Nature DOI 10.1038 "HHEM-2.1-Open" HuggingFace` | Confirmed Nature DOI `10.1038/s41586-024-07421-0` and `vectara/hallucination_evaluation_model`. |
| 22 | `"FreshLLMs: Refreshing Large Language Models" ACL 2024 Findings "Sufficient Context" ICLR 2025 OpenReview "MultiHop-RAG" COLM 2024 OpenReview` | Checked published venues for FreshLLMs (Findings of ACL 2024), Sufficient Context (ICLR 2025), and MultiHop-RAG (COLM 2024). |
| 23 | **Direct primary-page verification via HTTPS (`curl` / Python `urllib`)** | Opened and verified 32 arXiv abstract/HTML pages, 9 ACL Anthology pages, *Nature* (`s41586-024-07421-0`), 20 GitHub repo APIs/READMEs/LICENSEs, and 20 Hugging Face model/dataset API entries & cards. Caught real-world discrepancies vs. search summaries (e.g., `Liyan06/MiniCheck` repo is Apache-2.0 while `Bespoke-MiniCheck-7B` is CC BY-NC 4.0; `CRAG` is CC BY-NC 4.0; `RGB` is CC BY-NC-SA 4.0; `LettuceDetect` released v2 in Jun/Jul 2026 under Apache-2.0 with `arXiv:2607.00895`; `explodinggradients/ragas` moved to `vibrantlabsai/ragas`; `SalesforceAIResearch/UAEval4RAG` returned 404). |
