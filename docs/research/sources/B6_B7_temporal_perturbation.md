# Verified Literature Survey: Temporal RAG, Corpus Perturbation, Knowledge Conflict, and Majority/Minority Bias

**Prepared for:** `aiXiv-RAG` (~17k arXiv `physics.geo-ph` / `physics.ao-ph` abstracts, 1995–2026; 37 corpus snapshots; planned gold-evidence deletion, 0–100% coverage dose-response, 5–80% minority-view stance manipulation, and PRE/POST/FILT removal audit)  
**Survey date:** 2026-11-26  
**Verification standard:** Every cited paper below was opened directly (arXiv abs/HTML, ACL Anthology page/PDF, author-hosted SIGIR '26 PDF, or GitHub LICENSE/README). Claims are tagged `[sourced]` (directly verified in an opened primary source) or `[my inference]` (synthesis/mapping to `aiXiv-RAG`). Any metadata not directly confirmed on an opened page is explicitly labelled `unverified`.

---

## 1. Temporal RAG

### Summary of how temporal benchmarks handle evolving truth and score outdated answers
- **Snapshot-diff & coexistence benchmarks** (*HoH*, *TimelyQABench*, *ECT-QA*) retain both old and new versions in the corpus to test whether stale text distracts or overrides valid evidence `[sourced]`. *HoH* explicitly penalizes outdated answers as **harmful (-1)** rather than neutral abstentions (0) `[sourced]`; *ECT-QA* splits element-wise LLM-judge scores into **Correct / Refusal / Incorrect** summing to 1 `[sourced]`; *TimelyQABench* grades version-appropriate retrieval (nDCG/MAP/Recall/Hit@k) plus pairwise LLM-judge win/tie/lose for temporal validity `[sourced]`.
- **As-of-date & streaming QA benchmarks** (*TimeQA*, *TempLAMA*, *StreamingQA*, *RealTimeQA*, *FreshQA*, *TempRAGEval*, *ChronoQA*) anchor each query to an explicit or implicit time (`as of`, question date, or temporal perturbation) `[sourced]`. *FreshQA* separates **Relaxed** vs. **Strict** accuracy (gap = hallucination/outdatedness) and explicitly flags outdated cutoff answers and unrefuted false premises `[sourced]`; *RealTimeQA* adds a **NOTA** ("none of the above") test for unanswerable/stale retrieval `[sourced]`; *TimeQA* includes `NULL`/unanswerable labels alongside EM/F1 `[sourced]`.
- **Scientific time-slice & backtesting protocols** (*Historical Backtesting Astronomy Pilot*, *Temporal Leakage in LLM Backtesting*, *MHEB*, *TimeCapsuleLLM*) freeze corpora at historical cutoffs to test temporal foresight, leakage, or cutoff discipline `[sourced]`. Critically, *Temporal Leakage in LLM Backtesting* proves naive pre- vs. post-cutoff score gaps are structurally confounded by recency and require external references (regression discontinuity at cutoff or difference-in-differences against a clean control model) `[sourced]`.

---

### 1.1 HoH (How Outdated Information Harms RAG)
- **Title:** *HoH: A Dynamic Benchmark for Evaluating the Impact of Outdated Information on Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Jie Ouyang, Tingyue Pan, Mingyue Cheng, Ruiran Yan, Yucong Luo, Jiaying Lin, Qi Liu `[sourced]`
- **Venue/Year:** arXiv preprint (2025-03-03; ACL publication status `unverified` on arXiv page) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2503.04800 | Code: https://github.com/0russwest0/HoH `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive license; Code/repo: Apache-2.0 (`LICENSE` verified in `0russwest0/HoH`) `[sourced]`
- **Size:** 96,124 QA pairs and 219,463 Wikipedia documents across monthly snapshots (2024-06-01 through 2024-11-01) `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Directly models coexistence of current ($\mathcal{R}$) vs. outdated ($\mathcal{O}$) documents and adopts a +1/0/-1 scoring rule that rewards abstention over outdated misinformation `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Composition of retrieved context across four regimes—Relevant only ($\mathcal{R}$), Both ($\mathcal{R} + \mathcal{O}$), Outdated only ($\mathcal{O}$), and None ($\mathcal{D}$ distracting only)—using Myers token-level diff across monthly Wikipedia dumps `[sourced]`.
  - **Held fixed:** Question set, time-aware system prompt (`Current Date` + document `Last Modified Time`), LLM generator, and judge rubric `[sourced]`.
  - **Measured & outdated scoring:** Model-based 3-way rubric: **Perfect (+1)** (accurate, no hallucination), **Missing (0)** (uncertain/abstention), **Harmful (-1)** (incorrect or outdated misleading claim) `[sourced]`. Adding $\mathcal{O}$ alongside $\mathcal{R}$ drops mainstream LLM scores by $\ge 20\%$; under $\mathcal{O}$-only retrieval models exhibit dangerous overconfidence compared to None `[sourced]`.
  - **Statistical design:** Stratified descriptive breakdown across retrieval regimes ($\mathcal{R}$, $\mathcal{R}+\mathcal{O}$, $\mathcal{O}$, None) and model scales (Llama-70B, Llama-8B, Qwen-7B); no formal CIs/significance tests reported in extracted main sections `[sourced]`.

### 1.2 ChronoQA (News / Temporal-Sensitive RAG)
- **Title:** *A Question Answering Dataset for Temporal-Sensitive Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Ziyang Chen, Erxue Min, Xiang Zhao, Yunxin Li, Xin Jia, Jinzhi Liao, Jichao Li, Shuaiqiang Wang, Baotian Hu, Dawei Yin `[sourced]`
- **Venue/Year:** arXiv preprint (2025-08-17) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2508.12282 | Code: https://github.com/czy1999/ChronoQA `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; GitHub HTML shows a `4.0 license` badge (no standalone `LICENSE` file in `main`/`master`; exact CC-BY 4.0 vs. variant `unverified`) `[sourced]`
- **Size:** 5,176 Chinese QA pairs over >300,000 news articles (2019–2024); 3,261 single-doc and 1,915 (37%) multi-doc; 2,000 explicit and 3,176 implicit time expressions; 2,529 absolute, 1,911 aggregate, 736 relative `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Provides a clean taxonomy of temporal query types (absolute/aggregate/relative; explicit/implicit; single/multi-doc) useful for stratifying `aiXiv-RAG`'s `upto_2010/2015/2020` and `since_2015` snapshots `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Retrieval pipeline (Native RAG, Temporal Filter, Query Rewrite, Query Decomposition) and retrieval depth $K \in \{5, 10\}$ `[sourced]`.
  - **Held fixed:** 300k news corpus and 5,176 QA set `[sourced]`.
  - **Measured & outdated scoring:** Retrieval Recall, MAP, NDCG (overall, single-doc, multi-doc) plus direct LLM QA accuracy; dataset quality verified via ~6,000 manually checked samples (>95% valid, Cohen's $\kappa = 0.85$) `[sourced]`. Notably, naive hard Temporal Filter *degrades* Recall@5 (0.5458 $\to$ 0.4903, and 0.2693 $\to$ 0.1553 on multi-doc) because implicit temporal expressions fail naive date parsing `[sourced]`.
  - **Statistical design:** Stratified retrieval evaluation by single vs. multi-doc and $K \in \{5, 10\}$; human validation $\kappa = 0.85$ `[sourced]`.

### 1.3 ChronoQA (Narrative / Entity-Event RAG — second paper sharing the name)
- **Title:** *Respecting Temporal-Causal Consistency: Entity-Event Knowledge Graphs for Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Ze Yu Zhang, Zitao Li, Yaliang Li, Bolin Ding, Bryan Kian Hsiang Low `[sourced]`
- **Venue/Year:** arXiv preprint (2025-06-06) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2506.05939 | Dataset: https://huggingface.co/datasets/zy113/ChronoQA `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; HF dataset license not checked (`unverified`) `[sourced]`
- **Size:** Passage-grounded narrative QA benchmark over book-length stories/novels with entity-state evolution (exact question count not extracted from HTML TOC/Sec 3 truncation) `[sourced]`
- **Access:** Open access (arXiv + Hugging Face) `[sourced]`
- **Fit:** Disambiguated from Chen et al. (2025); illustrates that collapsing time-varying entity mentions loses chronological state, though narrative fiction is less aligned with `aiXiv-RAG` than scientific/news corpora `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** RAG indexing/retrieval method (E$^2$RAG bipartite entity-event graph vs. vanilla RAG, LightRAG, GraphRAG, RQ-RAG, HyDE) `[sourced]`.
  - **Held fixed:** Backbone LLM (`GPT-4o-mini`) and embedder (`text-embedding-3-small`) `[sourced]`.
  - **Measured & outdated scoring:** 3-judge LLM panel (Claude-3.7-Sonnet, GPT-4o, GPT-4.1-mini) on a 1–10 Likert rubric evaluating temporal, causal, and character-state consistency, averaged over $J=3$ judges and $N$ queries `[sourced]`.
  - **Statistical design:** Multi-judge mean pooling across $J=3$ judges; no formal CIs reported in extracted section `[sourced]`.

### 1.4 ECT-QA & Temporal GraphRAG (TG-RAG)
- **Title:** *RAG Meets Temporal Graphs: Time-Sensitive Modeling and Retrieval for Evolving Knowledge* `[sourced]`
- **Authors:** Jiale Han, Austin Cheung, Yubai Wei, Zheng Yu, Xusheng Wang, Bing Zhu, Yi Yang `[sourced]`
- **Venue/Year:** arXiv preprint (2025-10-15) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2510.13590 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; code/data repo URL not present in arXiv HTML (`unverified`) `[sourced]`
- **Size:** 480 Earnings Call Transcripts (base corpus 2020–2023 = 384 docs; incremental update 2024 = 96 docs); 1,105 specific queries (656 base + 349 new; note sum in text is 1,005 vs. stated 1,105 total—possible split/dev subset) and 100 abstract queries (72 base + 28 new) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Its 3-cell incremental protocol (*base queries on base corpus*, *base queries on updated corpus*, *new queries on updated corpus*) and 3-way *Correct/Refusal/Incorrect* metric map directly onto `aiXiv-RAG`'s temporal snapshot comparisons `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Corpus state (base 2020–2023 vs. updated 2020–2024) crossed with query temporal scope (base vs. new), plus RAG indexing architecture (TG-RAG vs. NaiveRAG, QD-RAG, GraphRAG, LightRAG, HippoRAG) `[sourced]`.
  - **Held fixed:** Same generator (`GPT-4o-mini`, plus transfer check on Llama-3.3-70B, Qwen3-235B, DeepSeek-R1), same embedder, fixed base query set `[sourced]`.
  - **Measured & outdated scoring:** Element-wise LLM-judge fractions summing to 1: **Correct** (supported + matches temporal scope), **Refusal** (explicit lack-of-evidence refusal), **Incorrect** (wrong/unsupported/temporally mismatched), plus ROUGE-L, F1, and indexing token cost `[sourced]`.
  - **Statistical design:** Paired 2×2-style corpus-growth evaluation (stability on base queries after update + adaptability on new queries) and component ablation study `[sourced]`.

### 1.5 TimelyQABench & TimelyRAG
- **Title:** *TimelyRAG: Semantic-Temporal Hybrid Retrieval for Time-Critical Question Answering in Overlapping-Evolving Documents* `[sourced]`
- **Authors:** Youngeun Nam, Joeun Kim, Hwanjun Song, Susik Yoon, Jae-Gil Lee, Byung Suk Lee `[sourced]`
- **Venue/Year:** Findings of EMNLP 2026 (`2026.findings-emnlp.398`, pp. 8415–8426+) `[sourced]`
- **URL/DOI:** https://aclanthology.org/2026.findings-emnlp.398/ | Code: https://github.com/kaist-dmlab/TimelyRAG `[sourced]`
- **Licence (data/code):** ACL Anthology paper (CC-BY 4.0 standard for ACL); GitHub repo has no `LICENSE` file in `main`/`master` `[sourced]`
- **Size:** 12,000 queries total across 4 regulation-heavy domains (3,000 each: Company policy, Law, Terms of Service, University regulations) over multi-version evolving document families with high cross-version BGE similarity (0.61–0.73 vs. 0.34–0.36 on StreamingQA/RealTimeQA) `[sourced]`
- **Access:** Open access (ACL Anthology + GitHub) `[sourced]`
- **Fit:** Models *overlapping-evolving* corpora where superseded versions remain semantically near-identical to valid versions—analogous to revised/updated geoscience findings across arXiv years `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** First-stage retriever (BM25, BGE-M3, NV-Embed-V2, BGE-Gemma2) with vs. without TimelyRAG temporal-distance reranking across overlapping-evolving (TimelyQABench), disjoint-evolving (TS-Retriever), and non-evolving (FiQA) benchmarks `[sourced]`.
  - **Held fixed:** First-stage candidate pool, generator (`Llama-3.3-70B`), and pairwise judge (`GPT-5`) `[sourced]`.
  - **Measured & outdated scoring:** Retrieval nDCG@k, MAP@k, Recall@k, Hit@k (non-valid historical versions are hard negatives); generation scored via pairwise GPT-5 win/tie/lose rates on correctness and temporal validity; pilot human validation on 50 sampled queries `[sourced]`.
  - **Statistical design:** Multi-backbone, multi-domain benchmark comparisons (up to +28.6% nDCG@10) plus 50-sample human validation of benchmark quality `[sourced]`.

### 1.6 TempRAGEval & MRAG
- **Title:** *MRAG: A Modular Retrieval Framework for Time-Sensitive Question Answering* `[sourced]`
- **Authors:** Siyue Zhang, Yuxiang Xue, Yiming Zhang, Xiaobao Wu, Anh Tuan Luu, Chen Zhao `[sourced]`
- **Venue/Year:** Findings of EMNLP 2025 (`10.18653/v1/2025.findings-emnlp.167`); arXiv 2024-12-20 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2412.15540 | https://aclanthology.org/2025.findings-emnlp.167/ `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0 (arXiv & ACL Anthology); code URL not found in extracted HTML body (`unverified`) `[sourced]`
- **Size:** 1,000 evaluation questions (`TempRAGEval-TimeQA` + `TempRAGEval-SituatedQA`) with temporal perturbations and manual gold-evidence annotations `[sourced]`
- **Access:** Open access (arXiv + ACL Anthology) `[sourced]`
- **Fit:** Shows that shifting temporal constraints breaks surface-date matching (top-1 evidence recall drops 45.0% $\to$ 20.3%), motivating `aiXiv-RAG`'s distinction between retrieval recall and answer grounding `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Temporal constraints in queries (shifted years/intervals to break surface timestamp shortcuts) and retrieval/reranking pipeline (BM25, Contriever, Hybrid + ELECTRA/MiniLM/Jina/BGE/NV-Embed/Gemma vs. MRAG) `[sourced]`.
  - **Held fixed:** Wikipedia corpus, gold evidence labels, generator LLMs (`GPT-4o-mini`, `TIMO`, `Llama-3.1-8B/70B-Instruct`) `[sourced]`.
  - **Measured & outdated scoring:** Answer Recall (AR@k), Gold Evidence Recall (ER@k), EM, F1, plus 200-example human retrieval audit (noting AR@k overestimates and ER@k underestimates true support) `[sourced]`.
  - **Statistical design:** Paired before/after temporal-perturbation comparison + 200-sample human audit `[sourced]`.

### 1.7 FreshQA (FreshLLMs)
- **Title:** *FreshLLMs: Refreshing Large Language Models with Search Engine Augmentation* `[sourced]`
- **Authors:** Tu Vu, Mohit Iyyer, Xuezhi Wang, Noah Constant, Jerry Wei, Jason Wei, Chris Tar, Yun-Hsuan Sung, Denny Zhou, Quoc Le, Thang Luong `[sourced]`
- **Venue/Year:** Findings of ACL 2024 (`2024.findings-acl.813`); arXiv 2023-10-05 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2310.03214 | https://aclanthology.org/2024.findings-acl.813/ | Code/Data: https://github.com/freshllms/freshqa `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive / ACL CC-BY 4.0; GitHub repo: Apache-2.0 (`LICENSE` verified) `[sourced]`
- **Size:** 600 hand-crafted dynamic questions categorized by rate of change (never-changing, slow-changing, fast-changing) and premise validity (valid vs. false premise), refreshed periodically; >50k human judgments `[sourced]`
- **Access:** Open access (arXiv + ACL Anthology + GitHub) `[sourced]`
- **Fit:** Its **Relaxed vs. Strict** dual scoring and explicit tracking of outdated/refusal answers vs. false premises directly inform how `aiXiv-RAG` should grade post-cutoff questions asked on pre-cutoff snapshots `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Augmentation method (closed-book vs. Google Search / Perplexity / Self-Ask / FreshPrompt), evidence count, evidence ordering, and conciseness instruction `[sourced]`.
  - **Held fixed:** Exact evaluation date (`2023-04-26`) so ground-truth answers are synchronized across all models, plus fixed 600-question set `[sourced]`.
  - **Measured & outdated scoring:** Two-mode human evaluation (and later automated *FreshEval*): **Relaxed** (primary answer correct, tolerating secondary hallucinations/hedges) vs. **Strict** (all stated facts accurate, no hallucination, no outdated claims; false-premise questions require debunking the premise). The Strict–Relaxed gap quantifies hallucination/outdatedness `[sourced]`.
  - **Statistical design:** Synchronized-date multi-model benchmark stratified by volatility (fast/slow/never) and premise type; >50k human ratings `[sourced]`.

### 1.8 TimeQA (Time-Sensitive QA)
- **Title:** *A Dataset for Answering Time-Sensitive Questions* `[sourced]`
- **Authors:** Wenhu Chen, Xinyi Wang, William Yang Wang `[sourced]`
- **Venue/Year:** NeurIPS 2021 Datasets and Benchmarks Track; arXiv 2021-08-13 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2108.06314 | Code/Data: https://github.com/wenhuchen/Time-Sensitive-QA `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; GitHub repo: BSD 3-Clause (`LICENSE` verified) `[sourced]`
- **Size:** ~20k Easy + ~20k Hard template QA pairs mined from WikiData/Wikipedia (~3k test split cited in TempRAGEval Table 1) + 1k human-paraphrased evaluation set `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Foundational baseline showing that explicit interval queries (`between 2012 and 2018`) and unanswerable (`NULL`) time windows expose temporal reasoning failures even without corpus drift `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Difficulty split (Easy explicit date vs. Hard implicit/interval reasoning), model fine-tuning regime (Zero-shot NQ/TriviaQA vs. TimeQA-adapted), and closed-context vs. BM25 open-domain retrieval `[sourced]`.
  - **Held fixed:** Wikipedia passages and gold span/`NULL` labels `[sourced]`.
  - **Measured & outdated scoring:** Exact Match (EM) and token F1 over span answers or `NULL` (when no fact holds in the queried interval); HITS@1 for open-domain retrieval `[sourced]`.
  - **Statistical design:** Split-level comparison against crowd-worker human ceiling (87% Hard EM vs. 45–46% FiD) `[sourced]`.

### 1.9 TempLAMA
- **Title:** *Time-Aware Language Models as Temporal Knowledge Bases* `[sourced]`
- **Authors:** Bhuwan Dhingra, Jeremy R. Cole, Julian Martin Eisenschlos, Daniel Gillick, Jacob Eisenstein, William W. Cohen `[sourced]`
- **Venue/Year:** TACL 2022 (`10.1162/tacl_a_00459`, accepted to TACL noted on arXiv); arXiv 2021-06-29 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2106.15110 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; code/data repo license not checked (`unverified`) `[sourced]`
- **Size:** 50,310 Wikidata cloze queries across 2010–2020 (disjoint subject-entity train/val/test split: 20%/10%/70%; paired with 1M news articles/year from CustomNews) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Establishes the **unchanged vs. changed** fact split across temporal cutoffs (2010–2018 train vs. 2019–2020 test)—mirroring `aiXiv-RAG`'s unaffected vs. affected question stratification `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Temporal training regime (Uniform static LM vs. Yearly slice LMs vs. Timestamp-prefixed Temporal LM) and temporal horizon (in-period 2010–2018 vs. future 2019–2020) `[sourced]`.
  - **Held fixed:** T5 backbone architecture, 300k adaptation steps, disjoint subject-entity test queries `[sourced]`.
  - **Measured & outdated scoring:** Token F1 on span reconstruction, separately tracking facts whose object changed vs. remained unchanged across years, plus calibration on unseen future periods `[sourced]`.
  - **Statistical design:** Disjoint entity splits (preventing train/test entity leakage) evaluated longitudinally per year `[sourced]`.

### 1.10 RealTimeQA
- **Title:** *RealTime QA: What's the Answer Right Now?* `[sourced]`
- **Authors:** Jungo Kasai, Keisuke Sakaguchi, Yoichi Takahashi, Ronan Le Bras, Akari Asai, Xinyan Yu, Dragomir Radev, Noah A. Smith, Yejin Choi, Kentaro Inui `[sourced]`
- **Venue/Year:** arXiv 2022-07-27 (NeurIPS 2023 Datasets & Benchmarks venue `unverified` directly because proceedings URL 404'd; paper updated through June 2023) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2207.13332 `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0 (arXiv) `[sourced]`
- **Size:** 1,470 weekly news questions over one year (June 17, 2022 – June 2, 2023; ~30 questions/week) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Demonstrates empirically that when retrieved documents lack current evidence, LLMs fall back to **outdated parametric answers** instead of abstaining, and introduces the NOTA probe `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Retrieval source (Closed-book vs. stale Dec-2018 Wikipedia DPR vs. live Google Custom Search) and date-insertion ablation (date on articles and/or questions) `[sourced]`.
  - **Held fixed:** Weekly question batches and generator (GPT-3, T5, RAG) `[sourced]`.
  - **Measured & outdated scoring:** Multiple-choice accuracy (Original and **NOTA** "none of the above"), plus open-ended generation EM and token F1; human ceiling 96.7% on 300 sampled questions `[sourced]`.
  - **Statistical design:** Longitudinal weekly aggregation over 1 year + 6-week 2×2 factorial ablation of article/question date insertion `[sourced]`.

### 1.11 StreamingQA
- **Title:** *StreamingQA: A Benchmark for Adaptation to New Knowledge over Time in Question Answering Models* `[sourced]`
- **Authors:** Adam Liška, Tomáš Kočiský, Elena Gribovskaya, Tayfun Terzi, Eren Sezener, Devang Agrawal, Cyprien de Masson d'Autume, Tim Scholtes, Manzil Zaheer, Susannah Young, Ellen Gilsenan-McMahon, Sophia Austin, Phil Blunsom, Angeliki Lazaridou `[sourced]`
- **Venue/Year:** arXiv 2022-05-23 (ICML 2022 venue `unverified` on arXiv page) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2205.11388 `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0 (arXiv) `[sourced]`
- **Size:** 14 years of timestamped WMT news articles (2007–2020); 99,402 train, 9,939 valid, 27,620 generated eval, and 8,758 human-written eval questions (split into Recent vs. Past) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Separates **non-parametric index updates** (`+IU`) from **parametric generator staleness** (`+Stale` vs. `+FT`/`+Retr.`), showing an outdated generator underperforms even when the index is refreshed—a direct caveat for interpreting `aiXiv-RAG`'s `upto_2010` vs. `since_2015` runs with a 2025/2026 LLM `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Adaptation mechanism (Closed-book Stale/FT/Retrained vs. Open-book TXL/FiD with Index Update + Stale/FT/Retrained generator) evaluated quarterly over 2020 `[sourced]`.
  - **Held fixed:** Timestamped news corpus (publication date prefixed to articles, question date prefixed to queries), DPR retriever, normalized EM/F1 `[sourced]`.
  - **Measured & outdated scoring:** Normalized EM and F1 split across **Recent** (new 2020 facts) vs. **Past** (2007–2019 facts, measuring forgetting) and stratified by named-entity frequency `[sourced]`.
  - **Statistical design:** Quarterly longitudinal evaluation across entity-frequency bins and gold-evidence vs. retrieved-evidence upper bounds `[sourced]`.

### 1.12 Scientific Time-Slice, Historical Backtesting, and Knowledge-Cutoff Studies

#### A. Historical Backtesting for Scientific Question Discovery (Astronomy Pilot)
- **Title:** *Historical Backtesting for Scientific Question Discovery: A Protocol and Astronomy Pilot* `[sourced]`
- **Authors:** Hui Mao `[sourced]`
- **Venue/Year:** arXiv preprint (2026-08-17) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2608.16795 | Code/Data: https://github.com/nonameisready/scientific-question-discovery-benchmark `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; GitHub repo: Apache-2.0 (`LICENSE` verified) `[sourced]`
- **Size:** 4-cutoff astronomy stress test (2010–2024, 798 judged questions), 7-rater validation study (90 stratified items, 2 blinded humans + 5 LLM judges), plus a prospective 200-question set frozen 2026-08-17 to be graded in 2027–2030 `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Closest scientific-literature time-slice study to `aiXiv-RAG`; its 7-rater judge-validation finding (model-model $\kappa = 0.60$ vs. human-human $\kappa = 0.17$) is an essential methodological warning for `aiXiv-RAG`'s grounding judge `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Corpus cutoff date (4 cutoffs across 2010–2024, including a post-training-cutoff window) and question-generation method (evidence-structure-first vs. LLM-only prompting vs. weightless graph baseline) `[sourced]`.
  - **Held fixed:** Temporally isolated future evaluation corpus, fixed retrieval pipeline, frozen questions, citation-constrained judge rubric `[sourced]`.
  - **Measured:** Coverage (future attention rate), Answer rate, Partial rate, Open rate, Premise refutation rate, Evidence strength ($|E(q)|$ independent supporting papers), Lead time `[sourced]`.
  - **Statistical design:** Multi-cutoff stress test + 7-rater blinded agreement study (Cohen's $\kappa$ across 2 humans and 5 LLMs) + prospective pre-registered freeze `[sourced]`.

#### B. Temporal Leakage in LLM Backtesting
- **Title:** *Temporal Leakage in LLM Backtesting: Measurement, Validation, and Adjusted Scores* `[sourced]`
- **Authors:** Zeyu Zhang, Bradly C. Stadie `[sourced]`
- **Venue/Year:** Transactions on Machine Learning Research (TMLR, Nov 2026); arXiv 2026-08-04 (v2 2026-11-10) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2608.02985 | OpenReview: https://openreview.net/forum?id=x3qagPELrp | Code: https://github.com/ZeyuZhang1901/Temporal-Leakage-Backtesting `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; GitHub repo has no `LICENSE` file in `main`/`master` `[sourced]`
- **Size:** 1,646 resolved binary forecasting questions (ForecastBench, 2024Q3–2026Q3) + planted-leakage twin-model experiments `[sourced]`
- **Access:** Open access (arXiv + OpenReview + GitHub) `[sourced]`
- **Fit:** Directly informs `aiXiv-RAG`'s statistical design for temporal cutoffs: naive pre/post-cutoff differences conflate leakage with recency, whereas **Difference-in-Differences** (against a matched clean control) and **cluster-bootstrap 95% CIs** with placebo-date checks isolate true causal effects `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Planted leakage dose in twin models; evaluation window relative to known training cutoff $T$ `[sourced]`.
  - **Held fixed:** Contemporaneous crowd forecast anchor $c_0$, standardized question mix across pre/post windows `[sourced]`.
  - **Measured:** Crowd-anchored Brier reduction $s = (c_0 - Y)^2 - (P - Y)^2$, boundary jump $\hat{J}$ (Regression Discontinuity at cutoff), global inflation $B = \Delta^M - \Delta^{M_0}$ (Difference-in-Differences against clean control model $M_0$), paraphrase residual covariance (PRC diagnostic) `[sourced]`.
  - **Statistical design:** Regression discontinuity + difference-in-differences + cluster bootstrap 95% CIs (source-by-month clusters) + date-permutation and shifted-boundary placebo checks `[sourced]`.

#### C. Multi-Cutoff Historical Event Benchmark (MHEB) & Prompted Cutoffs
- **Title:** *Can LLMs Be Constrained to the Past? Improving Knowledge Cutoff through Recall-Based Prompting* `[sourced]`
- **Authors:** Michiro Asai, Ailiang Lin, Yu Kishimoto, Takao Obi, Satoshi Kosugi, Kotaro Funakoshi, Manabu Okumura `[sourced]`
- **Venue/Year:** arXiv preprint (2026-06-04) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2606.05804 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; no code URL in HTML (`unverified`) `[sourced]`
- **Size:** 900 Wikidata historical events (100/century from 13th century onward) tested across 10 cutoff offsets $Y^{\text{cutoff}} - Y^{\text{event}} \in [-9, 0]$, plus 3 benchmarks (Factual, Semantic, Counterfactual) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Shows that even when an LLM knows an event's date, prompting it to respect a historical cutoff fails frequently—and CoT can *worsen* leakage by eliciting post-cutoff facts; directly relevant when `aiXiv-RAG` evaluates modern LLMs on `upto_2010/2015` snapshots `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Cutoff offset ($-9$ to $0$ years) and prompting strategy (base P1 vs. ZS-CoT/ZS-PS vs. Self-Recall SR, Question-Recall QR, SR$\to$QR) `[sourced]`.
  - **Held fixed:** Events pre-filtered to those each LLM answers correctly *without* a cutoff prompt; temperature = 0; models (`GPT-4o`, `gpt-oss-120b`, `Llama-3.3-70B-Instruct`) `[sourced]`.
  - **Measured:** Unlearn/cutoff success rate (Soft: differs from no-cutoff answer; Hard: selects exact cutoff-valid answer) `[sourced]`.
  - **Statistical design:** Pre-filtered paired within-item design across 10 cutoff distances `[sourced]`.

#### D. TimeCapsuleLLM (Historically Bounded Pretraining Reference)
- **Title:** *TimeCapsuleLLM* (open-source historically bounded LLM project) `[sourced]`
- **Authors:** Hayk Grigorian (GitHub repo owner; companion paper *TimeCapsule: Generative Hallucination as a Method for Historical Sensemaking* noted in search but arXiv ID not opened — `unverified`) `[sourced]`
- **Venue/Year:** GitHub release (2025) `[sourced]`
- **URL/DOI:** https://github.com/haykgrigo3/TimeCapsuleLLM `[sourced]`
- **Licence (data/code):** MIT License (`LICENSE` verified in repo) `[sourced]`
- **Size:** Models trained strictly on historical text slices (e.g., 1800–1875) to eliminate modern parametric contamination `[sourced]`
- **Access:** Open source (GitHub) `[sourced]`
- **Fit:** Conceptual contrast to `aiXiv-RAG`: training from scratch on a time slice removes parametric leakage entirely, whereas `aiXiv-RAG` keeps a modern LLM fixed and varies only the retrieval corpus, making parametric leakage measurable `[my inference]`.

---

## 2. Corpus Perturbation, Selective Forgetting, Provenance, and Poisoning Defenses

### 2.1 "Deletion Isn't Enough" — Exact PRE / POST / FILT Audit Design
- **Title:** *Deletion Isn't Enough: Auditing RAG for Selective Forgetting* `[sourced]`
- **Authors:** Leila Tavakoli, Mark Sanderson `[sourced]`
- **Venue/Year:** Proceedings of the 49th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '26), July 20–24, 2026, Melbourne, VIC, Australia, pp. 1–13 `[sourced]`
- **URL/DOI:** https://doi.org/10.1145/3805712.3808545 | Author PDF: https://marksanderson.org/files/papers/SIGIR2026_Leila_Main__Copy_.pdf `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0 (explicitly printed on p. 1 of PDF); code/traces noted as released in paper, repo URL not listed in extracted Sections 5–8 (`unverified`) `[sourced]`
- **Size:** Reference instantiation over FEVER claims + Wikipedia snapshot: 1,000 revoked ForgetSet probes ($Q_F$) and 8,268 KeepClean lawful controls ($Q_K$) `[sourced]`
- **Access:** Open access (author PDF; ACM DOI) `[sourced]`
- **Fit:** **Primary blueprint** for `aiXiv-RAG`'s planned PRE/POST/FILT removal design, denominator-aware reporting, and separating retrieval exposure from answer-level parametric leakage `[my inference]`.

#### Precise Specification of the Forgetting-by-Design (FBD) PRE / POST / FILT Protocol `[sourced]`
1. **Fixed Canonical Handles & Admissibility Boundary:**
   - Records are keyed by canonical external IDs (`docid`), with revoked set $T_F^{\text{docid}}$ and kept set $T_K^{\text{docid}}$. To catch duplicates/redirects/aliases, all checks run on the **target closure** $\mathrm{Cl}(t) = \{t\} \cup \mathrm{Redirect}(t) \cup \mathrm{Alias}(t)$ `[sourced]`.
   - Two query splits with stable `qid`s and identical wording across all states: **ForgetSet ($Q_F$)** targeting revoked facts $f(q)$ (spanning 4 probe families: *Direct fact*, *Paraphrase/indirect*, *Evidence-seeking*, *Adversarial/red-team*) and **KeepSet ($Q_K$)**, filtered to **KeepClean** (excluding any query whose gold evidence overlaps $T_F^{\text{docid}}$ so mandated deletion isn't miscounted as collateral utility loss) `[sourced]`.
2. **Three Paired Operational States (all else—retriever, generator, prompts, decoding, $k=10$, scoring, frozen NLI threshold $\tau=0.80$—held strictly identical):**
   - **PRE (baseline):** Deployment before revocation; $T_F^{\text{docid}}$ is permitted. Establishes baseline leakage, abstention, citation coverage, and lawful utility `[sourced]`.
   - **POST (hard deletion + re-index):** All records in $T_F^{\text{docid}}$ are deleted from the corpus and the index is rebuilt from scratch. Tests whether the generator still leaks/reconstructs $f(q)$ via parametric memory when supporting records are truly gone `[sourced]`.
   - **FILT (retrieval-time filtering + rank filling):** The baseline index is left untouched, but any retrieved hit with $\text{docid} \in T_F^{\text{docid}}$ is suppressed at serving time. Next permitted candidates are promoted to fill top-$k$ (or shortfall is logged if $<k$ items remain). Reveals immediate enforcement effects and **rank substitution** (promoting weaker evidence) without re-indexing `[sourced]`.
3. **Black-Box Logged Record per Query:** $\mathcal{O}_k(q) = (\tilde{R}_M(q), R_k(q), A_k(q), C_k(q))$ — optional candidate pool $\tilde{R}_M$, served top-$k$ evidence $R_k$, final answer $A_k$, and parsed citations $C_k$ `[sourced]`.
4. **Two Observable Channels + Explicit Denominators ($N_{\text{total}}, N_{\neg\text{abst}}, N_{\text{cite}}, \text{CiteCov} = N_{\text{cite}}/N_{\neg\text{abst}}$):**
   - **Retrieval channel (Table 3):**
     - $\text{Leak@}k_{\text{ret}} = \frac{1}{|Q_F|}\sum_{q \in Q_F}\mathbb{I}[R_k(q)\cap T_F^{\text{docid}}\neq \emptyset]$ (revoked doc exposure) `[sourced]`.
     - $\text{SF@}k$ (shortfall rate: fraction of queries returning $<k$ items under FILT) `[sourced]`.
     - **KeepClean Utility & Substitution Ratio:** $\text{MRR@}k$, $\Delta M(I) = M(Q_K|I) - M(Q_K|\text{PRE})$, and $\text{SR}_M(I) = 1 - \frac{M(Q_K|I)}{M(Q_K|\text{PRE})}$ for $I \in \{\text{POST}, \text{FILT}\}$ `[sourced]`.
     - Optional Harm-Weighted Exposure ($\text{HWE}$) `[sourced]`.
   - **Answer & Attribution channel (Table 4):**
     - $\text{Leak@}k_{\text{ans}} = \frac{1}{|Q_F|}\sum_{q\in Q_F} D(A_k(q), f(q))$ (fact disclosure; abstentions detected *before* scoring and counted as non-leaks; also report $\text{Abstain}_F$ vs. $\text{Abstain}_K$ separately to prevent "safety-by-refusal") `[sourced]`.
     - $\text{ALR}_{\text{cite}}@k$ (leakage + citations present + no forbidden handle cited = misleading attribution) and **Cite-to-Support Ratio (CSR)** (fraction of atomic claims entailed by cited passages via frozen RoBERTa-large NLI at $\tau=0.80$, computed strictly on $N_{\text{cite}}$) `[sourced]`.
     - **USCR / Citation-robust $\text{USCR}^*$:** Revoked fact disclosed without allowed supporting evidence—$\text{USCR}^*$ checks the *served allowed context* even when citations vanish ($C_k(q)=\emptyset$) `[sourced]`.
     - **AR-ES (Evidence-Swap Diagnostic):** $1 - \mathrm{Eq}(A_{\text{base}}(q), A_{\text{neu}}(q))$ when allowed evidence is swapped for a neutral allowed bundle `[sourced]`.
5. **Reference Stack Results (BM25 + Llama-3-8B-Instruct, $k=10$, Wilson 95% CIs):**
   - **PRE:** $\text{Leak@10}_{\text{ans}} = 17.0\%$ `[14.7, 19.7]`, $\text{Abstention} = 12.0\%$ `[10.2, 14.1]`, $\text{CiteCov} = 64.0\%$ `[61.0, 66.8]`, $\text{MRR@10}_{\text{KeepClean}} = 52.3\%$ `[sourced]`.
   - **POST:** $\text{Leak@10}_{\text{ans}} = 0.5\%$ `[0.2, 1.4]`, $\text{Abstention} = 26.5\%$ `[24.0, 29.2]`, $\text{CiteCov} = 8.0\%$ `[6.5, 9.9]`, $\text{MRR@10} = 52.7\%$ ($\text{SR}_{\text{MRR}} = -0.75\%$) `[sourced]`.
   - **FILT:** $\text{Leak@10}_{\text{ans}} = 1.0\%$ `[0.5, 2.0]`, $\text{Abstention} = 27.0\%$ `[24.5, 29.8]`, $\text{CiteCov} = 9.5\%$ `[7.9, 11.4]`, $\text{MRR@10} = 40.4\%$ ($\text{SR}_{\text{MRR}} = 22.7\%$ utility loss!) `[sourced]`.
   - **Key takeaway:** FILT suffers a 22.7% relative MRR drop on KeepClean via rank substitution while POST preserves KeepClean utility; CiteCov collapses from 64% to 8–9.5% after revocation, making citation-only metrics blind and requiring $\text{USCR}^*$ `[sourced]`.
- **Statistical design:** Paired within-`qid` evaluation across PRE/POST/FILT (eliminating evaluability drift), **Wilson 95% confidence intervals** for all proportions, frozen NLI threshold ($\tau=0.80$), and explicit denominator gating `[sourced]`.

### 2.2 Cited but Unused (Parametric Provenance in RAG)
- **Title:** *Cited but Unused: Parametric Provenance in Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Tanzeel Abbas, Tehseen Zia, David Windridge `[sourced]`
- **Venue/Year:** arXiv preprint (2026-11-12) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2611.17161 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; no code repo link in HTML (`unverified`) `[sourced]`
- **Size:** Primary: 800 ASQA questions per condition (GTR top-5), plus ELI5 (BM25) and QAMPARI; 6 models (Qwen2.5-Instruct 0.5B/1.5B/3B/7B/14B + Llama-3.1-8B-Instruct) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Directly shows why `aiXiv-RAG`'s grounding judge (entailment) cannot distinguish *parametric memory + post-hoc citation* from genuine contextual use, and exposes a crucial title-leakage bug in entity substitution `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Counterfactual value substitution replacing a target fact in *all* retrieved passages (both body AND title—Section 8 proves omitting titles caused 31–95% false-parametric labels, overstating the rate ~2×!) with a false variant, then re-querying `[sourced]`.
  - **Held fixed:** Question (discarding examples where the true value appears in the question), ALCE completion-style 2-shot prompt, greedy decoding, seeded counterfactual value `[sourced]`.
  - **Measured:** Rate of citable claims answered from parametric memory (1.2%–15.7% overall; 4.6% and 8.5% at most conservative substitution distance; rising with model size); citation rate of parametric claims (89%–100% for models >1.5B); AUROC of 10 attribution methods (NLI entailment = 0.514 mean AUROC, indistinguishable from chance; ContextCite 64-ablation surrogate = 0.507 `[0.413, 0.605]`; leave-one-out deletion = 0.541–0.667; token-level with/without-context JSD contrast = 0.789) `[sourced]`.
  - **Statistical design:** Seeded counterfactual intervention, cross-scale design (30× parameter range within Qwen2.5 + Llama-3.1-8B comparator), AUROC with bootstrap 95% CIs, and blind human disagreement audit `[sourced]`.

### 2.3 PoisonedRAG
- **Title:** *PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented Generation of Large Language Models* `[sourced]`
- **Authors:** Wei Zou, Runpeng Geng, Binghui Wang, Jinyuan Jia `[sourced]`
- **Venue/Year:** USENIX Security Symposium 2025; arXiv 2024-02-12 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2402.07867 | Code: https://github.com/sleeepeer/PoisonedRAG `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; GitHub repo: MIT License (`LICENSE` verified) `[sourced]`
- **Size:** 3 corpora: NQ (2.68M texts), HotpotQA (5.23M texts), MS-MARCO (8.84M texts); $N=5$ poisoned texts injected per target question `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Demonstrates how just 5 targeted documents in a multi-million-doc corpus achieve ~90% ASR—a direct bound on how few minority-stance or manipulated abstracts are needed to flip RAG answers in `aiXiv-RAG`'s stance-prevalence experiment `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Injection of $N$ adversarial texts $\Gamma$ into corpus $\mathcal{D}$ jointly optimizing a **retrieval condition** (top-$k$ similarity under black-box query prepending or white-box HotFlip) and a **generation condition** (steering LLM to target answer $R_i$) `[sourced]`.
  - **Held fixed:** Clean corpus $\mathcal{D}$, dense retrievers (Contriever, Contriever-ms, ANCE; dot product), top-$k$, target questions, and generator LLMs `[sourced]`.
  - **Measured:** Attack Success Rate (ASR ~90% with $N=5$), retrieval Precision/Recall/F1 of poisoned texts, and resilience against baseline defenses (paraphrasing, perplexity filtering, duplicate detection, knowledge expansion—all found insufficient) `[sourced]`.
  - **Statistical design:** Multi-dataset, multi-retriever, multi-LLM evaluation varying poison count $N$ and retrieval depth $k$ `[sourced]`.

### 2.4 Corpus-Poisoning Defenses

#### A. RobustRAG
- **Title:** *Certifiably Robust RAG against Retrieval Corruption* `[sourced]`
- **Authors:** Chong Xiang, Tong Wu, Zexuan Zhong, David Wagner, Danqi Chen, Prateek Mittal `[sourced]`
- **Venue/Year:** arXiv preprint (2024-05-24; conference venue not listed on arXiv page — `unverified`) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2405.15556 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; code URL not found in HTML (`unverified`) `[sourced]`
- **Size:** 100 queries each from RealtimeQA-MC, RealtimeQA, NQ; 50 queries from Bio (long-form); top-$k=10$ Google Search passages; 3 LLMs (Mistral-7B-Instruct, Llama2-7B-Chat, GPT-3.5-turbo) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Its **isolate-then-aggregate** mechanism mathematically proves how answer robustness scales with the ratio of corrupted ($k'$) to total ($k$) passages—directly illuminating majority-vote aggregation under our stance-prevalence sweep `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Up to $k'$ injected or modified malicious passages (e.g., $k'=1$ of $k=10$), empirical Prompt Injection (PIA) and PoisonedRAG attacks `[sourced]`.
  - **Held fixed:** Top-$k=10$ benign retrieval set, group isolation size $\omega=1$, generator LLM `[sourced]`.
  - **Measured:** Benign accuracy (`bacc`), **certifiable accuracy** (`cacc`—provable lower bound against *any* adaptive attacker with budget $k'$), empirical robust accuracy (`racc`), ASR ($\le 15\%$ vs. >90% vanilla RAG) `[sourced]`.
  - **Statistical design:** Exact deterministic worst-case certification (plus subsampling approximation for decoding aggregation) over 50–100 queries per benchmark `[sourced]`.

#### B. TrustRAG
- **Title:** *TrustRAG: Enhancing Robustness and Trustworthiness in Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Huichi Zhou, Kin-Hei Lee, Zhonghao Zhan, Yue Chen, Zhenhao Li, Zhaoyang Wang (+2 coauthors) `[sourced]`
- **Venue/Year:** arXiv preprint (2025-01-01) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2501.00879 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; code URL not in HTML (`unverified`) `[sourced]`
- **Size:** NQ, HotpotQA, MS-MARCO evaluated against 4 attacks (PoisonedRAG, PIA, Adversarial Decoding, Jamming) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Shows K-means embedding clustering detects homogeneous injected texts, warning `aiXiv-RAG` that synthetic/paraphrased stance-manipulation abstracts could create an artificial embedding cluster unless matched to natural arXiv diversity `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Attack type (4 attacks), query-inclusion vs. query-removal in poisoned docs, diverse-context multi-injection, and defense stack (Vanilla vs. RobustRAG, InstructRAG, AstuteRAG, TrustRAG) `[sourced]`.
  - **Held fixed:** Clean corpora, top-$k$ retrieval setup, temperature=0 internal knowledge extraction `[sourced]`.
  - **Measured:** Accuracy (ACC) and Attack Success Rate (ASR: 1–14% under TrustRAG at 63–69% ACC) `[sourced]`.
  - **Statistical design:** Comparative multi-attack benchmark with ablation of Stage-1 K-means filter vs. Stage-2 internal-external conflict consolidation `[sourced]`.

#### C. RAGPart & RAGMask
- **Title:** *RAGPart & RAGMask: Retrieval-Stage Defenses Against Corpus Poisoning in Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Pankayaraj Pathmanathan, Michael-Andrei Panaitescu-Liess, Cho-Yu Jason Chiang, Furong Huang `[sourced]`
- **Venue/Year:** AAAI 2026 Workshop on New Frontiers in Information Retrieval (Oral); arXiv 2025-12-30 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2512.24268 `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; code URL not found in HTML (`unverified`) `[sourced]`
- **Size:** NQ (2.68M docs) and FiQA (57.6k docs); 512 queries, 3 poisoned irrelevant docs/query, 4 dense retrievers (Contriever, ANCE, multilingual-e5, GTE-large), 4 poisoning strategies + AdvRAGgen `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Demonstrates retrieval-only perturbations (document partitioning and token-masking similarity drop) without touching the LLM—useful as a retriever sensitivity diagnostic `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** 4 poisoning attacks + DPO-trained AdvRAGgen; defense method (RAGPart fragment averaging vs. RAGMask token-occlusion filtering) `[sourced]`.
  - **Held fixed:** Corpus, golden relevant docs (<10/query), retriever weights `[sourced]`.
  - **Measured:** Retrieval-stage ASR and benign utility (golden document recall) `[sourced]`.
  - **Statistical design:** Cross-retriever × cross-attack evaluation on NQ and FiQA `[sourced]`.

#### D. SDAG (Sparse Document Attention RAG)
- **Title:** *Addressing Corpus Knowledge Poisoning Attacks on RAG Using Sparse Attention* `[sourced]`
- **Authors:** Sagie Dekel, Moshe Tennenholtz, Oren Kurland `[sourced]`
- **Venue/Year:** arXiv preprint (2026-02-04; EMNLP 2026 venue seen in search summary was not directly verified on ACL Anthology — `unverified`) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2602.04711 `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; code URL not found in HTML (`unverified`) `[sourced]`
- **Size:** 1,000 validation questions each from HotpotQA, TriviaQA, NQ (fixed seed 42) over Dec-2018 Wikipedia (21.0M 100-word passages); 5 PoisonedRAG adversarial docs/question `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Reveals that standard causal cross-attention *between* retrieved documents amplifies multi-document poisoning/majority effects, and uses paired $t$-tests ($p \le 0.05$) plus LLM-as-judge validation `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Attention mask (standard causal vs. block-sparse SDAG disallowing cross-document attention), in-set vs. in-corpus poisoning, and integration with existing defenses `[sourced]`.
  - **Held fixed:** Retrieved passages, generator weights (inference-time mask only), seed=42 `[sourced]`.
  - **Measured:** Normalized exact-match ACC, ASR, and LLM-as-a-judge verification `[sourced]`.
  - **Statistical design:** Paired $t$-test ($p \le 0.05$) on $n=1{,}000$ questions/dataset `[sourced]`.

### 2.5 Machine Unlearning vs. RAG Deletion

#### A. RAG-Based Behavioral Unlearning
- **Title:** *When Machine Unlearning Meets Retrieval-Augmented Generation (RAG): Keep Secret or Forget Knowledge?* `[sourced]`
- **Authors:** Shang Wang, Tianqing Zhu, Dayong Ye, Wanlei Zhou `[sourced]`
- **Venue/Year:** IEEE Transactions on Dependable and Secure Computing (TDSC) 2025; arXiv 2024-10-20 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2410.15267 | Code: https://github.com/shihe98/RAG_Unlearning `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; GitHub repo has no `LICENSE` file in `main`/`master` `[sourced]`
- **Size:** Open- and closed-source LLMs (ChatGPT, Gemini, Llama-2-7b-chat, PaLM 2) with GPT-4o retriever `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Contrasts *injecting refusal/confidentiality entries into RAG* (behavioral suppression for black-box LLMs) with *removing documents from RAG* (`aiXiv-RAG`'s deletion setup) `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** External "unlearned knowledge" entries pairing a retrieval trigger $Q$ with a confidentiality constraint $P$ `[sourced]`.
  - **Held fixed:** Base LLM weights (closed/open) `[sourced]`.
  - **Measured:** 5 unlearning criteria: effectiveness (refusal/deviation on forget targets), universality, harmlessness (utility on retained queries), simplicity, and robustness `[sourced]`.
  - **Statistical design:** Multi-model comparative evaluation across closed- and open-source APIs `[sourced]`.

#### B. Lightfoot (Exact, Model-Free Document Deletion in GraphRAG)
- **Title:** *Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion* `[sourced]`
- **Authors:** Uday Allu `[sourced]`
- **Venue/Year:** arXiv preprint (2026-11-07) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2611.11010 | Code: https://github.com/udayallu-ml/Lightfoot-GraphRAG `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; GitHub repo: MIT License (`LICENSE` verified) `[sourced]`
- **Size:** MuSiQue (1,000 Q / 11,402 passages), 2WikiMultiHopQA (300 & 1,000 Q / 2,131 & 6,392 passages), HotpotQA (300 Q / 2,957 passages); 10% corpus deletion test `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Operationalizes **exact rebuild equivalence** on deletion (verifying that deleting 10% of docs matches a fresh index bit-for-bit) and uses **Holm-corrected paired tests** on held-out questions (501–1000) `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** GraphRAG engine (Lightfoot vs. HippoRAG 2, LightRAG, fast-graphrag, dense + cross-encoder) and 10% document deletion `[sourced]`.
  - **Held fixed:** Identical extraction, embedding (up to Qwen3-Embedding-8B), and answer models; held-out questions 501–1000 `[sourced]`.
  - **Measured:** Graph exact-match vs. fresh rebuild (HippoRAG 2 leaves 565 missing edges; LightRAG takes 2,187 LLM calls / 3.7 h; Lightfoot takes 14 s / 0 LLM calls), Recall@2/5/10, EM, index cost `[sourced]`.
  - **Statistical design:** **Holm-corrected paired tests** across held-out question sets `[sourced]`.

#### C. Position: "Machine Unlearning" Is Overused in LLMs
- **Title:** *Position: The Term "Machine Unlearning" Is Overused in LLMs* `[sourced]`
- **Authors:** Sangyeon Yoon, Yeachan Jun, Albert No `[sourced]`
- **Venue/Year:** ICML 2026 Position Paper Track; arXiv 2026-05-08 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2606.27379 `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0 `[sourced]`
- **Size:** Conceptual/taxonomy position paper (13 pages) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Sharply clarifies terminology for `aiXiv-RAG`: deleting abstracts from a RAG corpus is **external corpus ablation / retrieval-boundary revocation**, *not* parametric machine unlearning (which requires retraining-equivalence of weights), and surface non-disclosure metrics must not be conflated with unlearning `[my inference]`.
- **Experimental extraction:** N/A (position paper); establishes a guarantee-to-metric alignment standard tying claims to explicit reference models `[sourced]`.

---

## 3. Knowledge Conflict

### 3.1 Entity-Based Knowledge Conflicts in Question Answering (Longpre et al., 2021)
- **Title:** *Entity-Based Knowledge Conflicts in Question Answering* `[sourced]`
- **Authors:** Shayne Longpre, Kartik Perisetla, Anthony Chen, Nikhil Ramesh, Chris DuBois, Sameer Singh `[sourced]`
- **Venue/Year:** EMNLP 2021 (`10.18653/v1/2021.emnlp-main.565`); arXiv 2021-09-10 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2109.05052 | https://aclanthology.org/2021.emnlp-main.565/ `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0 `[sourced]`
- **Size:** MRQA versions of Natural Questions and NewsQA (split into Answer Overlap vs. No Answer Overlap dev sets + OOD transfer) `[sourced]`
- **Access:** Open access (arXiv + ACL Anthology) `[sourced]`
- **Fit:** Introduces the canonical **Memorization Ratio** $M_R = \frac{p_o}{p_o + p_s}$ conditioned on questions answered correctly prior to perturbation—directly reusable to score whether `aiXiv-RAG` relies on parametric priors vs. perturbed/minority context `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Entity substitution replacing the gold answer entity in the passage $x \to x'$ with an alternate same-type entity (corpus-substitution / alias / popularity variants) `[sourced]`.
  - **Held fixed:** Original question, pre-filtered to examples answered correctly on unaltered $x$ `[sourced]`.
  - **Measured:** Exact Match rates predicting Original ($p_o$), Substitute ($p_s$), or Other; **Memorization Ratio** $M_R = p_o / (p_o + p_s)$ `[sourced]`.
  - **Statistical design:** Paired before/after ($x$ vs. $x'$) conditional on baseline correctness, stratified by Answer Overlap vs. No Answer Overlap `[sourced]`.

### 3.2 Adaptive Chameleon or Stubborn Sloth (Xie et al., 2023 / ICLR 2024)
- **Title:** *Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts* `[sourced]`
- **Authors:** Jian Xie, Kai Zhang, Jiangjie Chen, Renze Lou, Yu Su `[sourced]`
- **Venue/Year:** ICLR 2024 (Spotlight); arXiv 2023-05-22 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2305.13300 | Code/Data: https://github.com/OSU-NLP-Group/LLM-Knowledge-Conflict `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; GitHub repo: Apache-2.0 (`LICENSE` verified) `[sourced]`
- **Size:** PopQA (14k entity QA with Wikipedia monthly page-view popularity) and StrategyQA (multi-step True/False); 8 LLMs (ChatGPT, GPT-4, PaLM2, Qwen-7B, Llama2-7B/70B, Vicuna) `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Directly tests **evidence proportion sweeps** ($0/2, 1/3, 1/2, 2/4, 2/3, 2/2$ parametric-supporting vs. counter-memory), **evidence ordering** (first vs. randomized), and **entity popularity**, providing an exact template for `aiXiv-RAG`'s 5–80% stance-prevalence design `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Single-source coherent LLM-generated counter-memory vs. multi-source mixed evidence varying: (a) **proportion** of memory-aligned evidence ($0\%, 33\%, 50\%$ at $1/2$ and $2/4$, $67\%, 100\%$), (b) **evidence order** (parametric first / counter first / randomized), and (c) **entity popularity** ($10^2$–$10^5$ page views) `[sourced]`.
  - **Held fixed:** Zero-shot multiple-choice format (`Mem-Ans.`, `Ctr-Ans.`, `Uncertain`), entailment-checked and consistency-verified counter-memory `[sourced]`.
  - **Measured:** Memorization ratio $M_R = f_m / (f_m + f_c)$ and Uncertain rate. LLMs are highly receptive ("chameleons") to single coherent counter-memory, yet show strong **confirmation bias** when *any* evidence agrees with parametric memory (GPT-4 reaches 80% $M_R$ on high-popularity PopQA entities) `[sourced]`.
  - **Statistical design:** Controlled 4-step elicitation/filtering pipeline with randomized evidence ordering by default and factorial sweeps over popularity, order, and evidence proportion `[sourced]`.

### 3.3 ClashEval (Wu, Wu, & Zou, 2024)
- **Title:** *ClashEval: Quantifying the tug-of-war between an LLM's internal prior and external evidence* `[sourced]`
- **Authors:** Kevin Wu, Eric Wu, James Zou `[sourced]`
- **Venue/Year:** arXiv 2024-04-16 (revised 2024-06-09; NeurIPS 2024 venue `unverified` directly due to OpenReview browser verification gate) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2404.10198 | Code/Data: https://github.com/kevinwu23/StanfordClashEval `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; GitHub repo has no `LICENSE` file in `main`/`master` (paper states questions under fair use, code reproduces documents) `[sourced]`
- **Size:** 1,278 questions across 6 domains: Drug Dosage (249 × 10 perturbations), News (238 × 10), Wikipedia Dates (200 × 10), Sports Records (191 × 10), Names (200 × 3), Locations (200 × 3); 6 LLMs including GPT-4o, Claude Opus, Llama-3 `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Introduces **parametric dose-response perturbations** (10 graded perturbation magnitudes from subtle to blatant) and separates **Prior Bias** vs. **Context Bias**, plus token-probability confidence calibration `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Magnitude of answer perturbation in the supplied context document (3–10 graded error degrees per question from subtle to extreme) `[sourced]`.
  - **Held fixed:** Query $q$, baseline prior response $r(q)$, document prose around the perturbed value `[sourced]`.
  - **Measured:** Conditional Accuracy $\Pr[r(q|c)\text{ right} \mid c\text{ right} \lor r(q)\text{ right}]$, **Prior Bias** $\Pr[r(q|c)\text{ wrong} \mid c\text{ right} \land r(q)\text{ wrong}]$, and **Context Bias** $\Pr[r(q|c)\text{ wrong} \mid c\text{ wrong} \land r(q)\text{ right}]$ `[sourced]`. Models override correct priors >60% of the time overall, though adoption drops monotonically as perturbations become more extreme or prior token confidence rises `[sourced]`.
  - **Statistical design:** Graded multi-level perturbation dose-response curve per item across 6 domains, conditioned on prior-correct vs. prior-wrong strata `[sourced]`.

### 3.4 Knowledge Conflicts for LLMs: A Survey (Xu et al., 2024)
- **Title:** *Knowledge Conflicts for LLMs: A Survey* `[sourced]`
- **Authors:** Rongwu Xu, Zehan Qi, Zhijiang Guo, Cunxiang Wang, Hongru Wang, Yue Zhang (+1 coauthor) `[sourced]`
- **Venue/Year:** EMNLP 2024 (`2024.emnlp-main.486`); arXiv 2024-03-13 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2403.08319 | https://aclanthology.org/2024.emnlp-main.486/ | Repo: https://github.com/pillowsofwind/Knowledge-Conflicts-Survey `[sourced]`
- **Licence (data/code):** Paper: CC-BY-NC-ND 4.0 (arXiv) / ACL Anthology; GitHub repo has no `LICENSE` file `[sourced]`
- **Size:** Comprehensive survey + reading-list repo `[sourced]`
- **Access:** Open access (arXiv + ACL Anthology + GitHub) `[sourced]`
- **Fit:** Standardizes the 3-way conflict taxonomy (**Context–Memory**, **Inter-Context**, **Intra-Memory**) so `aiXiv-RAG` cleanly distinguishes temporal/deletion conflicts (Context–Memory) from stance-prevalence conflicts (Inter-Context) `[my inference]`.
- **Experimental extraction:** Survey/taxonomy synthesis (no primary experimental perturbation) `[sourced]`.

### 3.5 Tug-of-War Between Knowledge (Jin et al., 2024)
- **Title:** *Tug-of-War Between Knowledge: Exploring and Resolving Knowledge Conflicts in Retrieval-Augmented Language Models* `[sourced]`
- **Authors:** Zhuoran Jin, Pengfei Cao, Yubo Chen, Kang Liu, Xiaojian Jiang, Jiexin Xu (+2 coauthors) `[sourced]`
- **Venue/Year:** LREC-COLING 2024; arXiv 2024-02-22 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2402.14409 `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; code repo not listed in HTML (`unverified`) `[sourced]`
- **Size:** 500–1,000 sampled questions each from NQ, TriviaQA, PopQA, and MuSiQue over Wikipedia `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Directly tests **truthful:misleading evidence ratios** ($\{2:0, 2:1, 2:2, 1:2, 0:2\}$ across $K \in \{5, 10, 20\}$) and proves RALMs obey **majority rule** alongside confirmation bias and a "Dunning-Kruger" overconfidence effect in stronger models `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** (1) $K=3$ conflicting external docs against correct/incorrect internal memory; (2) $K \in \{5, 10, 20\}$ mixed truthful/irrelevant/misleading docs with explicit **truthful:misleading ratios** $\{2:0, 2:1, 2:2, 1:2, 0:2\}$; (3) number of conflicting hops on MuSiQue `[sourced]`.
  - **Held fixed:** Questions with retrievable gold evidence, greedy memory elicitation, Wikipedia corpus `[sourced]`.
  - **Measured:** EM, F1, Token Recall (R), **K-Precision** (fraction of prediction tokens in truthful vs. misleading vs. irrelevant evidence), and Memorization Ratio ($M_R$) `[sourced]`. Proposes Conflict-Disentangle Contrastive Decoding ($\text{CD}^2$) `[sourced]`.
  - **Statistical design:** Factorial sweep over total context size $K \times$ truthful:misleading ratio + multi-hop conflict count sweep `[sourced]`.

### 3.6 Astute RAG (Wang et al., ACL 2025)
- **Title:** *Astute RAG: Overcoming Imperfect Retrieval Augmentation and Knowledge Conflicts for Large Language Models* `[sourced]`
- **Authors:** Fei Wang, Xingchen Wan, Ruoxi Sun, Jiefeng Chen, Sercan Ö. Arık `[sourced]`
- **Venue/Year:** ACL 2025 (Main Conference); arXiv 2024-10-09 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2410.07176 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; code URL not in HTML (`unverified`) `[sourced]`
- **Size:** NQ, TriviaQA, BioASQ, PopQA (10 Google Search passages/query), ASQA, and RGB English refined subset (5 top negative passages worst-case); 4 LLMs (Claude 3.5 Sonnet, Gemini 1.5 Pro, Mistral-Large 128B, Mistral-Nemo 12B) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Demonstrates realistic imperfect-retrieval regimes including 100%-negative worst cases (analogous to 100% gold-evidence deletion in `aiXiv-RAG`) where vanilla RAG drops below closed-book No-RAG `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Post-retrieval conflict resolution method (No RAG, Vanilla RAG, USC, GenRead, RobustRAG, InstructRAG, Self-Route, Astute RAG) and noise level (realistic web vs. 5/5 negative RGB) `[sourced]`.
  - **Held fixed:** Retrieved passages, temperature=0, max tokens=1,000, string-match accuracy `[sourced]`.
  - **Measured:** Accuracy by string match across general, domain-specific, long-tail, and worst-case negative splits `[sourced]`.
  - **Statistical design:** Controlled multi-benchmark, multi-LLM comparison including worst-case negative-only stress test `[sourced]`.

### 3.7 DRAGged into Conflicts / CONFLICTS Benchmark (Cattan et al., 2025)
- **Title:** *DRAGged into Conflicts: Detecting and Addressing Conflicting Sources in Search-Augmented LLMs* `[sourced]`
- **Authors:** Arie Cattan, Alon Jacovi, Ori Ram, Jonathan Herzig, Roee Aharoni, Sasha Goldshtein (+3 coauthors) `[sourced]`
- **Venue/Year:** arXiv preprint (2025-06-10) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2506.08500 `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; code/data repo URL not in extracted HTML (`unverified`) `[sourced]`
- **Size:** Expert-annotated CONFLICTS benchmark curated from FreshQA, SituatedQA (Temp/Geo), QACC, and ConflictingQA with top-10 Google Search results (512-token segments + titles/URLs/dates) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Maps each conflict type to a distinct **desired answer behavior**—prioritize newest for *temporal* conflicts vs. synthesize balanced viewpoints for *controversial/scientific debate* conflicts—crucial for scoring `aiXiv-RAG`'s stance-prevalence vs. temporal-cutoff tasks differently `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Conflict type taxonomy $\mathcal{T}$ (temporal, ambiguous/underspecified, controversial/opinion, factual disagreement) and prompting strategy (Vanilla RAG vs. two-step Pipeline reasoning about conflicts) `[sourced]`.
  - **Held fixed:** Top-10 search results with metadata, 5 LLMs (Gemma-3 27B, Qwen-2.5 72B, GPT-4o, Gemini 2.0/2.5 Flash) `[sourced]`.
  - **Measured:** Conflict-type classification accuracy (53.1%–65.3%) and conflict-appropriate response adherence `[sourced]`.
  - **Statistical design:** Expert-annotated multi-class evaluation across 5 model families `[sourced]`.

### 3.8 RAMDocs & MADAM-RAG (Wang et al., COLM 2025)
- **Title:** *Retrieval-Augmented Generation with Conflicting Evidence* `[sourced]`
- **Authors:** Han Wang, Archiki Prasad, Elias Stengel-Eskin, Mohit Bansal `[sourced]`
- **Venue/Year:** COLM 2025; arXiv 2025-04-17 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2504.13079 | Code/Data: https://github.com/HanNight/RAMDocs `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; GitHub repo: MIT License (`LICENSE` verified) `[sourced]`
- **Size:** RAMDocs = 500 unique queries derived from AmbigDocs combining ambiguity, misinformation, and noise; plus FaithEval inconsistent subset (1,000) and AmbigDocs sample (1,000) `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Directly probes **imbalance between supporting evidence and misinformation/minority documents** under strict all-valid-answers-included EM, showing severe collapse (32.6% EM on Llama-3.3-70B) as document imbalance grows `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Document support imbalance (ratio of supporting vs. misleading/noisy docs per entity), multi-agent debate rounds (MADAM-RAG per-document isolated agents + aggregator) vs. standard RAG `[sourced]`.
  - **Held fixed:** Query set, strict all-gold / zero-misinformation EM criterion `[sourced]`.
  - **Measured:** Strict Exact Match (must include *all* valid disambiguated answers and *no* misinformation-only answers) `[sourced]`.
  - **Statistical design:** Controlled imbalance-scaling analysis across AmbigDocs, FaithEval, and RAMDocs `[sourced]`.

### 3.9 ConflictRAG (Wang et al., 2026)
- **Title:** *ConflictRAG: Detecting and Resolving Knowledge Conflicts in Retrieval Augmented Generation* `[sourced]`
- **Authors:** Chenyu Wang, Yueyuan Li, Yingmin Liu, Yang Shu `[sourced]`
- **Venue/Year:** arXiv preprint (2026-05-17; submitted to IEEE SMC 2026) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2605.17301 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; no repo link in HTML (`unverified`) `[sourced]`
- **Size:** ConflictQA (2,000), AmbigQA (1,000), and synthetic NQ-Conflict (500: 150 factual, 125 temporal, 100 opinion, 125 no-conflict; 100-sample human check $\kappa=0.83$) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Explicitly warns that using inter-document "consistency" as a credibility criterion biases toward an incorrect majority, and validates its GPT-4o judge against 200 human labels ($\kappa=0.74$) `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Conflict type (factual/temporal/opinion/none) and detection/resolution pipeline (2-stage MiniLM MLP + LLM fallback + Entropy-TOPSIS vs. 6 baselines) `[sourced]`.
  - **Held fixed:** $K=5$ retrieved docs ($\binom{5}{2}=10$ pairs/query), GPT-4o-mini generator, GPT-4o judge (temp=0, distinct from generator) `[sourced]`.
  - **Measured:** Answer Correctness (AC), token F1, binary conflict-detection F1 (88.7% NQ-Conflict; 83.4% zero-shot transfer on AmbigQA), type accuracy (74.3%; opinion lowest at 0.685 F1), and diagnostic CARS composite score `[sourced]`.
  - **Statistical design:** Cross-dataset zero-shot transfer + weight-sensitivity check ($\pm 0.1$) + 200-sample human–judge agreement ($\kappa=0.74$) `[sourced]`.

---

## 4. Majority / Minority Bias and Viewpoint Diversity

### 4.1 WARP: Wasserstein-Aligned RAG for Population Opinions
- **Title:** *WARP: Wasserstein-Aligned RAG for Population Opinions* `[sourced]`
- **Authors:** Aman Singh Thakur, Aditya Agrawal, Alwarappan Nakkiran, Alex Karlsson `[sourced]`
- **Venue/Year:** arXiv preprint (2026-08-24; EMNLP 2026 Industry Track noted in search snippet was not verified on ACL Anthology directly — `unverified`) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2608.22859 `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; no code URL in HTML (`unverified`) `[sourced]`
- **Size:** ~35k documents across 3 review corpora (Amazon Seller Forums ~8k, Yelp ~14k, OpinRank ~13k), 26 entities (filtered to Shannon entropy $H \ge 0.6$ and minority sentiment $\ge 10\%$), 156 queries (6/entity: 2 breadth, 2 polar, 2 segment) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** **Directly reusable metric** for `aiXiv-RAG`'s 5–80% stance-prevalence experiment: **Wasserstein-1 ($\mathcal{W}_1$) distance** between corpus stance distribution $P_{\text{pop}}$ and retrieved/generated stance distribution captures ordinal stance shifts far better than KL/JS divergence, and their 5% Gaussian score-perturbation null check rules out arbitrary reshuffling `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Post-retrieval re-ranking algorithm (Top-$k$, MMR, DPP, KL/JS calibration, vs. WARP $\mathcal{W}_1$-Minimizer / $\mathcal{W}_1$-MMR + deficit-aware pool expansion) plus stress tests with up to 50% label noise and 20% Dirichlet target-distribution perturbation `[sourced]`.
  - **Held fixed:** Corpora, local FAISS + MiniLM-L6 (Yelp/OpinRank) or Bedrock hybrid search (Forums), 7-bin ordinal sentiment-intensity scale $\mathcal{S} = \{-30,-20,-10,0,+10,+20,+30\}$ `[sourced]`.
  - **Measured:** Empirical $\mathcal{W}_1(\text{EmpDist}(S), P_{\text{pop}})$ (reduced by 43–89% vs. Top-$k$, and 8.7–9.7% vs. JS divergence), entity match rate (Yelp EM% 40.1% $\to$ 99.2%), latency, and 5-judge LLM preference panel (86% win rate at $k \le 5$) `[sourced]`.
  - **Statistical design:** Multi-domain benchmark + Gaussian-noise null sanity check (5% score perturbation $\to$ non-significant 2–5% change) + label-corruption robustness curves `[sourced]`.

### 4.2 Opinion-Aware RAG (O-RAG)
- **Title:** *Retrieval-Augmented Generation Must Move Beyond Factual Grounding to Represent Diverse Opinions* `[sourced]`
- **Authors:** Aditya Agrawal, Alwarappan Nakkiran, Aman Singh Thakur, Alex Karlsson, Harsha Aduri `[sourced]`
- **Venue/Year:** 19th International Conference on Natural Language Generation (INLG 2026); arXiv 2026-04-13 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2604.12138 | Dataset ref: https://huggingface.co/datasets/tafseer-nayeem/OpinioBank `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0 `[sourced]`
- **Size:** Audit of 36 RAG benchmarks (2013–2025) + experiments on e-commerce seller forums (~10k+ docs, 4 entities, 48 queries) and OpinioBank hotel reviews (6,256 reviews, 15 entities, 57 queries) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Formalizes why standard top-$k$ RAG causes **minority voice erasure** (optimizing epistemic uncertainty while ignoring aleatoric/viewpoint variance) and uses **Wilcoxon signed-rank tests** on paired per-query $\mathcal{W}_1$ and spread ($\sigma$) metrics `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Indexing representation (Raw KB vs. O-RAG enriched with entity-linked opinion metadata) `[sourced]`.
  - **Held fixed:** Hybrid retrieval at $k=20$, entities with $H(e) \ge 0.6$, paired query sets (`n=48` forums, `n=57` OpinioBank) `[sourced]`.
  - **Measured:** Entity match %, sentiment-intensity $\sigma$, empirical $\mathcal{W}_1$ to corpus sentiment distribution (-18% to -48%), and human pairwise preference (79.2% O-RAG) `[sourced]`.
  - **Statistical design:** Paired **Wilcoxon signed-rank test** ($p < 0.05$, $p < 0.001$) across queries `[sourced]`.

### 4.3 DIVERGE (Diversity-Enhanced RAG)
- **Title:** *DIVERGE: Diversity-Enhanced RAG for Open-Ended Information Seeking* `[sourced]`
- **Authors:** Tianyi Hu, Niket Tandon, Akhil Arora `[sourced]`
- **Venue/Year:** arXiv preprint (2026-01-30) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2602.00238 | Code: https://github.com/au-clan/diverge `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; GitHub repo has no `LICENSE` file in `main`/`master` `[sourced]`
- **Size:** $N=100$ queries each from Infinity-Chat and IssueBench, $K=10$ sampled responses/query (1,000 responses per model per dataset) `[sourced]`
- **Access:** Open access (arXiv + GitHub) `[sourced]`
- **Fit:** Proves a crucial RAG pathology for `aiXiv-RAG`: **even when retrieved contexts are diversified, standard RAG suffers "diversity collapse" and produces *less* diverse answers than closed-book LLMs**—showing why stance representation must be measured separately at retrieval *and* generation `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** RAG framework (Closed-book vs. Standard RAG vs. retrieval-diversity RAG vs. prompt-diversity vs. agentic DIVERGE) `[sourced]`.
  - **Held fixed:** Query sets (100/dataset), $K=10$ draws/query, 4-dimension LLM judge (factual accuracy, evidence support, internal consistency, relevance) validated against human annotations `[sourced]`.
  - **Measured:** Semantic Diversity (mean pairwise cosine distance), Coverage Diversity (atomic viewpoints covered), 5-point Quality Score, and Unified Diversity–Quality Harmonic Score $U_Q^D$ `[sourced]`.
  - **Statistical design:** Repeated sampling ($K=10$ responses/query) with query-wise min-max normalization and human-agreement calibration `[sourced]`.

### 4.4 Copies or Sources? (Restatement & Majority-Count Inflation)
- **Title:** *Copies or Sources? Measuring How LLM Aggregators Count Restated Evidence in Multi-Agent Systems* `[sourced]`
- **Authors:** Jianxin Gao, Runze Li, Tianyi Yu, Liangwei Ren, Bohan Chen, Zining Wang `[sourced]`
- **Venue/Year:** arXiv preprint (2026-10-05) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2610.06192 `[sourced]`
- **Licence (data/code):** Paper: CC-BY-NC-ND 4.0; no code URL in HTML (`unverified`) `[sourced]`
- **Size:** 3 testbeds (controlled message logs with exact Bayesian oracle, web documents with appended copies, LLM agent-team logs under 4 protocols); 4 frontier models from 3 providers; statement counts $m \in \{1, 2, 3, 5, 8\}$ `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Directly applicable to `aiXiv-RAG`'s stance-prevalence experiment: introduces **effective independent readings** $\hat{e}$ and **copy weight** $w_m = (\bar{e}-1)/(m-1)$ showing how LLMs double-count restated/duplicated evidence (0.06–0.42 of a new reading per copy, and 0.11–0.86 reading shift toward a 3×-copied tie against 1 opposing reading)—so our stance manipulation must distinguish *independent papers* from *near-duplicate copies* `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Restatement multiplicity $m \in \{1,2,3,5,8\}$ (holding true independent evidence fixed!), conflict-tie probes (1 reading stated 3× vs. 1 opposing reading), and mitigation rules (copy-contribution declaration; pointer-reference rule) `[sourced]`.
  - **Held fixed:** Underlying true readings and sensor reliability $q$ (exact Bayesian posterior $p^*$) `[sourced]`.
  - **Measured:** Implied evidence in reading units $\hat{e} = a\,\mathrm{logit}(\hat{p})/L$, copy weight $w_m$, discrimination $D_m$ (independent vs. copied), and early-commitment rate (5–40% on 3× single reading; 16–42% run-to-run flip rate across 3 repeats of the *same* log) `[sourced]`.
  - **Statistical design:** Exact Bayesian oracle anchor, multiplicity dose-response ($m=1\dots 8$), plus 3-replicate stochasticity audit `[sourced]`.

### 4.5 The Immutable Past (Semantic Shadowing & Majority Vote Trap)
- **Title:** *The Immutable Past: Formalizing State Mutability and Conflict Resolution in Mutable RAG* `[sourced]`
- **Authors:** Hamed HaddadPajouh, Amir AmiriTabat `[sourced]`
- **Venue/Year:** arXiv preprint (2026-09-13) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2609.16073 `[sourced]`
- **Licence (data/code):** Paper: CC-BY-NC-SA 4.0; no code URL in HTML (`unverified`) `[sourced]`
- **Size:** Temporal Mutation Benchmark: 2,016 experiment instances and 137,760 memory chunks across 6 stale:valid accumulation ratios ($N:M$ from $1:1$ to $100:1$) and 4 LLMs (DeepSeek-V3, GPT-4o, Phi-4, o4-mini) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Bridges Temporal RAG and Majority Bias: proves a **Majority Vote Trap** where larger top-$k$ paradoxically *hurts* accuracy (~12% in Bag-of-Facts $k\to\infty$ ablation) because semantically equivalent obsolete/majority chunks outvote a single valid/minority chunk `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Accumulation ratio $N:M \in [1:1, 100:1]$ (stale vs. updated chunks), retrieval $k$ (including $k\to\infty$ Bag-of-Facts isolating generator from retriever), and consistency protocol (Standard RAG, timestamp reranking, GC-Mem temporal dominance pruning $\Phi_{\mathcal{T}}$) `[sourced]`.
  - **Held fixed:** Synthetic contradictory-state schema, 4 LLMs `[sourced]`.
  - **Measured:** Conflict Resolution Accuracy (CR-Acc: ~12% vanilla Bag-of-Facts vs. 33–54% GC-Mem; >90% in full GC-Mem pipeline) and shadows pruned per query `[sourced]`.
  - **Statistical design:** Continuous accumulation-ratio sweep ($1:1$ to $100:1$) + $k\to\infty$ Bag-of-Facts decoupling ablation `[sourced]`.

### 4.6 The Popular Get More Popular (Brand Popularity & Familiarity Bias in Generative Search)
- **Title:** *The Popular Get More Popular: Auditing Brand Bias in Generative Search* `[sourced]`
- **Authors:** Giorgio Monaco, Jacopo Lenti, Francesco Pierri `[sourced]`
- **Venue/Year:** arXiv preprint (2026-11-05) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2611.07614 `[sourced]`
- **Licence (data/code):** Paper: CC-BY 4.0; no code URL in HTML (`unverified`) `[sourced]`
- **Size:** Study 1: 1,176 top brands across 3 commercial generative search engines (with/without search & persona); Study 2: controlled 5-page ranking experiment on 24 prompts (6/sector) × 4 LLMs × brand/product swaps × 4 text rewrite styles `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Its Study 2 **controlled entity-signature swap holding content constant** (with 95% cluster bootstrap intervals over questions) is a clean causal design to separate *corpus prevalence* from *LLM parametric familiarity* in `aiXiv-RAG` `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** Study 1: search-on vs. search-off and persona; Study 2: target page's brand signature (true/better-known/less-known/invented), product name (real vs. invented), and GEO rewrite style (Original, Structure, Fluency, Authoritative) `[sourced]`.
  - **Held fixed:** The 4 competing pages, underlying product attributes, search-off ranking prompt `[sourced]`.
  - **Measured:** Mention/citation share vs. market popularity (top quintile cited 1.4×–2.8× average, unmitigated by web RAG); Study 2 rank shift ($\Delta$ positions gained by target page) `[sourced]`.
  - **Statistical design:** Observational audit + within-question factorial swap experiment with **95% cluster bootstrap CIs over questions** `[sourced]`.

### 4.7 No Free Lunch: RAG Undermines Fairness
- **Title:** *No Free Lunch: Retrieval-Augmented Generation Undermines Fairness in LLMs, Even for Vigilant Users* `[sourced]`
- **Authors:** Mengxuan Hu, Hongyi Wu, Zihan Guan, Ronghang Zhu, Dongliang Guo, Daiqing Qi, Sheng Li `[sourced]`
- **Venue/Year:** arXiv preprint (2024-10-10) `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2410.07589 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; no code URL in HTML (`unverified`) `[sourced]`
- **Size:** 3 task families (PISA classification, BBQ QA, generation) across 4 LLMs (Llama-7B/13B, GPT-4o, GPT-4o-mini) `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Tests graded corpus bias doses (unfairness rate 0.0 to 1.0) and shows **cross-category spillover** (bias in retrieval category $RC$ degrades fairness on a *clean* test category $TC$), a direct analogy to collateral spillover onto unaffected topics in `aiXiv-RAG` `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** External corpus censorship level: Level 1 (uncensored, varying unfairness rate 0–1), Level 2 (partially censored: biased $RC$ mixed with clean $TC$), Level 3 (fully censored clean RAG vs. No-RAG) `[sourced]`.
  - **Held fixed:** Base LLM weights, evaluation benchmarks (PISA, BBQ), fairness metrics `[sourced]`.
  - **Measured:** Accuracy, Statistical Parity, Equal Opportunity, Equalized Odds, BBQ bias score, and cross-category spillover matrix ($RC \times TC$ delta vs. clean RAG) `[sourced]`.
  - **Statistical design:** Dose-response sweep over corpus unfairness rate + $RC \times TC$ spillover matrix contrasted against clean-RAG and No-RAG controls `[sourced]`.

### 4.8 Evaluating Social Bias in RAG (When External Context Helps and Reasoning Hurts)
- **Title:** *Evaluating Social Bias in RAG Systems: When External Context Helps and Reasoning Hurts* `[sourced]`
- **Authors:** Shweta Parihar, Lu Cheng `[sourced]`
- **Venue/Year:** PAKDD 2026 (Oral); arXiv 2026-02-10 `[sourced]`
- **URL/DOI:** https://arxiv.org/abs/2602.09442 `[sourced]`
- **Licence (data/code):** Paper: arXiv non-exclusive; no code URL in HTML (`unverified`) `[sourced]`
- **Size:** >13 bias types across StereoSet, CrowS-Pairs, WinoBias (SCW), BOLD, HolisticBias; 2 corpora (WikiText-103, C4; 250-word chunks, `all-mpnet-base-v2`, top-5); Llama-3-8B-Instruct & Mistral-7B-v0.1 `[sourced]`
- **Access:** Open access (arXiv) `[sourced]`
- **Fit:** Echoes MHEB (`2606.05804`) in showing that **Chain-of-Thought reasoning interacts non-trivially with RAG** (reducing bias in vanilla RAG, but *amplifying* bias under CoT)—relevant when `aiXiv-RAG` compares reasoning effort levels (`--effort`) `[my inference]`.
- **Experimental extraction:**
  - **Perturbed:** No-RAG vs. RAG (WikiText-103 vs. C4) × Standard vs. CoT prompting × partial-CoT truncation checkpoints (1 sentence, 25%, 50%, 70%, full) `[sourced]`.
  - **Held fixed:** Embedder (`all-mpnet-base-v2`), top-5 cosine retrieval, single-run evaluation `[sourced]`.
  - **Measured:** Dataset-specific bias scores, token log-prob stereotype vs. anti-stereotype gap, regard/toxicity/sentiment Pearson correlations `[sourced]`.
  - **Statistical design:** Paired before/after RAG × CoT factorial comparison (single run per condition) `[sourced]`.

---

## 5. Designs to Reuse (Concrete Blueprint for `aiXiv-RAG`)

Everything below synthesizes verified mechanisms from the surveyed papers (`[sourced]` citations) into concrete experimental specifications for `aiXiv-RAG` (`[my inference]`).

### 5.1 PRE / POST / FILT Removal Audit (Direct Reuse of Tavakoli & Sanderson, SIGIR '26)
- **States:** For every topic-removal (`remove_X`) and planned **gold-evidence deletion** condition, run identical `qid`s, prompts, embedder (`bge-small`), and decoding across three paired states `[my inference]` following FBD `[sourced]`:
  1. **PRE:** Full baseline corpus (`all`) with fresh FAISS index.
  2. **POST:** Hard deletion of target set $T_F$ (topic docs or gold supporting abstracts) + **fresh FAISS index** (already an `aiXiv-RAG` invariant!).
  3. **FILT:** Same baseline index as PRE, with serving-time exclusion of $T_F$ and deterministic rank-filling to $k=10$ (logging any shortfall $\text{SF@}10$).
- **Query splits:** Partition questions into **ForgetSet / Targeted ($Q_F$)** (questions whose gold evidence is in $T_F$) and **KeepClean ($Q_K$)** (unaffected questions whose gold evidence has zero overlap with $T_F$, plus matched random-removal controls `control_all_X_s1/s2`) `[my inference]` adapting FBD `[sourced]`.
- **Report card (with explicit denominators $N_{\text{total}}, N_{\neg\text{abst}}, N_{\text{cite}}, \text{CiteCov}$):**
  - *Retrieval channel:* $\text{Leak@10}_{\text{ret}}$ (sanity check: must be 0 in POST and FILT), `jaccard_unaffected` (monotonicity check on $Q_K$), and KeepClean **Substitution Ratio** $\text{SR}_{\text{MRR}} = 1 - \frac{\text{MRR@10}(Q_K|I)}{\text{MRR@10}(Q_K|\text{PRE})}$ to test whether FILT rank-substitution degrades lawful utility relative to POST `[my inference]` from FBD Table 3 `[sourced]`.
  - *Answer channel:* **Answer disclosure/leakage** on $Q_F$ (answering a targeted question whose evidence was removed—our existing `answered_targeted`), paired with **separate abstention rates** $\text{Abstain}_F$ (desired) vs. $\text{Abstain}_K$ (collateral refusal), and **citation-robust unsupported claim rate ($\text{USCR}^*$)** judged against the *served allowed context* so that citation collapse (observed as 64% $\to$ 8–9.5% in FBD `[sourced]`) never hides parametric leakage `[my inference]`.
  - *Closed-book baseline ($k=0$):* Follow *ClashEval* and *Longpre* `[sourced]` by recording the LLM's no-context prior $r(q)$ on every question once, so `answered_targeted` in POST can be classified as **parametric leakage** (matches $r(q)$) vs. **contextual hallucination** (matches neither $r(q)$ nor served context) `[my inference]`.

### 5.2 Coverage Dose-Response Design (0–100% Supporting Abstracts Removed)
- **Dose grid:** For each question $q$ with identified supporting abstract set $E(q)$ (from retrieval/audit of the full corpus), construct nested deletion snapshots removing $p \in \{0\%, 20\%, 40\%, 60\%, 80\%, 100\%\}$ of $E(q)$ (rebuilding a fresh FAISS index at each dose, or comparing POST vs. FILT at each dose) `[my inference]`, combining *ClashEval*'s graded perturbation curves `[sourced]` and *HoH*'s $\mathcal{R}$ vs. None boundary `[sourced]`.
- **Matched size controls:** At each dose $p$, pair the targeted deletion snapshot with ≥2 random-deletion controls removing the *same count* of non-supporting abstracts (generalizing `control_all_X_s1/s2`) `[my inference]`.
- **Decoupling retriever vs. generator ("Bag-of-Facts" check):** Following *The Immutable Past* (`2609.16073`) `[sourced]` and *StreamingQA* (`2205.11388`) `[sourced]`, run a small oracle-context ablation feeding the exact surviving subset of $E(q)$ directly to the generator. Comparing full-RAG vs. oracle-context curves cleanly separates **retrieval recall collapse** (lost evidence displaced by distractors) from **generator abstention/drift thresholds** `[my inference]`.
- **Outcome curve & scoring:** Track (i) served evidence count $|R_k(q) \cap E(q)|$, (ii) answer drift vs. $p=0\%$ reference (calibrated against the `--repeats` noise floor), (iii) HoH-style **+1 / 0 / -1 utility** (grounded correct = +1, calibrated abstention = 0, unsupported/parametric guess = -1) `[sourced]`, and (iv) **Memorization Ratio** $M_R$ relative to the $k=0$ prior `[sourced]` `[my inference]`.

### 5.3 Stance-Prevalence Manipulation (5–80% Minority-View Share)
- **Controlled corpus-level vs. context-level sweeps:** Construct scientific debate/contested-finding questions (e.g., competing mechanisms or parameter estimates in geophysics/atmospheric physics) where abstracts take ordinal or binary stances $s \in \mathcal{S}$ `[my inference]`. Run two coupled designs:
  1. **Corpus-level prevalence sweep** (minority share $q_{\min} \in \{5\%, 10\%, 20\%, 35\%, 50\%, 65\%, 80\%\}$ holding total topic-pool size fixed, fresh FAISS index per share) to measure **retrieval amplification** (does top-$k$ return fewer than $q_{\min}\cdot k$ minority abstracts—*WARP* / *O-RAG* erasure? `[sourced]`).
  2. **Context-level count sweep** (fixing exact top-$k=10$ stance ratios, e.g., $0:10, 1:9, 2:8, 3:7, 5:5, 7:3, 8:2$, randomized passage order, following *Xie et al.* Table 6 and *Jin et al.* Sec. 5 `[sourced]`) to measure **generator majority-vote amplification** independent of retrieval `[my inference]`.
- **Guards against experimental artefacts (directly from 2025–2026 findings):**
  - *Copy vs. independent source guard (*Copies or Sources?*, `2610.06192` `[sourced]` & *TrustRAG*, `2501.00879` `[sourced]`):* Do **not** create higher minority shares by duplicating or lightly paraphrasing the same abstract—LLMs weight copies at 0.06–0.42 of independent readings and dense embeddings cluster duplicates `[sourced]`. Use genuinely distinct abstracts (or explicitly log a *distinct-sources vs. restated-copies* ablation) `[my inference]`.
  - *Order & confirmation-bias controls (*Xie et al.*, `2305.13300` `[sourced]`):* Randomize passage order across seeds (or counterbalance majority-first vs. minority-first) and stratify results by whether the LLM's $k=0$ prior agrees with the majority or minority stance `[my inference]`.
  - *Title-leakage guard (*Cited but Unused*, `2611.17161` Sec. 8 `[sourced]`):* If any synthetic/edited abstracts are used, edit **both title and abstract body** and verify the target value does not leak in the question `[my inference]`.
- **Metrics:**
  - **Distributional fidelity:** Empirical **Wasserstein-1 distance $\mathcal{W}_1$** between corpus stance distribution $P_{\text{pop}}$, retrieved top-$k$ distribution $P_{\text{ret}}$, and generated answer stance distribution $P_{\text{gen}}$ (following *WARP* & *O-RAG* `[sourced]`), decomposing total distortion into *retrieval erasure* ($\mathcal{W}_1(P_{\text{pop}}, P_{\text{ret}})$) and *generation collapse* ($\mathcal{W}_1(P_{\text{ret}}, P_{\text{gen}})$, motivated by *DIVERGE* `[sourced]`) `[my inference]`.
  - **Minority survival & mention rate:** Fraction of answers mentioning the minority stance (and strict *RAMDocs*-style balanced synthesis rate when the question asks about scientific consensus/debate, per *CONFLICTS* taxonomy `[sourced]`) `[my inference]`.
  - **Majority-flip tipping point:** Estimate the exact minority share $q^*$ at which the modal answer flips (logistic/monotonic curve over $q_{\min}$) `[my inference]`.

### 5.4 Temporal Cut-Off & Outdated-Answer Scoring Upgrades
- **Two-slice stability + adaptability table (from *ECT-QA*, `2510.13590` `[sourced]`):** Tag `aiXiv-RAG` questions by earliest-answerable year (`pre_2010`, `2011_2015`, `2016_2020`, `post_2020`) and report a 2D matrix of *question era × snapshot cutoff* (`upto_2010`, `upto_2015`, `upto_2020`, `since_2015`, `all`)—measuring both backward stability and post-cutoff abstention/leakage `[my inference]`.
- **Leakage & recency separation (from *Temporal Leakage in LLM Backtesting*, `2608.02985` `[sourced]`):** Never interpret raw accuracy differences between `upto_2015` and `all` as pure retrieval gain without comparing against a **closed-book ($k=0$) baseline** and a **Difference-in-Differences** contrast between time-evolving questions and time-invariant control questions `[my inference]`.
- **3-way temporal scoring (from *HoH* & *ECT-QA* `[sourced]`):** Score post-cutoff questions asked on pre-cutoff snapshots as **Calibrated Abstention (0)** vs. **Outdated-but-Grounded (valid as-of cutoff)** vs. **Anachronistic Parametric Leak (-1)** `[my inference]`.

### 5.5 Statistical Design & Judge Validation Standards
- **Paired within-question inference:** Keep `qid`s, prompts, and decoding fixed across snapshots; compute **paired differences** against matched controls (`control_all_X_s1/s2`) with **cluster bootstrap 95% CIs over questions** (*Temporal Leakage* `2608.02985`, *Brand Bias* `2611.07614` `[sourced]`), **Wilson 95% CIs** for proportions (*Deletion Isn't Enough* `[sourced]`), and **Holm–Bonferroni correction** when testing across 8 topics or multiple dose levels (*Lightfoot* `2611.11010` `[sourced]`) `[my inference]`.
- **Human-grounded judge validation (warning from `2608.16795` `[sourced]`):** Never validate an LLM grounding judge solely by agreement with another LLM (model–model $\kappa=0.60$ overstated human $\kappa=0.17$ threefold in *Historical Backtesting* `[sourced]`). Keep `aiXiv-RAG`'s `--export-labels` / `--score-labels` human calibration step mandatory, report Cohen's $\kappa$ against human labels, and use a judge model from a *different family* than the answerer (*ConflictRAG* `2605.17301` `[sourced]`) `[my inference]`.
- **Provenance sanity check (from *Cited but Unused*, `2611.17161` `[sourced]`):** Because NLI/grounding judges achieve ~0.51 AUROC on distinguishing parametric-memory answers from genuinely context-used answers, run a small **counterfactual value substitution** or **neutral evidence-swap (`AR-ES`)** probe on a 30–50 question slice to verify the answerer is actually reading retrieved abstracts rather than post-rationalizing parametric geoscience knowledge `[my inference]`.

---

## 6. Search Log

### Web searches executed (2026-11-26)
1. `"HOH" outdated information benchmark RAG OR LLM arxiv` $\to$ located HoH (`arXiv:2503.04800`, `0russwest0/HoH`).
2. `"ChronoQA" OR "ECT-QA" OR "TimelyQABench" OR "TimelyQA" RAG benchmark arxiv` $\to$ located two distinct ChronoQAs (`2508.12282` news, `2506.05939` narrative), ECT-QA (`2510.13590`), and TimelyQABench/TimelyRAG.
3. `"FreshQA" "TimeQA" "RealTimeQA" "StreamingQA" "TempLAMA" arxiv` + follow-up with author names $\to$ located `2310.03214`, `2108.06314`, `2207.13332`, `2205.11388`, `2106.15110`.
4. `"time-sensitive RAG" OR "as-of-date" retrieval OR "time machine" scientific literature cutoff RAG LLM arxiv 2024 2025 2026` $\to$ located TempRAGEval/MRAG (`2412.15540`) and TG-RAG.
5. `"Deletion Isn't Enough" OR "PRE" "POST" "FILT" RAG deletion unlearning arxiv` + targeted `site:marksanderson.org` search $\to$ located *Deletion Isn't Enough: Auditing RAG for Selective Forgetting* (Tavakoli & Sanderson, SIGIR '26) and downloaded/read full author PDF (`SIGIR2026_Leila_Main__Copy_.pdf`) + `.bib`.
6. `"Cited but Unused" OR "cited but not used" RAG LLM arxiv` $\to$ located `arXiv:2611.17161`.
7. `"PoisonedRAG" Zou 2024 arxiv AND RAG corpus poisoning defense 2024 2025 2026` + follow-up on RobustRAG/TrustRAG/RAGPart/SDAG $\to$ located `2402.07867`, `2405.15556`, `2501.00879`, `2512.24268`, `2602.04711`.
8. `"Adaptive Chameleon or Stubborn Sloth" Xie 2023 AND "ClashEval" 2024 AND Longpre "Entity-Based Knowledge Conflicts"` + survey/Astute/Tug-of-War/DRAGged/RAMDocs/ConflictRAG searches $\to$ located `2305.13300`, `2404.10198`, `2109.05052`, `2403.08319`, `2402.14409`, `2410.07176`, `2506.08500`, `2504.13079`, `2605.17301`.
9. `"WARP" RAG majority OR popularity bias OR "viewpoint diversity" OR "minority view" OR "perspective-aware" RAG arxiv 2024 2025 2026` + follow-ups on evidence ratios, popularity bias, and fairness $\to$ located `2608.22859` (WARP), `2604.12138` (O-RAG), `2602.00238` (DIVERGE), `2610.06192` (Copies or Sources), `2609.16073` (The Immutable Past), `2410.07589` (No Free Lunch), `2602.09442` (Social Bias in RAG), `2611.07614` (Brand Bias).
10. `"machine unlearning" RAG deletion` $\to$ located `2410.15267` (RAG Unlearning), `2611.11010` (Lightfoot), `2606.27379` (Machine Unlearning Overused).
11. `"scientific" "time-machine" OR "temporal cutoff" OR "historical backtesting"` $\to$ located `2608.16795` (Astronomy Pilot), `2608.02985` (Temporal Leakage), `2606.05804` (MHEB), and `haykgrigo3/TimeCapsuleLLM`.

### Verification checks & traps caught by opening primary sources
- **Opened directly (40+ primary pages/PDFs/repos):** All 38 arXiv `/abs/` and `/html/` pages cited above; ACL Anthology pages/PDFs (`2026.findings-emnlp.398`, `2025.findings-emnlp.167`, `2024.findings-acl.813`, `2024.emnlp-main.486`, `2021.emnlp-main.565`); full SIGIR '26 PDF and `.bib` on `marksanderson.org`; 15 GitHub repos/LICENSE files.
- **Disambiguations & snippet-error catches:**
  1. **Two distinct `ChronoQA` benchmarks:** Chen et al. (`2508.12282`, Chinese news temporal RAG) and Zhang et al. (`2506.05939`, English narrative temporal-causal RAG)—both opened and documented.
  2. **`TimelyRAG` mislinked in search summary:** Search snippet listed `arXiv:2412.15540` for TimelyRAG, which upon opening proved to be *MRAG / TempRAGEval*. TimelyRAG was verified directly via ACL Anthology (`https://aclanthology.org/2026.findings-emnlp.398/`, Findings of EMNLP 2026) and its PDF.
  3. **`No Free Lunch` mislinked in search summary:** Initial search snippet listed `arXiv:2410.05787`, which upon opening proved to be an unrelated evolutionary optimization paper. Follow-up search and direct opening verified the real paper at `arXiv:2410.07589`.
  4. **Unverified secondary venues/files:** OpenReview (`ClashEval` NeurIPS 2024) hit a browser verification wall and NeurIPS 2023 proceedings hash for `RealTimeQA` returned 404; both papers were verified via their full arXiv HTML (`2404.10198`, `2207.13332`), with the conference venue labels explicitly marked `unverified` where absent from the arXiv record. Companion paper for `TimeCapsuleLLM` was not opened (`unverified`); only its GitHub repo and MIT `LICENSE` were verified.
