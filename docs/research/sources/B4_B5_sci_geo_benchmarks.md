# Scientific-Literature & Geoscience QA / Retrieval Benchmarks Survey (B4–B5)

**Prepared for:** `aiXiv-RAG` (~17k arXiv abstracts in `physics.geo-ph` and `physics.ao-ph`, 1995–2026; 1 abstract = 1 chunk; target: 250–300 corpus-grounded evaluation questions).  
**Survey date:** 2026-11-26.  
**Verification policy:** Every entry below was verified by opening both the paper (arXiv abstract/HTML or ACL Anthology) and the dataset card (Hugging Face API/README/viewer or GitHub README/LICENSE) without downloading dataset payloads `[sourced]`. Any item whose primary artifact could not be opened is explicitly labeled **unverified**. Every claim is tagged `[sourced]` or `[my inference]`. Repos **gated** (`🔒 GATED`) or **>500 MB** (`⚠️ >500 MB`) are explicitly flagged.

---

## 1. Scientific-Literature QA & Retrieval Benchmarks

### 1.1 Foundational & Core Scientific QA / Retrieval Benchmarks

#### 1. QASPER
- **Title:** *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers* `[sourced]`
- **Authors:** Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, Matt Gardner `[sourced]`
- **Venue / Year:** NAACL 2021 (`arXiv:2105.03011`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2105.03011 | HF: https://huggingface.co/datasets/allenai/qasper | Project: https://allenai.org/project/qasper `[sourced]`
- **Licence:** `CC BY 4.0` (HF dataset card `cc-by-4.0`) `[sourced]`
- **Size:** 5,049 questions over 1,585 NLP papers (`allenai/qasper` HF rows = 1,585 paper records, ~14.0 MB) `[sourced]`
- **Access:** Open (Hugging Face `allenai/qasper`) `[sourced]`
- **Question format:** Information-seeking QA with 4 answer types: extractive spans, abstractive free-form, yes/no, and unanswerable, plus supporting evidence spans `[sourced]`
- **Fit:** Gold-standard design for **abstract-blind question authoring** (annotators read only title+abstract to write questions) and explicit **unanswerable** tagging, though its papers are NLP-only and require full text rather than abstracts `[my inference]`.

#### 2. SciFact
- **Title:** *Fact or Fiction: Verifying Scientific Claims* `[sourced]`
- **Authors:** David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan, Hannaneh Hajishirzi `[sourced]`
- **Venue / Year:** EMNLP 2020 (`arXiv:2004.14974`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2004.14974 | GitHub: https://github.com/allenai/scifact | HF: https://huggingface.co/datasets/allenai/scifact `[sourced]`
- **Licence:** Claims & evidence annotations (`claims_*.jsonl`): `CC BY 4.0` (GitHub `LICENSE.md`); abstracts (`corpus.jsonl`, from S2ORC): `CC BY-NC 2.0` (HF card `cc-by-nc-2.0`) `[sourced]`
- **Size:** ~1,400 expert-written scientific claims paired with evidence-containing biomedical abstracts (with `SUPPORTS`, `REFUTES`, or `NEI` labels and sentence rationales) `[sourced]`
- **Access:** Open (GitHub S3 release + Hugging Face `allenai/scifact`) `[sourced]`
- **Question format:** Scientific claim verification (`SUPPORTS` / `REFUTES` / `NOT_ENOUGH_INFO`) + rationale sentence extraction over an abstract corpus `[sourced]`
- **Fit:** Closest structural match to `aiXiv-RAG`'s **one-abstract = one-chunk** retrieval + verification setup; directly inspires our **false-premise / refuted-claim** and **contested-topic** items `[my inference]`.

#### 3. SciQ
- **Title:** *Crowdsourcing Multiple Choice Science Questions* `[sourced]`
- **Authors:** Johannes Welbl, Nelson F. Liu, Matt Gardner `[sourced]`
- **Venue / Year:** W-NUT 2017 (`arXiv:1707.06209`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/1707.06209 | HF: https://huggingface.co/datasets/allenai/sciq `[sourced]`
- **Licence:** `CC BY-NC 3.0` (HF card `cc-by-nc-3.0`) `[sourced]`
- **Size:** 13,679 questions (11,679 train / 1,000 val / 1,000 test; ~4.5 MB) `[sourced]`
- **Access:** Open (Hugging Face `allenai/sciq`) `[sourced]`
- **Question format:** 4-option MCQ with an accompanying short supporting passage (`support`) `[sourced]`
- **Fit:** Too elementary/textbook-level and broad (general physics/chemistry/biology) to reuse questions directly, but useful only as a lightweight distractor-generation precedent `[my inference]`.

#### 4. SciRIFF `⚠️ >500 MB`
- **Title:** *SciRIFF: A Resource to Enhance Language Model Instruction-Following over Scientific Literature* `[sourced]`
- **Authors:** David Wadden, Kejian Shi, Jacob Morrison, Alan Li, Aakanksha Naik et al. (14 authors) `[sourced]`
- **Venue / Year:** EMNLP 2025 (`arXiv:2406.07835`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2406.07835 | HF: https://huggingface.co/datasets/allenai/SciRIFF | GitHub: https://github.com/allenai/SciRIFF `[sourced]`
- **Licence:** Dataset: `ODC-By` (HF card `odc-by`); Code: `Apache-2.0` (GitHub) `[sourced]`
- **Size:** 137K expert-written instruction-following instances across 54 tasks (9 held-out tasks in `SciRIFF-Eval`); HF repo spans 432,740 rows across context-length configs (`4096`/`8192`/`16384`), total **1,358.2 MB** `⚠️ >500 MB` `[sourced]`
- **Access:** Open (Hugging Face `allenai/SciRIFF` & GitHub) `[sourced]`
- **Question format:** Mixed (information extraction, summarization, QA, claim verification, classification) with structured outputs `[sourced]`
- **Fit:** Strong task taxonomy (5 scientific reading capabilities) and prompt-format standardization, though primarily an instruction-tuning suite (`>500 MB`) dominated by CS/biomedicine `[my inference]`.

#### 5. PeerQA
- **Title:** *PeerQA: A Scientific Question Answering Dataset from Peer Reviews* `[sourced]`
- **Authors:** Tim Baumgärtner, Ted Briscoe, Iryna Gurevych `[sourced]`
- **Venue / Year:** NAACL 2025 (`arXiv:2502.13668`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2502.13668 | HF: https://huggingface.co/datasets/UKPLab/peerqa | GitHub: https://github.com/UKPLab/peerqa `[sourced]`
- **Licence:** QA dataset: `CC BY-NC-SA 4.0` (HF card `cc-by-nc-sa-4.0`; Geoscience ESD/ESurf source papers are `CC BY 4.0`); Code: `Apache-2.0` (GitHub) `[sourced]`
- **Size:** 579 QA pairs over 208 papers (414 with evidence sentences, 336 with free-form answers, **112 unanswerable**); includes a **Geoscience subset of 8 papers / 33 QA pairs** from *Earth System Dynamics* (5 papers, 17 QAs) and *Earth Surface Dynamics* (3 papers, 16 QAs) `[sourced]`
- **Access:** Open (Hugging Face `UKPLab/peerqa` + GitHub; OpenReview ML papers fetched via script due to missing licences) `[sourced]`
- **Question format:** Evidence retrieval, **unanswerable question classification**, and free-form answer generation over full papers (avg ~12k tokens) `[sourced]`
- **Fit:** Directly valuable for **unanswerable-question design** (19.3% unanswerable) and **question decontextualization**; its 33 EGU geoscience QAs are genuine expert-reviewer questions (though full-text, not abstract-only) `[my inference]`.

#### 6. SciDQA
- **Title:** *SciDQA: A Deep Reading Comprehension Dataset over Scientific Papers* `[sourced]`
- **Authors:** Shruti Singh, Nandan Sarkar, Arman Cohan `[sourced]`
- **Venue / Year:** EMNLP 2024 (`arXiv:2411.05338`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2411.05338 | HF: https://huggingface.co/datasets/yale-nlp/SciDQA | GitHub: https://github.com/yale-nlp/SciDQA `[sourced]`
- **Licence:** `ODC-By v1.0` (HF card `odc-by`; GitHub repo licence not stated) `[sourced]`
- **Size:** 2,937 QA pairs (~2.4 MB on HF; GitHub repo ~198 MB with metadata/paper files) `[sourced]`
- **Access:** Open (Hugging Face `yale-nlp/SciDQA` & GitHub) `[sourced]`
- **Question format:** Free-form deep reading comprehension sourced from peer reviews and author responses, including multi-document bibliography reasoning `[sourced]`
- **Fit:** Good methodological reference for **decontextualizing naturally occurring expert questions** and **multi-document QA**, though source papers are full-text ML/NLP rather than geophysics/climate abstracts `[my inference]`.

#### 7. SPIQA `⚠️ >500 MB`
- **Title:** *SPIQA: A Dataset for Multimodal Question Answering on Scientific Papers* `[sourced]`
- **Authors:** Shraman Pramanick, Rama Chellappa, Subhashini Venugopalan `[sourced]`
- **Venue / Year:** NeurIPS 2024 Datasets & Benchmarks Track (`arXiv:2407.09413`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2407.09413 | HF: https://huggingface.co/datasets/google/spiqa | GitHub: https://github.com/google/spiqa `[sourced]`
- **Licence:** Dataset: `CC BY 4.0` (HF card `cc-by-4.0`); Code: `Apache-2.0` (GitHub) `[sourced]`
- **Size:** >270K multimodal questions across CS papers (train/val + 3 test splits; HF repo total **32,030.0 MB / ~32 GB** `⚠️ >500 MB`) `[sourced]`
- **Access:** Open (Hugging Face `google/spiqa` & GitHub) `[sourced]`
- **Question format:** Multimodal free-form QA over interleaved figures, charts, tables, and paper text `[sourced]`
- **Fit:** Low direct fit (`aiXiv-RAG` is text-only abstracts, CS-only, ~32 GB), though its **L3Score** (LLM-based equivalence metric) and CoT-with-retrieval evaluation are useful metric references `[my inference]`.

#### 8. LitSearch `⚠️ >500 MB`
- **Title:** *LitSearch: A Retrieval Benchmark for Scientific Literature Search* `[sourced]`
- **Authors:** Anirudh Ajith, Mengzhou Xia, Alexis Chevalier, Tanya Goyal, Danqi Chen, Tianyu Gao `[sourced]`
- **Venue / Year:** EMNLP 2024 (`arXiv:2407.18940`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2407.18940 | HF: https://huggingface.co/datasets/princeton-nlp/LitSearch | GitHub: https://github.com/princeton-nlp/LitSearch `[sourced]`
- **Licence:** Code: `MIT` (GitHub); HF dataset card licence: **not stated** `[sourced]`
- **Size:** 597 literature-search queries over a 64,183-paper corpus (`corpus_clean` + `corpus_s2orc` = **2,722.5 MB** `⚠️ >500 MB`; `query` config alone is tiny) `[sourced]`
- **Access:** Open (Hugging Face `princeton-nlp/LitSearch` & GitHub) `[sourced]`
- **Question format:** Literature-search retrieval queries with gold paper IDs, specificity, and quality tags (no answer text) `[sourced]`
- **Fit:** High design value for `aiXiv-RAG`: shows how to build **gold-doc-ID queries** by generating queries from inline citation contexts + author-written queries and tagging query specificity `[my inference]`.

#### 9. DORIS-MAE
- **Title:** *DORIS-MAE: Scientific Document Retrieval using Multi-level Aspect-based Queries* `[sourced]`
- **Authors:** Jianyou (Andre) Wang, Kaicheng Wang, Xiaoyue Wang, Prudhviraj Naidu, Leon Bergen, Ramamohan Paturi `[sourced]`
- **Venue / Year:** NeurIPS 2023 Datasets & Benchmarks Track (`arXiv:2310.04678`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2310.04678 | GitHub: https://github.com/Real-Doris-Mae/Doris-Mae-Dataset | Zenodo DOI: https://doi.org/10.5281/zenodo.8299749 `[sourced]`
- **Licence:** Code: `MIT`; Dataset: `CC BY-NC` (GitHub README; Zenodo API returned HTTP 403 so exact Zenodo file size/version string is **unverified**) `[sourced]`
- **Size:** 100 human-authored complex CS queries (50 primary in v1 README; 100 in v3 paper), each paired with 100 candidate arXiv abstracts and graded aspect-level relevance annotations, expandable to >4,000 sub-query test cases `[sourced]`
- **Access:** Open (Zenodo + GitHub; also mirrored in MTEB/BIRCO on HF) `[sourced]`
- **Question format:** Complex multi-aspect document retrieval over arXiv abstracts (graded relevance ranking, NDCG/Recall) `[sourced]`
- **Fit:** Directly relevant **arXiv-abstract retrieval** blueprint: its **aspect decomposition** (breaking a complex query into sub-aspects to score partial vs. full abstract support) and **Anno-GPT** validation protocol translate cleanly to `aiXiv-RAG` `[my inference]`.

#### 10. ScholarQABench / OpenScholar
- **Title:** *OpenScholar: Synthesizing Scientific Literature with Retrieval-augmented LMs* `[sourced]`
- **Authors:** Akari Asai, Jacqueline He, Rulin Shao, Weijia Shi, Amanpreet Singh et al. (25 authors) `[sourced]`
- **Venue / Year:** arXiv Nov 2024 (`arXiv:2411.14199`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2411.14199 | Benchmark GitHub: https://github.com/AkariAsai/ScholarQABench | System GitHub: https://github.com/AkariAsai/OpenScholar | HF Org: https://huggingface.co/OpenSciLM `[sourced]`
- **Licence:** Benchmark (`AkariAsai/ScholarQABench`): `MIT`; OpenScholar code: `Apache-2.0` (`OpenSciLM/OpenScholar-DataStore-V2/V3` datastore is multi-GB `⚠️ >500 MB` — datastore card itself not opened, **unverified** size) `[sourced]`
- **Size:** 2,967 new expert-written multi-paper queries (`ScholarQA-CS`: 100, `ScholarQA-Bio`: 1,451, `ScholarQA-Neuro`: 1,308, `ScholarQA-Multi` [CS, Physics, Biomedicine]: 108) with 208 long-form answers + 3 adopted single-paper tasks (`SciFact`: 208, `PubMedQA`: 843, `QASA`: 1,375) `[sourced]`
- **Access:** Open (GitHub `AkariAsai/ScholarQABench`, ~25.6 MB) `[sourced]`
- **Question format:** Multi-paper long-form synthesis QA with **human-annotated rubrics** + closed-form verification/yes-no `[sourced]`
- **Fit:** Top reference for **citation-precision/recall** and **rubric-based correctness** evaluation of multi-paper RAG answers; `ScholarQA-Multi` includes Physics queries, though mostly CS/bio `[my inference]`.

#### 11. LitQA2 (LAB-Bench / PaperQA2)
- **Title:** *LAB-Bench: Measuring Capabilities of Language Models for Biology Research* (`arXiv:2407.10362`) & *Language agents achieve superhuman synthesis of scientific knowledge* (`arXiv:2409.13740`, PaperQA2) `[sourced]`
- **Authors:** Jon M. Laurent et al. (9 authors, LAB-Bench); Michael D. Skarlinski, Sam Cox, Jon M. Laurent et al. (9 authors, PaperQA2) `[sourced]`
- **Venue / Year:** NeurIPS 2024 D&B submission / arXiv Jul & Sep 2024 `[sourced]`
- **URL / DOI:** LAB-Bench: https://arxiv.org/abs/2407.10362 | PaperQA2: https://arxiv.org/abs/2409.13740 | HF: https://huggingface.co/datasets/futurehouse/lab-bench | GitHub: https://github.com/Future-House/LAB-Bench & https://github.com/Future-House/paper-qa `[sourced]`
- **Licence:** LAB-Bench dataset: `CC BY-SA 4.0` (HF & GitHub); PaperQA2 code: `Apache-2.0` `[sourced]`
- **Size:** LAB-Bench total: 2,457 MCQs across 8 subtasks (`LitQA2`: **248 total**, of which **199 are public** on HF `futurehouse/lab-bench`; full HF repo = 1,967 public rows, 318.7 MB) `[sourced]`
- **Access:** Open public split on HF/GitHub (private held-out split retained by FutureHouse) `[sourced]`
- **Question format:** Multiple-choice QA requiring retrieval of specific empirical facts from recent papers, **with an explicit abstention ("Insufficient information") option** + precision vs. coverage scoring; PaperQA2 also evaluates **contradiction detection** (2.34 ± 1.99 contradictions/paper, 70% expert-validated) `[sourced]`
- **Fit:** Gold-standard design for **precision-vs-coverage abstention scoring** and **parametric-control resistance** (questions require specific paper findings models cannot guess from pretraining) — biology domain only, so borrow design, not items `[my inference]`.

#### 12. TREC-COVID
- **Title:** *TREC-COVID: Constructing a Pandemic Information Retrieval Test Collection* `[sourced]`
- **Authors:** Ellen Voorhees, Tasmeer Alam, Steven Bedrick, Dina Demner-Fushman, William R. Hersh, Kyle Lo et al. (9 authors) `[sourced]`
- **Venue / Year:** ACM SIGIR Forum, June 2020 (`arXiv:2005.04474`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2005.04474 | BEIR HF mirror: https://huggingface.co/datasets/BeIR/trec-covid `[sourced]`
- **Licence:** BEIR HF card states `CC BY-SA 4.0` (underlying CORD-19 corpus uses per-paper open-access licences; NIST TREC-COVID site itself not opened — **unverified** original NIST licence terms) `[sourced]`
- **Size:** 50 evolving biomedical search topics over 171,332 CORD-19 abstracts/articles (~105.5 MB on `BeIR/trec-covid`) `[sourced]`
- **Access:** Open (Hugging Face `BeIR/trec-covid`) `[sourced]`
- **Question format:** Ad-hoc scientific document retrieval (graded relevance qrels: 0/1/2) `[sourced]`
- **Fit:** Classic precedent for **evolving / temporal scientific corpora** (built across 5 temporal rounds as new literature accumulated), mirroring `aiXiv-RAG`'s `upto_YYYY` temporal snapshots `[my inference]`.

---

### 1.2 arXiv-Based & Synthetic Scientific QA Datasets

#### 13. ArxivQA (Multimodal ArXiv) `⚠️ >500 MB`
- **Title:** *Multimodal ArXiv: A Dataset for Improving Scientific Comprehension of Large Vision-Language Models* `[sourced]`
- **Authors:** Lei Li, Yuqi Wang, Runxin Xu, Peiyi Wang, Xiachong Feng et al. (7 authors) `[sourced]`
- **Venue / Year:** ACL 2024 (`arXiv:2403.00231`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2403.00231 | HF: https://huggingface.co/datasets/MMInstruction/ArxivQA `[sourced]`
- **Licence:** `CC BY-SA 4.0` (plus OpenAI ToU notice on HF card because generated by GPT-4V) `[sourced]`
- **Size:** 100,000 VQA MCQs (with rationales) drawn from 572K arXiv papers (`ArXivCap`); HF repo total **7,645.3 MB (~7.6 GB)** `⚠️ >500 MB` `[sourced]`
- **Access:** Open (Hugging Face `MMInstruction/ArxivQA`) `[sourced]`
- **Question format:** 4-option visual MCQ + rationale over arXiv paper figures `[sourced]`
- **Fit:** Low fit for text-only abstracts (vision-dependent and >7 GB), though it confirms arXiv physics categories have rich figure-based reasoning if `aiXiv-RAG` ever expands multimodally `[my inference]`.

#### 14. arXiv-QA (`taesiri/arxiv_qa`)
- **Title:** *ArXiv QA: Automated Question Answering with ArXiv Papers* (community HF/GitHub dataset; no formal peer-reviewed paper linked) `[sourced]`
- **Authors:** Mohammad Reza Taesiri (`taesiri`) `[sourced]`
- **Venue / Year:** Community release, 2023–2024 `[sourced]`
- **URL / DOI:** HF: https://huggingface.co/datasets/taesiri/arxiv_qa | GitHub: https://github.com/taesiri/ArXivQA `[sourced]`
- **Licence:** `CC BY 4.0` (HF card `cc-by-4.0`) `[sourced]`
- **Size:** 210,580 LLM-generated `(paper_id, model, question, answer)` pairs (~168.2 MB on HF) `[sourced]`
- **Access:** Open (Hugging Face `taesiri/arxiv_qa` & GitHub) `[sourced]`
- **Question format:** Free-form single-paper QA keyed by `paper_id` `[sourced]`
- **Fit:** Useful only as a cautionary example of uncurated LLM-generated arXiv QA (heavily CS/ML-skewed, no expert validation, no abstention/multi-hop design) `[my inference]`.

#### 15. SciQAG (SciQAG-24D)
- **Title:** *SciQAG: A Framework for Auto-Generated Science Question Answering Dataset with Fine-grained Evaluation* `[sourced]`
- **Authors:** Yuwei Wan, Yixuan Liu, Aswathy Ajith, Clara Grazian, Bram Hoex et al. (9 authors) `[sourced]`
- **Venue / Year:** arXiv May 2024 (`arXiv:2405.09939`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2405.09939 | GitHub: https://github.com/MasterAI-EAM/SciQAG `[sourced]`
- **Licence:** **Not stated** on GitHub repo (no LICENSE file; paper under arXiv non-exclusive licence) `[sourced]`
- **Size:** 188,042 open-ended QA pairs from 22,743 Web of Science papers (Elsevier, Springer Nature, RSC — **not** arXiv) across 24 WoS categories (exclusively Chemistry, Physics [incl. Fluids & Plasmas], Materials Science, and Energy & Fuels — **zero geoscience/climate categories**) `[sourced]`
- **Access:** Open (GitHub `MasterAI-EAM/SciQAG`) `[sourced]`
- **Question format:** Open-ended research-level QA evaluated via **RACAR** (Relevance, Accuracy, Completeness, Atomicity, Readability) LLM judge `[sourced]`
- **Fit:** Zero geoscience overlap and non-arXiv source papers, but its **5-dimension RACAR rubric** and generator+evaluator synthetic pipeline are useful ideas for drafting candidate questions `[my inference]`.

#### 16. SciInstruct (SciGLM)
- **Title:** *SciInstruct: a Self-Reflective Instruction Annotated Dataset for Training Scientific Language Models* `[sourced]`
- **Authors:** Dan Zhang, Ziniu Hu, Sining Zhoubian, Zhengxiao Du, Kaiyu Yang et al. (9 authors) `[sourced]`
- **Venue / Year:** NeurIPS 2024 Datasets & Benchmarks Track (`arXiv:2401.07950`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2401.07950 | GitHub: https://github.com/THUDM/SciGLM | HF: https://huggingface.co/datasets/zd21/SciInstruct `[sourced]`
- **Licence:** `CC BY 4.0` on HF `zd21/SciInstruct` (GitHub repo licence not stated) `[sourced]`
- **Size:** 254,051 college-level instructions in GitHub README (Math 89,934; Physics & Chemistry 123,869; Lean proofs 40,248); HF `zd21/SciInstruct` hosts 91,750 rows (132.9 MB) `[sourced]`
- **Access:** Open (HF `zd21/SciInstruct`, Google Drive, Tsinghua Cloud) `[sourced]`
- **Question format:** Step-by-step scientific problem-solving / reasoning (numerical & symbolic) `[sourced]`
- **Fit:** Poor fit for literature RAG (textbook/exam calculation problems, not paper-grounded), useful only if borrowing numerical-derivation grading ideas `[my inference]`.

---

### 1.3 Newer 2025–2026 Scientific QA & RAG Benchmarks

#### 17. ResearchQA (Li et al.)
- **Title:** *ResearchQA: Evaluating Scholarly Question Answering at Scale Across 75 Fields with Survey-Mined Questions and Rubrics* `[sourced]`
- **Authors:** Yifei Li S., Allen Chang, Chaitanya Malaviya, Mark Yatskar `[sourced]`
- **Venue / Year:** arXiv Aug 2025 (`arXiv:2509.00496`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2509.00496 | HF: https://huggingface.co/datasets/realliyifei/ResearchQA | GitHub: https://github.com/realliyifei/ResearchQA `[sourced]`
- **Licence:** `MIT` (HF card `mit`; GitHub licence not stated) `[sourced]`
- **Size:** 21,414 queries (`full`; `test`: 3,750, `test_mini`: 776, `valid`: 703; ~83.6 MB) and 160K query-specific rubric items mined from academic survey articles across 75 fields — including **1,400 `Earth Sciences` queries** (`Sustainable Energy`: 466, `Hydrology & Water Resources`: 400, `Geology`: 358, `Geochemistry & Mineralogy`: 107, `Atmospheric Sciences`: 69) plus `Marine Sciences & Fisheries` (188), `Ocean & Marine Engineering` (88), and `Physics` (71) `[sourced]`
- **Access:** Open (Hugging Face `realliyifei/ResearchQA` & GitHub) `[sourced]`
- **Question format:** Long-form scholarly QA evaluated via fine-grained **survey-mined rubrics** (`citation_metadata`, explanations, limitations, comparisons) `[sourced]`
- **Fit:** **Very high design fit** — shows how to mine PhD-level research questions and structured rubrics (citations, limitations, comparisons) from survey papers, AND contains genuine Earth/Atmospheric/Marine queries we can inspect for style `[my inference]`.

#### 18. DeepScholar-Bench
- **Title:** *DeepScholar-Bench: A Live Benchmark and Automated Evaluation for Generative Research Synthesis* `[sourced]`
- **Authors:** Liana Patel, Negar Arabzadeh, Harshit Gupta, Ankita Sundar, Ion Stoica et al. (7 authors) `[sourced]`
- **Venue / Year:** arXiv Aug 2025 (`arXiv:2508.20033`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2508.20033 | HF: https://huggingface.co/datasets/deepscholar-bench/DeepScholarBench | GitHub: https://github.com/guestrin-lab/deepscholar-bench `[sourced]`
- **Licence:** `MIT` (HF card & GitHub badge) `[sourced]`
- **Size:** 63 recent arXiv papers (`papers`), 1,630 `citations`, 1,118 `important_citations` (2,811 total rows across configs, 20.5 MB) — live-updating arXiv pipeline `[sourced]`
- **Access:** Open (Hugging Face `deepscholar-bench/DeepScholarBench` & GitHub) `[sourced]`
- **Question format:** Long-form generative related-work synthesis over live arXiv papers, evaluated across 3 dimensions: knowledge synthesis, retrieval quality (important-citation recall), and verifiability `[sourced]`
- **Fit:** Excellent **arXiv-native evaluation pattern** (separating retrieval quality, important-citation coverage, and claim verifiability), though oriented toward full related-work sections rather than short RAG QA `[my inference]`.

#### 19. SciArena (and SciArena-Eval)
- **Title:** *SciArena: An Open Evaluation Platform for Non-Verifiable Scientific Literature-Grounded Tasks* `[sourced]`
- **Authors:** Yilun Zhao, Kaiyan Zhang, Tiansheng Hu, Sihong Wu, Ronan Le Bras et al. (18 authors) `[sourced]`
- **Venue / Year:** NeurIPS 2025 Datasets & Benchmarks Track (Spotlight) (`arXiv:2507.01001`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2507.01001 | HF: https://huggingface.co/datasets/yale-nlp/SciArena | GitHub: https://github.com/yale-nlp/SciArena `[sourced]`
- **Licence:** `MIT` (HF card `mit`; GitHub licence not stated) `[sourced]`
- **Size:** >20,000 pairwise human researcher votes across 47 models (`yale-nlp/SciArena`: 13,204 rows, 424.0 MB) + `SciArena-Eval` meta-evaluation benchmark for LLM judges `[sourced]`
- **Access:** Open (Hugging Face `yale-nlp/SciArena` & GitHub) `[sourced]`
- **Question format:** Open-ended literature-grounded long-form QA with pairwise human preference votes `[sourced]`
- **Fit:** Useful mainly as a **judge meta-evaluation** reference (`SciArena-Eval` shows where LLM-as-a-judge disagrees with researchers on literature-grounded answers), aligning with `aiXiv-RAG`'s `judge --score-labels` human calibration workflow `[my inference]`.

#### 20. LIT-RAGBench
- **Title:** *LIT-RAGBench: Benchmarking Generator Capabilities of Large Language Models in Retrieval-Augmented Generation* `[sourced]`
- **Authors:** Koki Itai, Shunichi Hasegawa, Yuta Yamamoto, Gouki Minegishi, Masaki Otsuki `[sourced]`
- **Venue / Year:** LREC 2026 (`arXiv:2603.06198`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2603.06198 | HF: https://huggingface.co/datasets/neoai-inc/LIT-RAGBench | GitHub: https://github.com/Koki-Itai/LIT-RAGBench `[sourced]`
- **Licence:** `CC BY-SA 4.0` (HF card `cc-by-sa-4.0`; GitHub licence not stated) `[sourced]`
- **Size:** 114 human-constructed questions (Japanese + curated English version; 7.6 MB) `[sourced]`
- **Access:** Open (Hugging Face `neoai-inc/LIT-RAGBench` & GitHub) `[sourced]`
- **Question format:** Free-form RAG generator QA across 5 diagnostic categories (**Logic, Integration, Table, Reasoning, Abstention**) paired with `positive_chunk_list` and `negative_chunk_list`, using **fictional entities** to eliminate parametric memorization `[sourced]`
- **Fit:** **High methodological fit** for `aiXiv-RAG`'s **parametric-control**, **multi-hop integration**, and **abstention** slices; shows how to isolate generator faithfulness from retriever errors `[my inference]`.

#### 21. LitTraceQA
- **Title:** *LitTraceQA: A Benchmark for Multi-Stage Grounding and Verification in Scientific Question Answering* `[sourced]`
- **Authors:** Xuye Liu, Yimu Wang, Peng Shi, Bo Xue, Xiangrui Ke et al. (10 authors) `[sourced]`
- **Venue / Year:** arXiv Aug 2026 (`arXiv:2608.07370`, Work in Progress / shared task) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2608.07370 | HF: https://huggingface.co/datasets/LitTraceQA/LitTraceQA `[sourced]`
- **Licence:** `CC BY-NC 4.0` (HF card `cc-by-nc-4.0`) `[sourced]`
- **Size:** Public validation gold: 55 examples (26 single-paper + 29 multi-paper); public input-only test splits: 71 (`test`) + 4,901 (`test_extra`), total 5,082 rows (50.6 MB) over 4,859 unique gold papers (hidden gold labels scored via leaderboard) `[sourced]`
- **Access:** Open (Hugging Face `LitTraceQA/LitTraceQA`; test gold labels hidden organizer-side) `[sourced]`
- **Question format:** Multi-stage QA requiring 3 linked outputs: (1) canonical `gold_papers` IDs, (2) concrete evidence locations (text spans, tables, figures, equations, citations), and (3) answers (free-form, MCQ, or table) `[sourced]`
- **Fit:** Strongest 2026 blueprint for **separately evaluating paper retrieval, evidence grounding, and answer accuracy** in single-paper vs. multi-paper scientific QA `[my inference]`.

---

## 2. Geoscience & Earth-Science Benchmarks

### 2.1 Overlap Summary Table (`physics.geo-ph` vs `physics.ao-ph`)

| Benchmark | Solid-Earth (`physics.geo-ph`) | Atmos / Ocean (`physics.ao-ph`) | Est. Usable Items (fit to our corpus) | Licence | Grounded in Papers? |
|---|---|---|---|---|---|
| **GeoBench (K2)** (`daven3/geobench`) | High (geology/crust/mantle/faults in NPEE + AP) `[sourced]` | Moderate (AP EnvSci/Geography: atmosphere/climate/oceans) `[my inference]` | ~400–700 of 2,517 (textbook/exam recall; no paper IDs) `[my inference]` | `Apache-2.0` `[sourced]` | No (NPEE & AP exams) `[sourced]` |
| **EarthSE** (`Earth-Iron/Silver/Gold`) | High: **378** `Solid Earth Geophysics` + **649** `Geology` + 49 `Lithosphere` dialogues `[sourced]` | Very High: **1,687** `Atmospheric Sciences` + **664** `Oceanography` + **13** `Climatology` + **216** `Polar` + 203 dialogues `[sourced]` | **~2,200–2,800** of 5,433 (best topic match, but no paper IDs released) `[my inference]` | `MIT` `[sourced]` | Derived from 103k papers, **but no paper IDs in HF release** `[sourced]` |
| **ClimaQA** (`Gold` + `Silver`) | None (0%; purely physical climate/atmospheric textbooks) `[sourced]` | Very High (aerosols, clouds, atmospheric dynamics, radiation, climate models) `[sourced]` | ~400–550 Gold / ~2,000+ Silver (topic fit only; textbook-grounded, not papers) `[my inference]` | `Apache-2.0` `[sourced]` | No (18 graduate textbooks, 5 held out) `[sourced]` |
| **FormationEval** (`v0.1` + `diskos` + `spe`) | Moderate–Low (petrophysics, seismic interpretation, rock physics; mostly oil/gas engineering) `[sourced]` | None (0%) `[sourced]` | ~50–100 of 505 core (Geophysics/rock physics subset only) `[my inference]` | `CC BY 4.0` (GH `LICENSE`) `[sourced]` | No (2 textbooks + TU Delft OCW) `[sourced]` |
| **UnivEARTH** | Low (mostly surface EO: land cover, fire, water, snow, air pollution, temperature) `[sourced]` | Moderate (clouds/fog, precipitation, air pollution, temperature, snow/ice, climate) `[sourced]` | ~40–60 of 140 HF / ~120–180 of 408 v3 (requires satellite GEE coding, not text RAG) `[my inference]` | `MIT` (HF) / `CC BY-NC-ND 4.0` (arXiv v3) `[sourced]` | No (NASA Earth Observatory articles + GEE satellite data) `[sourced]` |
| **GeoGPT-RAG (`GeoRAG-QA` & `GeoGPT-QA`)** | Moderate–High (broad open-access Earth-science journals incl. geophysics/geology) `[my inference]` | Moderate–High (broad Earth/env journals incl. air quality, climate, ocean) `[sourced]` | ~250–400 of 938 `GeoRAG-QA`; ~8k–12k of 41,432 `GeoGPT-QA` `[my inference]` | `GeoRAG-QA`: `CC BY-NC 4.0`; `GeoGPT-QA`: `CC BY 4.0`; Code: `Apache-2.0` `[sourced]` | **Yes** (`GeoGPT-QA` includes **DOIs** from OA titles+abstracts; `GeoRAG-QA` includes text contexts without DOIs) `[sourced]` |
| **OceanGPT / OceanBench** (`zjunlp/OceanBench`) | Low (minor marine geology/seafloor) `[my inference]` | High (oceanography, waves, currents, marine dynamics — mixed with marine bio & ocean engineering) `[sourced]` | ~1,000–2,000 of 10,344 (physical oceanography QA/Analysis/Reasoning subset; synthetic) `[my inference]` | `MIT` `[sourced]` | No (multi-agent `DoInstruct` synthetic instructions) `[sourced]` |
| **Climate-FEVER** | None (0%) `[sourced]` | High (climate change, warming, sea ice, greenhouse physics, plus policy/media claims) `[sourced]` | ~400–600 of 1,535 (physical climate claims only; Wikipedia evidence) `[my inference]` | `unknown` / not stated (`tdiggelm`); `CC BY-SA 4.0` (`mteb/v2`) `[sourced]` | No (web claims + Wikipedia sentences) `[sourced]` |
| **ClimateQ&A (Ekimetrics)** | None (0%) `[sourced]` | High (IPCC/IPBES physical climate & impacts, plus public policy/personal queries) `[sourced]` | ~600–1,000 of 3,426 questions (query prompts only; no gold answers/doc IDs) `[my inference]` | Questions: `Apache-2.0`; IPCC chunks: `CC BY-NC-SA 4.0` `[sourced]` | Grounded in **IPCC/IPBES reports** (not papers) `[sourced]` |
| **GeoGalactica** (eval) | High (uses K2's `GeoBench` + non-public human geoscience eval) `[sourced]` | Moderate (same as `GeoBench`) `[my inference]` | 0 new public items (reuses `GeoBench`; human eval unreleased) `[sourced]` | Not stated (checkpoints require verification 🔒) `[sourced]` | No standalone public benchmark `[sourced]` |
| **ClimateGPT eval sets** (`eci-io/climate-evaluation` `⚠️ >500 MB`) | None (0%) `[sourced]` | Moderate (ClimaText, ClimateStance, ClimateEng, Climate-FEVER, CDP-QA, Pira 2.0, Exeter Misinfo — heavily policy/corporate/social) `[sourced]` | ~400–700 (Climate-FEVER + Pira 2.0 scientific abstracts) `[my inference]` | Not stated on HF card (`MBZUAI Clima500`: `CC BY-NC-SA 4.0` 🔒 `⚠️ >500 MB`) `[sourced]` | Partial (`Pira 2.0` uses scientific abstracts + UN reports; rest social/corporate/Wiki) `[sourced]` |
| **SeisBench** (not QA!) | Very High (seismology waveforms — **not** text QA) `[sourced]` | None (0%) `[sourced]` | **0** QA items (seismic waveform ML toolbox) `[sourced]` | `GPL-3.0` `[sourced]` | N/A (seismic waveform datasets) `[sourced]` |
| **MSEarth** (`MCQ` + `Open_Ended`) `⚠️ >500 MB` | High (Lithosphere / Geology / Geophysics across 5 Earth spheres) `[sourced]` | Very High (Atmosphere, Hydrosphere, Cryosphere) `[sourced]` | ~1,500–2,200 of 4,195 VQA items (topic fit; **image-dependent**) `[my inference]` | Paper: `CC BY 4.0`; HF dataset card: **not stated** `[sourced]` | **Yes** (open-access Earth-science papers; includes `title` + `caption`) `[sourced]` |
| **CPIQA** `⚠️ >500 MB` | None (0%) `[sourced]` | Very High (4,551 peer-reviewed climate science papers, e.g. *Int. J. Climatology*) `[sourced]` | ~15k–25k text/non-figure/numeric QAs of 54,612 (topic fit; **41.6 GB** multimodal) `[my inference]` | `CC BY 4.0` `[sourced]` | **Yes** (keyed by **paper DOI**, e.g. `10.1002/joc.6548`) `[sourced]` |
| **Climate-Eval** `⚠️ >500 MB` | None (0%) `[sourced]` | Moderate (25 tasks from 13 climate NLP datasets; heavily news, stance, policy, disclosure) `[sourced]` | ~300–500 test items (QA & scientific claim subsets only) `[my inference]` | Not stated on HF/GH `[sourced]` | Mostly No (news, tweets, disclosures, Wiki) `[sourced]` |
| **ClimaBench (2023)** `⚠️ >500 MB` | None (0%) `[sourced]` | Low–Moderate (mostly corporate CDP disclosures, insurance, stance, tweets + Climate-FEVER) `[sourced]` | ~400–600 (Climate-FEVER subset only; CDP is corporate) `[my inference]` | Not stated on HF/GH `[sourced]` | No (CDP disclosures, tweets, Wikipedia) `[sourced]` |
| **GeoBenchLLM (2026)** | Very Low (GIS/spatial QA, coordinates, GeoQuery, MS-MARCO place, GeoSQA) `[sourced]` | Very Low (minor geography/climate in GeoSQA) `[my inference]` | <50 (geospatial/GIS geography, **not** geophysics/atmos physics) `[my inference]` | Not stated on GH `[sourced]` | No (GIS/geospatial QA datasets) `[sourced]` |
| **NASA-EO-Bench (2026)** | Low–Moderate (Earth observation datasets incl. geodesy/gravity/surface) `[my inference]` | High (atmosphere, ocean, cryosphere satellite datasets in NASA CMR) `[my inference]` | ~8k–12k retrieval queries (dataset discovery, **not** paper QA) `[my inference]` | `CC BY 4.0` `[sourced]` | Derived from **citation relationships in peer-reviewed NASA papers** → CMR dataset IDs `[sourced]` |

---

### 2.2 Detailed Source Cards (Geoscience & Earth-Science Benchmarks)

#### 1. GeoBench (from K2, Deng et al.)
- **Title:** *K2: A Foundation Language Model for Geoscience Knowledge Understanding and Utilization* `[sourced]`
- **Authors:** Cheng Deng, Tianhang Zhang, Zhongmou He, Yi Xu, Qiyuan Chen et al. (12 authors) `[sourced]`
- **Venue / Year:** WSDM 2024 (`arXiv:2306.05064`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2306.05064 | HF: https://huggingface.co/datasets/daven3/geobench | GitHub: https://github.com/davendw49/k2 `[sourced]`
- **Licence:** `Apache-2.0` (HF card & GitHub) `[sourced]`
- **Size:** ~2,517 items (182/183 NPEE MCQs + 1,395 AP Test MCQs in Geology/Geography/EnvSci = 1,578 objective; 939 NPEE subjective = 150 fill-in-the-blank + 454 word-explanation + 335 essay, 50 human-evaluated; 4.0 MB) `[sourced]`
- **Access:** Open (Hugging Face `daven3/geobench` & GitHub) `[sourced]`
- **Question format:** MCQ + fill-in-the-blank + term explanation + essay `[sourced]`
- **Overlap & provenance:** Strong solid-earth geology/geophysics recall (e.g., Moho, faults) and moderate AP atmospheric/environmental overlap; **not grounded in specific papers** and **no items from arXiv** (crawled from NPEE & US AP exams) `[sourced]`. *(Disambiguation: distinct from Lacoste et al. `GEO-Bench` / AI Alliance `GEO-Bench-2`, which are remote-sensing vision benchmarks [unverified full cards].)*
- **Fit:** Good sanity check for basic geoscience vocabulary (and **parametric-control** questions LLMs already know), but too textbook/exam-style for literature RAG `[my inference]`.

#### 2. EarthSE
- **Title:** *EarthSE: A Benchmark for Evaluating Earth Scientific Exploration Capability of LLMs* `[sourced]`
- **Authors:** Wanghan Xu, Xiangyu Zhao, Yuhao Zhou, Xiaoyu Yue, Ben Fei et al. (8 authors) `[sourced]`
- **Venue / Year:** ICLR 2026 (`arXiv:2505.17139`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2505.17139 | HF: https://huggingface.co/ai-earth (`Earth-Iron`, `Earth-Silver`, `Earth-Gold`) | GitHub: https://github.com/black-yt/EarthSE `[sourced]`
- **Licence:** `MIT` (all three HF dataset cards `mit`) `[sourced]`
- **Size:** **5,433 items total** (~4.3 MB combined): `Earth-Iron` (4,133: 2,000 free-form, 818 MCQ, 769 fill-in-the-blank, 546 true/false), `Earth-Silver` (1,000: 250 each), `Earth-Gold` (300 multi-turn open-ended dialogues) `[sourced]`
- **Access:** Open (Hugging Face `ai-earth/Earth-Iron`, `Earth-Silver`, `Earth-Gold` & GitHub) `[sourced]`
- **Question format:** Free-form, MCQ, fill-in-the-blank, true/false, and 2-turn scientific exploration dialogues (methodology induction, limitation analysis, concept proposal) scored by **Scientific Exploration Score (SES)** `[sourced]`
- **Overlap & provenance:** Exact HF viewer counts across Iron+Silver: **Solid Earth Geophysics = 378**, **Geology = 649**, **Atmospheric Sciences = 1,687**, **Oceanography = 664**, **Climatology = 13**, **Polar Science(s) = 216** (plus 49 Lithosphere / 68 Atmosphere / 67 Hydrosphere / 68 Cryosphere dialogues in Earth-Gold) `[sourced]`. Constructed from 103,108 Earth-science journal PDFs (10,535 high-impact, 1,120 high-citation) — **not arXiv**, and the released HF schema (`idx, question, reasoning_chain, answer, task, sphere, subject, sub_discipline`) **omits source paper IDs** `[sourced]`.
- **Fit:** **Best overall geoscience topic match** to `aiXiv-RAG` (`~2,200–2,800` aligned items) and top inspiration for task diversity (11 task categories) and **Earth-Gold** limitation/methodology reasoning, though it cannot supply gold arXiv doc IDs `[my inference]`.

#### 3. ClimaQA
- **Title:** *ClimaQA: An Automated Evaluation Framework for Climate Question Answering Models* `[sourced]`
- **Authors:** Veeramakali Vignesh Manivannan, Yasaman Jafari, Srikar Eranky, Spencer Ho, Rose Yu, Duncan Watson-Parris, Yian Ma, Leon Bergen, Taylor Berg-Kirkpatrick `[sourced]`
- **Venue / Year:** ICLR 2025 (`arXiv:2410.16701`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2410.16701 | HF: https://huggingface.co/datasets/Rose-STL-Lab/ClimaQA | GitHub: https://github.com/Rose-STL-Lab/genie-climaqa `[sourced]`
- **Licence:** `Apache-2.0` (HF card & GitHub; paper `CC BY 4.0`) `[sourced]`
- **Size:** 3,633 rows on HF (1.2 MB): `ClimaQA-Gold` (292 MCQ, 160 cloze, 181 free-form = 633 rows; paper Table 2 reports 566 post-validation: 245 MCQ, 161 FFQ, 160 cloze) and `ClimaQA-Silver` (1,000 each = 3,000 synthetic) `[sourced]`
- **Access:** Open (Hugging Face `Rose-STL-Lab/ClimaQA` & GitHub) `[sourced]`
- **Question format:** MCQ, Cloze, and Free-form QA stratified into **Base**, **Reasoning**, and **Hypothetical** complexity tiers `[sourced]`
- **Overlap & provenance:** **Zero** solid-earth overlap; **very high** `physics.ao-ph` overlap (derived from 18 graduate climate/atmospheric physics textbooks — e.g., Wallace & Hobbs, Hartmann, Pierrehumbert, Seinfeld & Pandis, Carslaw — with 5 held out for benchmarking) `[sourced]`. **Not grounded in papers** and **no arXiv items** `[sourced]`.
- **Fit:** Great template for **complexity tiering (Base / Reasoning / Hypothetical)** and **LLM factual-entailment scoring** on atmospheric physics, though textbook-derived rather than corpus-grounded `[my inference]`.

#### 4. FormationEval
- **Title:** *FormationEval, an open multiple-choice benchmark for petroleum geoscience* `[sourced]`
- **Authors:** Almaz Ermilov `[sourced]`
- **Venue / Year:** arXiv Jan 2026 (`arXiv:2601.02158`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2601.02158 | HF: https://huggingface.co/datasets/AlmazErmilov/FormationEval | GitHub: https://github.com/AlmazErmilov/FormationEval-an-Open-Benchmark-for-Oil-Gas-Geoscience-MCQ-Evaluation `[sourced]`
- **Licence:** `CC BY 4.0` (GitHub `LICENSE` file; HF card says `other`) `[sourced]`
- **Size:** 505 core MCQs (`default`, v0.1) + `diskos_qa` (1,027) + `spe_mcq` (100) = 1,632 total rows across 3 HF configs (22.0 MB) `[sourced]`
- **Access:** Open (Hugging Face `AlmazErmilov/FormationEval` & GitHub) `[sourced]`
- **Question format:** 4-choice MCQ with rationales, difficulty (`easy`/`medium`/`hard`), and source-traceability metadata (`concept_based` derivation avoiding verbatim text copying) `[sourced]`
- **Overlap & provenance:** Moderate–low solid-earth overlap (only the **Geophysics** [seismic interpretation, rock physics] and parts of Petrophysics/Geology of its 7 petroleum/subsurface domains; **0%** atmosphere/ocean) `[sourced]`. Derived from 2 textbooks (Ellis & Singer: 219; Bjørlykke: 262) + TU Delft OCW (24) — **not papers, not arXiv** `[sourced]`.
- **Fit:** Narrow domain fit (~50–100 seismic/rock-physics items), but its **metadata schema** (`calc_required`, `contamination_risk`, `difficulty`, `sources`) and **length-bias auditing** are clean engineering practices to borrow `[my inference]`.

#### 5. UnivEARTH
- **Title:** *Towards LLM Agents for Earth Observation* `[sourced]`
- **Authors:** Chia-Hsiang Kao, Wenting Zhao, Cheryl Lam, Aarush Umap, Shreelekha Revankar et al. (13 authors) `[sourced]`
- **Venue / Year:** ACL 2026 Findings & ICML 2025 TerraBytes Workshop (`arXiv:2504.12110v3`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2504.12110 | HF: https://huggingface.co/datasets/AaronKao/UnivEARTH | Project: https://iandrover.github.io/2025_univearth/ `[sourced]`
- **Licence:** `MIT` on HF `AaronKao/UnivEARTH` (arXiv v3 PDF licence `CC BY-NC-ND 4.0`) `[sourced]`
- **Size:** 408 yes/no questions across 7 topics in v3 paper (Oct 2026); HF `AaronKao/UnivEARTH` currently hosts the v1 release of 140 rows (0.1 MB) across 13 tags (Water 24, Vegetation 15, Urban 15, Landuse 11, Air Pollution 10, Cloud & Fog 10, Temperature 10, Water Color 10, Fire 9, Precipitation 8, Snow 7, Soil Moisture 6, Climate 5) `[sourced]`
- **Access:** Open (Hugging Face `AaronKao/UnivEARTH`) `[sourced]`
- **Question format:** Yes/No comparative Earth-observation questions requiring Google Earth Engine code execution over satellite datasets `[sourced]`
- **Overlap & provenance:** Low solid-earth overlap, moderate atmosphere/ocean/cryosphere overlap (clouds, precipitation, temperature, snow, water); sourced from **NASA Earth Observatory articles** and satellite imagery — **not research papers, not arXiv** `[sourced]`.
- **Fit:** Low direct fit for abstract text RAG (it tests GEE coding agents rather than literature reading), though its **comparative temporal phrasing** ("Did X decrease from 2000 to 2019?") is a good template for temporal questions `[my inference]`.

#### 6. GeoGPT-RAG (`GeoRAG-QA` & `GeoGPT-QA`)
- **Title:** *GeoGPT-RAG Technical Report* `[sourced]`
- **Authors:** Fei Huang, Fan Wu, Zeqing Zhang, Qihao Wang, Long Zhang, Grant Michael Boquet, Hongyang Chen `[sourced]`
- **Venue / Year:** arXiv Sep 2025 (`arXiv:2509.09686`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2509.09686 | GitHub: https://github.com/GeoGPT-Research-Project/GeoGPT-RAG | HF: https://huggingface.co/datasets/GeoGPT-Research-Project/GeoRAG-QA & https://huggingface.co/datasets/GeoGPT-Research-Project/GeoGPT-QA `[sourced]`
- **Licence:** `GeoRAG-QA`: `CC BY-NC 4.0`; `GeoGPT-QA`: `CC BY 4.0`; `GeoGPT-RAG` & `GeoEmbedding`: `Apache-2.0`; `GeoReranker`: `MIT` `[sourced]`
- **Size:** `GeoRAG-QA`: **938** expert-reviewed RAG QA pairs (250 single-doc fact, 250 single-doc inference, 188 multi-doc, 250 conditional; 0.8 MB); `GeoGPT-QA`: **41,432** rows on HF (~40k described in card; 40.5 MB) `[sourced]`
- **Access:** Open (Hugging Face `GeoGPT-Research-Project` & GitHub) `[sourced]`
- **Question format:** Free-form RAG QA (single-doc factual, single-doc inference, multi-doc synthesis, conditional) evaluated via **Top-k Recall** and RAGAS **Answer Recall** `[sourced]`
- **Overlap & provenance:** Moderate–high overlap with both solid-earth and atmosphere/ocean (broad open-access Earth-science journals in GeoGPT Library — e.g. *IOP Earth & Environmental Science*, CC BY/CC BY-NC publishers; **not arXiv-specific**). `GeoGPT-QA` is **explicitly grounded in paper titles + abstracts with `doi`**; `GeoRAG-QA` provides `contexts` passages from 1,000 OA papers (no DOI column) `[sourced]`.
- **Fit:** **Closest existing geoscience RAG benchmark** to `aiXiv-RAG`; directly borrow its 4-way QA split (single-doc fact, single-doc inference, multi-doc, conditional) and check its `GeoEmbedding` / `GeoReranker` baselines `[my inference]`.

#### 7. OceanGPT & OceanBench
- **Title:** *OceanGPT: A Large Language Model for Ocean Science Tasks* `[sourced]`
- **Authors:** Zhen Bi, Ningyu Zhang, Yida Xue, Yixin Ou, Daxiong Ji, Guozhou Zheng, Huajun Chen `[sourced]`
- **Venue / Year:** ACL 2024 (`arXiv:2310.02031`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2310.02031 | HF: https://huggingface.co/datasets/zjunlp/OceanBench | GitHub: https://github.com/zjunlp/OceanGPT `[sourced]`
- **Licence:** `MIT` (HF card & GitHub) `[sourced]`
- **Size:** 10,344 rows on HF `zjunlp/OceanBench` (4.6 MB) across 15 tasks (Table 1 of paper lists 11,426 across Description 1,246, QA 1,230, Recommendation 1,089, Extraction 1,078, Editing 1,075, Commonsense Reasoning 1,024, Open-ended Gen 930, Classification 895, Analysis 674, Judgment 655, Identification 464, Transformation 401, Letter Writing 359, Others 157, Summary 149) `[sourced]`
- **Access:** Open (Hugging Face `zjunlp/OceanBench` & GitHub) `[sourced]`
- **Question format:** Free-form instruction-following / QA / analysis / judgment evaluated via position-swapped GPT-4 pairwise win-rate `[sourced]`
- **Overlap & provenance:** Low solid-earth overlap; high oceanography overlap (waves, currents, marine dynamics), diluted by marine biology, ocean engineering, and letter-writing/editing tasks. Generated synthetically via multi-agent `DoInstruct` + expert spot-check — **not grounded in specific papers, not arXiv** `[sourced]`. *(Disambiguation: a separate NeurIPS `OceanBench` benchmarks data-driven global ocean state forecasting [unverified paper card], not LLM QA.)*
- **Fit:** Modest fit (~1,000–2,000 physical oceanography prompts in QA/Analysis/Reasoning), useful for brainstorming `physics.ao-ph` ocean-dynamics topics and **position-swapped pairwise judge calibration** `[my inference]`.

#### 8. Climate-FEVER
- **Title:** *CLIMATE-FEVER: A Dataset for Verification of Real-World Climate Claims* `[sourced]`
- **Authors:** Thomas Diggelmann, Jordan Boyd-Graber, Jannis Bulian, Massimiliano Ciaramita, Markus Leippold `[sourced]`
- **Venue / Year:** NeurIPS 2020 Tackling Climate Change with ML Workshop (`arXiv:2012.00614`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2012.00614 | HF: https://huggingface.co/datasets/tdiggelm/climate_fever (and `mteb/climate-fever-v2`) `[sourced]`
- **Licence:** `unknown` / **not stated** on `tdiggelm/climate_fever`; `CC BY-SA 4.0` on `mteb/climate-fever-v2` `[sourced]`
- **Size:** 1,535 real-world climate claims × 5 Wikipedia evidence sentences each (~0.8 MB; MTEB v2 = 16,885 rows, 2.6 MB) `[sourced]`
- **Access:** Open (Hugging Face) `[sourced]`
- **Question format:** 4-class claim verification (`SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO`, **`DISPUTED`**) with per-sentence evidence labels and annotator entropy `[sourced]`
- **Overlap & provenance:** Zero solid-earth overlap; high climate-change overlap (mix of physical climate mechanisms and public/media claims). Grounded in **Wikipedia**, **not papers or arXiv** `[sourced]`.
- **Fit:** High design value for `aiXiv-RAG`'s **contested-topic** (`DISPUTED`) and **false-premise** (`REFUTES`) question categories `[my inference]`.

#### 9. ClimateQ&A (Ekimetrics)
- **Title:** *ClimateQ&A* (open-source IPCC/IPBES RAG system & Hugging Face datasets; no peer-reviewed paper located — **paper unverified**) `[sourced]`
- **Authors:** Ekimetrics `[sourced]`
- **Venue / Year:** Open-source release, 2023–2025 `[sourced]`
- **URL / DOI:** Space: https://huggingface.co/spaces/Ekimetrics/climate-question-answering | HF Questions: https://huggingface.co/datasets/Ekimetrics/climateqa-questions-3k-1.0 | HF Reports: https://huggingface.co/datasets/Ekimetrics/climateqa-ipcc-ipbes-reports-1.0 `[sourced]`
- **Licence:** Questions: `Apache-2.0`; IPCC/IPBES chunks: `CC BY-NC-SA 4.0` `[sourced]`
- **Size:** 3,426 clustered user questions (0.1 MB) + 133,791 IPCC/IPBES text chunks (42.0 MB) `[sourced]`
- **Access:** Open (Hugging Face) `[sourced]`
- **Question format:** Natural-language user queries only (with topic clusters `cluster_level0/1/2`; no gold answers or paper IDs) `[sourced]`
- **Overlap & provenance:** Zero solid-earth overlap; moderate–high physical climate overlap (mixed with policy/personal climate queries). Grounded in **IPCC/IPBES reports**, **not arXiv papers** `[sourced]`.
- **Fit:** Useful only as a seed pool of realistic public/expert climate phrasing, not as a labeled QA benchmark `[my inference]`.

#### 10. GeoGalactica
- **Title:** *GeoGalactica: A Scientific Large Language Model in Geoscience* `[sourced]`
- **Authors:** Zhouhan Lin, Cheng Deng, Le Zhou, Tianhang Zhang, Yi Xu et al. (21 authors) `[sourced]`
- **Venue / Year:** arXiv Jan 2024 (v2 Apr 2024; `arXiv:2401.00434`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2401.00434 | GitHub: https://github.com/geobrain-ai/geogalactica `[sourced]`
- **Licence:** **Not stated** in paper; pre-training checkpoints (`geobrain-ai/geogalactica-ckpt`) require **application & verification** (`🔒 GATED`) `[sourced]`
- **Size:** Model technical report (30B LLM, 65B-token GeoCorpus, 1M `GeoSignal v2` instructions). Automatic evaluation reuses K2's **GeoBench** + MMLU; custom 7-task human evaluation (Noun Definition, Beginner/Intermediate/Advanced Q&A, Associative Judgment, Paper Titling, Research Functionality) by 10 geoscientists is **not released as a public dataset** `[sourced]`
- **Access:** Checkpoints `🔒 GATED`; no public standalone QA benchmark `[sourced]`
- **Question format:** Reuses `GeoBench` MCQs + internal open-ended human rubric `[sourced]`
- **Fit:** No reusable benchmark items beyond `GeoBench`; its 3-tier difficulty scale (Beginner/Intermediate/Advanced) and paper-titling task are minor design inspirations `[my inference]`.

#### 11. ClimateGPT Eval Sets (Thulke et al. 2024; disambiguated from MBZUAI ClimateGPT / Clima500) `⚠️ >500 MB` `🔒 GATED`
- **Title:** *ClimateGPT: Towards AI Synthesizing Interdisciplinary Research on Climate Change* `[sourced]`
- **Authors:** David Thulke, Yingbo Gao, Petrus Pelser, Rein Brune, Rricha Jalota et al. (26 authors; AppTek / Erasmus.AI) `[sourced]`
- **Venue / Year:** arXiv Jan 2024 (`arXiv:2401.09646`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2401.09646 | HF Eval Suite: https://huggingface.co/datasets/eci-io/climate-evaluation `[sourced]`
- **Licence:** Paper: `CC BY-SA 4.0`; HF `eci-io/climate-evaluation` card licence: **not stated** `[sourced]`
- **Size:** `eci-io/climate-evaluation` = **520.1 MB** `⚠️ >500 MB`, aggregating 5 ClimaBench tasks (`ClimaText`, `ClimateStance`, `ClimateEng`, `Climate-FEVER` Evidence & Boolean, `CDP-QA` [719k rows across train/val/test]) plus `Pira 2.0 MCQ` (scientific abstracts + UN reports) and `Exeter Misinformation` `[sourced]`
- **Access:** Open (`eci-io/climate-evaluation`, >500 MB). *(Disambiguation: **MBZUAI ClimateGPT** [EMNLP 2023, `github.com/mbzuai-oryx/ClimateGPT`] releases `mbzuai-oryx/Clima500` — 500k English/Arabic conversational QAs, `CC BY-NC-SA 4.0`, **1,684.2 MB** `⚠️ >500 MB` and `🔒 GATED` [auto-approval; HF README returned HTTP 401 — README contents **unverified**].)* `[sourced]`
- **Question format:** Binary/multi-class classification, claim verification (`Fever-Evidence` vs `Fever-Boolean` **without evidence**), MCQ (`Pira 2.0`) `[sourced]`
- **Overlap & provenance:** Zero solid-earth overlap; moderate atmosphere/ocean overlap (mostly policy/corporate/social media; only `Climate-FEVER` and `Pira 2.0` touch physical climate science; **no arXiv items**) `[sourced]`.
- **Fit:** Low direct item reuse, but `Fever-Evidence` vs. `Fever-Boolean` (evaluating the exact same claim with vs. without retrieved evidence) is a crisp design for `aiXiv-RAG`'s **parametric-control** evaluation `[my inference]`.

#### 12. SeisBench (and Seismology LLM QA Gap)
- **Title:** *SeisBench -- A Toolbox for Machine Learning in Seismology* `[sourced]`
- **Authors:** Jack Woollam, Jannes Münchmeyer, Frederik Tilmann, Andreas Rietbrock, Dietrich Lange et al. (13 authors) `[sourced]`
- **Venue / Year:** *Seismological Research Letters* 2022 (`arXiv:2111.00786`, DOI `10.1785/0220210324`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2111.00786 | DOI: https://doi.org/10.1785/0220210324 | GitHub: https://github.com/seisbench/seisbench `[sourced]`
- **Licence:** `GPL-3.0` (GitHub) `[sourced]`
- **Size:** Python ML toolbox wrapping seismic waveform benchmark datasets (phase picking, detection, hypocenter estimation) — **0 text/LLM QA items** `[sourced]`
- **Access:** Open (GitHub / PyPI) `[sourced]`
- **Question format:** N/A (seismic time-series / waveform ML, not NLP QA) `[sourced]`
- **Overlap & provenance:** 100% solid-earth seismology domain, but **no "SeisBench-QA" text benchmark exists as of Nov 2026**; recent 2024–2026 seismology AI papers target waveform foundation models (`SeisLM`), MCP simulation/hazard agents (SPECFEM/OpenQuake), or GraphRAG over earthquake catalogs *(these 2024–2026 seismology agent papers were surfaced via web search only, not individually opened — **unverified**)* `[my inference]`.
- **Fit:** Highlights an **actual gap** that `aiXiv-RAG`'s `physics.geo-ph` question bank can fill (dedicated literature-grounded seismology/mantle/core/geodesy/geomagnetism QA) `[my inference]`.

---

### 2.3 Newer 2025–2026 Geoscience & Climate Benchmarks

#### 13. MSEarth `⚠️ >500 MB`
- **Title:** *MSEarth: A Multimodal Benchmark for Earth Science Phenomenon Discovery with MLLMs* `[sourced]`
- **Authors:** Xiangyu Zhao, Wanghan Xu, Bo Liu, Yuhao Zhou, Fenghua Ling et al. (10 authors) `[sourced]`
- **Venue / Year:** ACL 2026 Main Conference (`arXiv:2505.20740v3`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2505.20740 | HF: https://huggingface.co/datasets/MSEarth/MSEarth_MCQ & https://huggingface.co/datasets/MSEarth/MSEarth_Open_Ended `[sourced]`
- **Licence:** Paper: `CC BY 4.0`; HF dataset cards: **not stated** (`github.com/xiangyu-mm/MSEarth` README returned 404 — **unverified**) `[sourced]`
- **Size:** >289K figures with enriched captions from open-access Earth-science publications across all 5 Earth spheres; `MSEarth_MCQ`: **2,784 rows (2,046.1 MB)** `⚠️ >500 MB`; `MSEarth_Open_Ended`: **1,411 rows (1,024.1 MB)** `⚠️ >500 MB` `[sourced]`
- **Access:** Open (Hugging Face `MSEarth/...`) `[sourced]`
- **Question format:** Multimodal MCQ, open-ended reasoning, and figure captioning (single-image & multi-sub-image VQA) `[sourced]`
- **Overlap & provenance:** High overlap with both solid-earth (Lithosphere/Geology) and atmosphere/ocean/cryosphere (Atmosphere, Hydrosphere, Cryosphere); grounded in open-access journal papers (`title` + `caption` stored, not arXiv) `[sourced]`.
- **Fit:** Strong topic overlap, but **vision-dependent** and `>3 GB` total — not directly usable for abstract-only text RAG `[my inference]`.

#### 14. CPIQA `⚠️ >500 MB`
- **Title:** *CPIQA: Climate Paper Image Question Answering Dataset for Retrieval-Augmented Generation with Context-based Query Expansion* `[sourced]`
- **Authors:** Rudra Mutalik, Abiram Panchalingam, Loitongbam Gyanendro Singh, Timothy J. Osborn, Ed Hawkins, Stuart E. Middleton `[sourced]`
- **Venue / Year:** ClimateNLP @ ACL 2025 (`2025.climatenlp-1.15`) `[sourced]`
- **URL / DOI:** Paper: https://aclanthology.org/2025.climatenlp-1.15/ | HF: https://huggingface.co/datasets/RudraMutalik/CPIQA | GitHub: https://github.com/RudraMutalik/CPIQA `[sourced]`
- **Licence:** `CC BY 4.0` (HF card & GitHub) `[sourced]`
- **Size:** **54,612** GPT-4o-generated QA pairs over **4,551** open-access climate papers (197 test / 99 val / 4,255 train papers on HF; **41,550.1 MB / ~41.5 GB** `⚠️ >500 MB` due to paper images) `[sourced]`
- **Access:** Open (Hugging Face `RudraMutalik/CPIQA` & GitHub) `[sourced]`
- **Question format:** 4 question types (**numeric, figure-based, non-figure-based, reasoning**) × **3 user personas (`expert`, `non-expert`, `climate sceptic`)** `[sourced]`
- **Overlap & provenance:** Zero solid-earth overlap; very high `physics.ao-ph` climate-science overlap. **Grounded in specific peer-reviewed papers keyed by DOI** (e.g. `10.1002/joc.6548`), not arXiv `[sourced]`.
- **Fit:** Too huge (~41.5 GB) to pull wholesale, but its **3-persona framing** (especially **`climate sceptic` / adversarial** queries) and **4-type taxonomy (numeric vs. reasoning)** are directly borrowable for `aiXiv-RAG` `[my inference]`.

#### 15. Climate-Eval `⚠️ >500 MB`
- **Title:** *Climate-Eval: A Comprehensive Benchmark for NLP Tasks Related to Climate Change* `[sourced]`
- **Authors:** Murathan Kurfalı, Shorouq Zahra, Joakim Nivre, Gabriele Messori `[sourced]`
- **Venue / Year:** ClimateNLP @ ACL 2025 (`arXiv:2505.18653`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2505.18653 | HF: https://huggingface.co/datasets/murathankurfali/ClimateEval | GitHub: https://github.com/murathankurfali/ClimateEval `[sourced]`
- **Licence:** **Not stated** on HF card or GitHub README (Guardian Climate News Corpus permits research/non-commercial use per paper) `[sourced]`
- **Size:** 25 tasks from 13 datasets (`murathankurfali/ClimateEval`: 131,191 rows total — 121,847 train / 3,918 val / 5,426 test; **606.3 MB** `⚠️ >500 MB`) `[sourced]`
- **Access:** Open (Hugging Face `murathankurfali/ClimateEval` & GitHub) `[sourced]`
- **Question format:** Mostly text classification, stance, information extraction, and climate QA aggregated into `lm-evaluation-harness` `[sourced]`
- **Overlap & provenance:** Zero solid-earth overlap; moderate climate overlap (heavily Guardian news, policy, social discourse; not research papers or arXiv) `[sourced]`.
- **Fit:** Low fit for research-abstract RAG (news/policy heavy and >500 MB), useful mainly as a canonical checklist of existing climate NLP datasets `[my inference]`.

#### 16. ClimaBench (Spokoyny et al., 2023) `⚠️ >500 MB`
- **Title:** *Towards Answering Climate Questionnaires from Unstructured Climate Reports* `[sourced]`
- **Authors:** Daniel Spokoyny, Tanmay Laud, Tom Corringham, Taylor Berg-Kirkpatrick `[sourced]`
- **Venue / Year:** arXiv Jan 2023 (v2 Jul 2023; `arXiv:2301.04253`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2301.04253 | HF: https://huggingface.co/datasets/iceberg-nlp/climabench | GitHub: https://github.com/climabench/climabench `[sourced]`
- **Licence:** **Not stated** on HF card or GitHub repo `[sourced]`
- **Size:** 8 sub-datasets (`climate_stance`, `climate_eng`, `climate_fever`, `climatext`, `clima_insurance`, `clima_insurance_plus`, `clima_cdp`, `clima_qa`); HF repo **4,303.7 MB (~4.3 GB)** `⚠️ >500 MB` `[sourced]`
- **Access:** Open (Hugging Face `iceberg-nlp/climabench` & GitHub) `[sourced]`
- **Question format:** Text classification + corporate/city climate questionnaire alignment (`CDP`) + `Climate-FEVER` `[sourced]`
- **Overlap & provenance:** Zero solid-earth overlap; low–moderate physical atmosphere/ocean overlap (mostly corporate disclosures and social media; not papers or arXiv) `[sourced]`.
- **Fit:** Low fit for `aiXiv-RAG` (corporate/disclosure focus and 4.3 GB) `[my inference]`.

#### 17. GeoBenchLLM
- **Title:** *GeoBenchLLM: A Comprehensive Benchmark for Evaluating LLMs on Geo-Related Tasks* `[sourced]`
- **Authors:** Rodrigo Ferreira Rodrigues, Karim Radouane, Jose G. Moreno, Lynda Tamine `[sourced]`
- **Venue / Year:** CIKM 2026 (`arXiv:2608.07411`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2608.07411 | GitHub: https://github.com/Rfr2003/GeoBenchLLM | HF Collection: https://huggingface.co/collections/rfr2003/geobenchllm `[sourced]`
- **Licence:** **Not stated** on GitHub repo `[sourced]`
- **Size:** 17 textual subdatasets from 12 public GIS/geospatial datasets (`GeoQuestions1089`, `GeoQuery`, `MS-MARCO_place`, `GeoSQA`, `GKMC`, etc.) spanning 8 tasks and 3 cognitive levels (Knowledge, Reasoning, Application) `[sourced]`
- **Access:** Open (GitHub & HF collection) `[sourced]`
- **Question format:** Coordinate prediction, yes/no, numeric regression, place prediction, spatial MCQ/QA `[sourced]`
- **Overlap & provenance:** Very low overlap with both solid-earth geophysics and atmospheric/ocean physics (it is a **geospatial / GIS / geography** benchmark, not geophysics; no papers/arXiv) `[sourced]`.
- **Fit:** Not applicable to `aiXiv-RAG`'s scientific corpus despite the "Geo" name `[my inference]`.

#### 18. NASA-EO-Bench
- **Title:** *Bringing Agentic Search to Earth Observation Data Discovery* `[sourced]`
- **Authors:** Minghan Yu, Youran Sun, Chugang Yi, Yixin Wen, Haizhao Yang `[sourced]`
- **Venue / Year:** CIKM 2026 (`arXiv:2607.02387`, DOI `10.1145/3799682.3841109`) `[sourced]`
- **URL / DOI:** Paper: https://arxiv.org/abs/2607.02387 | DOI: https://doi.org/10.1145/3799682.3841109 | HF: https://huggingface.co/datasets/HamiltonMYu/NASA-EO-Bench `[sourced]`
- **Licence:** `CC BY 4.0` (HF card `cc-by-4.0`) `[sourced]`
- **Size:** 21,272 task-based queries / 47,654 query–dataset pairs (17,038 train / 4,234 test; 17.6 MB) over 8,058 NASA CMR Earth-observation datasets (mean 2.24 gold datasets/query) `[sourced]`
- **Access:** Open (Hugging Face `HamiltonMYu/NASA-EO-Bench`) `[sourced]`
- **Question format:** Scientific dataset retrieval (query → ranked dataset IDs; Recall@10, MRR with paired-bootstrap significance) `[sourced]`
- **Overlap & provenance:** High atmosphere/ocean/cryosphere and moderate solid-earth/geodesy overlap (NASA CMR Earth science archive); derived from **citation relationships in peer-reviewed NASA publications** (not arXiv) `[sourced]`.
- **Fit:** Good methodological reference for **paired-bootstrap significance testing on retrieval metrics (Recall@k, MRR)** and **multi-target queries** (median 2 gold items/query), though targets are datasets rather than abstracts `[my inference]`.

---

## 3. "What to Borrow" for `aiXiv-RAG` (250–300 Question Bank)

Because **no existing benchmark** pairs `physics.geo-ph` + `physics.ao-ph` questions with gold arXiv abstract IDs `[my inference]`, `aiXiv-RAG` should **author its 250–300 corpus-grounded questions directly from our 17k arXiv abstracts**, borrowing the strongest design patterns, question types, and metrics from the verified benchmarks above:

### 3.1 Question-Authoring & Corpus-Grounding Designs
1. **Citation-context & abstract-anchored gold doc IDs** (*LitSearch*, *GeoGPT-QA*, *LitTraceQA*): Anchor every answerable question to 1–3 exact `arxiv_id`s in `data/corpus.parquet` whose abstracts explicitly contain the supporting evidence (`gold_doc_ids`), and tag each with `topic`, `evidence_year_min/max`, `difficulty`, and `question_type` `[my inference]`.
2. **Decontextualization & specificity auditing** (*PeerQA*, *SciDQA*, *LitSearch*): Rewrite any paper-anchored question so it is self-contained without naming the paper title, then verify via `audit-questions` that retrieval surfaces the gold abstract(s) in the full corpus without trivial lexical leakage `[my inference]`.
3. **Concept-based / non-copying phrasing & length/bias checks** (*FormationEval*): Avoid verbatim n-gram copying from the target abstract so lexical overlap does not mask dense-retrieval ablation effects `[my inference]`.
4. **Domain coverage balance** (*EarthSE*, *SeisBench gap*): Allocate ~50/50 between `physics.geo-ph` (seismology, mantle/core, geodesy, geomagnetism — explicitly filling the solid-earth/seismology QA gap) and `physics.ao-ph` (climate sensitivity, ENSO, sea ice, ocean circulation, atmospheric turbulence) `[my inference]`.

### 3.2 Question Types for the 250–300 Bank (Mapped to Benchmark Precedents)
| Question Slice | Suggested Share | Borrowed From | Concrete Design for `aiXiv-RAG` |
|---|---|---|---|
| **Single-abstract factual & inference** | ~30% (75–90) | *GeoRAG-QA*, *ClimaQA* (Base/Reasoning), *SciFact* | Answerable strictly from 1 gold abstract; split into direct lookup vs. physical mechanism inference `[my inference]`. |
| **Multi-hop / multi-abstract synthesis** | ~15% (40–45) | *GeoRAG-QA* (multi-doc), *LitTraceQA*, *ScholarQABench*, *LIT-RAGBench* | Requires combining findings across 2–3 abstracts (e.g., comparing two methods/datasets or linking a forcing to a response); ideal for dose-response ablation `[my inference]`. |
| **Temporal / evolving-science** | ~15% (40–45) | *TREC-COVID* (temporal rounds), *UnivEARTH* (time-bounded comparisons) | Findings introduced only after a cutoff year (e.g., post-2015 or post-2020 abstracts) so `upto_2010` / `upto_2015` snapshots **must abstain** while `full` answers `[my inference]`. |
| **Unanswerable (in-domain, absent evidence)** | ~12% (30–36) | *PeerQA* (19% U/A), *QASPER*, *LIT-RAGBench* | Realistic `geo-ph`/`ao-ph` questions whose answer is **not** in any of the 17k abstracts (e.g., asking for a method/parameter from full text or an omitted subtopic); tests calibrated abstention even on `full` `[my inference]`. |
| **False-premise & contested topics** | ~10% (25–30) | *SciFact* (`REFUTES`), *Climate-FEVER* (`DISPUTED`), *CPIQA* (`climate sceptic` role), *PaperQA2* (contradiction detection) | (a) False-premise/refuted claims where abstracts contradict the premise; (b) genuinely contested `geo-ph`/`ao-ph` topics (e.g., hiatus mechanisms, mantle plume vs. plate, Arctic amplification vs. mid-latitude extremes) where multiple abstracts disagree `[my inference]`. |
| **Numeric / quantitative** | ~8% (20–25) | *CPIQA* (numeric), *EarthSE* (`calculation`), *LitTraceQA* | Specific reported values, scaling exponents, error bounds, or parameter ranges stated in an abstract; makes hallucination vs. faithful grounding unambiguous `[my inference]`. |
| **Parametric-control pairs** | ~10% (25–30) | *ClimateGPT* (`Fever-Evidence` vs `Fever-Boolean`), *LIT-RAGBench* (fictional/unmemorizable entities), *LitQA2* | Pair (a) textbook-known facts (like *GeoBench*/*ClimaQA* where LLMs know the answer parametrically even when evidence is ablated — testing **strict-grounding adherence** under removal!) with (b) niche paper-specific findings models cannot guess from pretraining `[my inference]`. |

### 3.3 Metrics & Evaluation Protocols to Borrow
- **Decoupled 3-stage metrics** (*LitTraceQA*, *DeepScholar-Bench*, *GeoGPT-RAG*): Report (1) **Retrieval** (Gold-doc Recall@k, MRR, Jaccard@k — with paired-bootstrap CIs as in *NASA-EO-Bench*), (2) **Citation / Evidence Grounding** (citation precision/recall as in *OpenScholar* / *ScholarQABench* + *SciFact* rationale support), and (3) **Answer Quality & Abstention** `[my inference]`.
- **Precision vs. Coverage under Abstention** (*LitQA2* / *LAB-Bench*): Alongside raw abstention rate, track **selective accuracy (precision among answered questions)** vs. **coverage (fraction answered)** so a model that abstains when evidence is removed scores higher than one that hallucinates from parametric memory `[my inference]`.
- **Rubric-item / factual-entailment judging + human calibration** (*ResearchQA* rubric items, *ClimaQA* GPT factual-entailment, *GeoRAG-QA* Answer Recall, *OceanBench* position-swapped pairwise judge, *SciArena-Eval* meta-evaluation): Store 2–4 atomic gold claim bullets per question (a lightweight version of *ResearchQA* rubrics) so `aixiv-rag judge` can score claim-level recall & entailment, validated against human labels via `judge --score-labels` `[my inference]`.
- **Multi-aspect partial credit** (*DORIS-MAE*): For multi-hop or contested questions, decompose into 2–3 explicit aspects (e.g., "cites mechanism A", "cites competing mechanism B", "notes uncertainty") to detect partial degradation during dose-response ablations `[my inference]`.

---

## 4. Search Log

All searches and direct source inspections conducted on 2026-11-26 (no dataset files downloaded; metadata, READMEs, paper abstracts/HTMLs, and HF dataset-viewer API endpoints only):

1. **Web searches (`search_web`):**
   - `QASPER SciFact SciQ SciRIFF PeerQA SciDQA SPIQA arxiv huggingface github`
   - `LitSearch DORIS-MAE ScholarQABench OpenScholar LitQA2 LAB-Bench TREC-COVID arxiv huggingface github`
   - `ArxivQA SciQAG SciInstruct arXiv scientific literature QA retrieval benchmark 2025 2026`
   - `GeoBench K2 Deng EarthSE ClimaQA FormationEval UnivEARTH geoscience benchmark arxiv huggingface github`
   - `GeoGPT.RAG OceanGPT OceanBench ClimateQA climate-fever GeoGalactica ClimateGPT SeisBench QA benchmark arxiv huggingface github`
   - `geoscience earth science climate atmospheric oceanography LLM QA RAG benchmark 2025 2026 arxiv`
   - `"scientific" "QA" OR "retrieval" OR "RAG" benchmark arxiv 2025 2026 ResearchQA ScholarQA PaperQA LitQA SciBench`
   - `"ArxivQA" OR "arXiv-QA" OR "SciQAG" OR "PeerQA" OR "SciDQA" OR "DORIS-MAE" arxiv paper github huggingface`
   - `"ClimaQA" OR "ClimateQA" OR "Climate-FEVER" OR "ClimateGPT" OR "ClimaBench" arxiv paper github huggingface`
   - `"OceanGPT" OR "OceanBench" OR "SeisBench" OR "seismology" QA benchmark LLM arxiv github huggingface 2024 2025 2026`
   - `GeoGPT RAG GeoRAG-QA GeoGPT-QA github huggingface arxiv paper`
   - `seismology OR geophysics OR earthquake LLM QA benchmark dataset arxiv 2024 2025 2026`
   - `"ClimateQA" OR "ClimateBench" OR "Climate-FEVER" OR "Clima500" OR "IPCC" QA benchmark LLM arxiv 2024 2025 2026`
   - `"LitQA2" "PaperQA2" "LAB-Bench" "ScholarQABench" "OpenScholar" "LitSearch" "DORIS-MAE" arxiv ID huggingface github`
   - `"QASPER" "SciFact" "SciQ" "SciRIFF" "SPIQA" "TREC-COVID" arxiv ID huggingface github licence`
   - `"DeepScholar" OR "ResearchQA" OR "LitTraceQA" OR "SciArena" OR "PaperBench" OR "ArXivQA" scientific QA RAG benchmark 2025 2026 arxiv`
   - `"PeerQA" "LitSearch" "DORIS-MAE" "LAB-Bench" "SciInstruct" "SPIQA" exact arxiv id url`
   - `"UnivEARTH" "FormationEval" "K2: A Foundation Language Model for Geoscience" "GeoBench" exact arxiv id url`
   - `"MSEarth" OR "EarthBench" OR "GeoEval" OR "GeoMMLU" OR "AtmosQA" OR "ClimateEval" OR "CPIQA" geoscience LLM QA benchmark 2025 2026 arxiv`
   - `"ResearchQA" "DeepScholar-Bench" "LitTraceQA" "SciArena" "LIT-RAGBench" exact arxiv id github huggingface`
   - `"DORIS-MAE" "Scientific Document Retrieval" arxiv id neurips`
   - `"ClimateQ&A" Ekimetrics OR "ClimateQA" arxiv github huggingface`
   - `"SeisBench" Woollam arxiv OR doi AND "CPIQA" "Climate Paper Image Question Answering" acl anthology OR arxiv`
2. **Direct paper verifications (arXiv API / `arxiv.org/abs/` / `arxiv.org/html/` & ACL Anthology):**
   - Group 1 papers opened: `2105.03011` (QASPER), `2004.14974` (SciFact), `1707.06209` (SciQ), `2406.07835` (SciRIFF), `2502.13668` (PeerQA — full HTML incl. Table 2 ESD/ESurf counts), `2411.05338` (SciDQA — caught erroneous `2411.05011` from search!), `2407.09413` (SPIQA), `2407.18940` (LitSearch), `2310.04678` (DORIS-MAE), `2411.14199` (OpenScholar/ScholarQABench — full HTML incl. Table 1), `2407.10362` (LAB-Bench — full HTML incl. Table 1), `2409.13740` (PaperQA2 — full HTML), `2005.04474` (TREC-COVID — caught erroneous `2010.05987` SLEDGE-Z from search!), `2403.00231` (ArxivQA), `2405.09939` (SciQAG — full HTML incl. Appendix A 24 WoS categories), `2401.07950` (SciInstruct), `2509.00496` (ResearchQA — full HTML incl. Table 8 Earth Sciences fields), `2508.20033` (DeepScholar-Bench), `2608.07370` (LitTraceQA), `2507.01001` (SciArena), `2603.06198` (LIT-RAGBench).
   - Group 2 papers opened: `2306.05064` (K2/GeoBench — full HTML incl. Sec 3.3), `2505.17139` (EarthSE — full HTML incl. Sec 3.2/Table 3), `2410.16701` (ClimaQA — full HTML incl. Table 2, Sec 3.2, 4.1, Table 4 textbooks), `2601.02158` (FormationEval — full HTML incl. Sec 3), `2504.12110` (UnivEARTH — full HTML), `2509.09686` (GeoGPT-RAG — full HTML incl. Sec 3), `2310.02031` (OceanGPT/OceanBench — full HTML incl. Sec 4.2/Table 1), `2012.00614` (Climate-FEVER), `2401.00434` (GeoGalactica — full HTML incl. Sec 6), `2401.09646` (ClimateGPT — full HTML incl. Sec 6.1), `2111.00786` (SeisBench), `2301.04253` (ClimaBench), `2505.20740` (MSEarth — full HTML), `2505.18653` (Climate-Eval — full HTML), `2608.07411` (GeoBenchLLM — full HTML incl. Sec 3/Table 2), `2607.02387` (NASA-EO-Bench), ACL Anthology `2025.climatenlp-1.15` (CPIQA).
3. **Direct dataset-card & repository verifications (HF API `/api/datasets/...`, `/tree/main`, raw `README.md`, `datasets-server.huggingface.co` `/size`, `/statistics`, `/first-rows`, GitHub API & `raw.githubusercontent.com`):**
   - Verified metadata, gating, byte sizes (`>500 MB` flags), licences, split counts, schemas, and categorical domain distributions across 34 HF datasets and 24 GitHub repositories.
   - Notable access errors logged (items marked **unverified**): `zenodo.org/api/records/8299749` (HTTP 403 Forbidden — DORIS-MAE Zenodo file size); `huggingface.co/datasets/mbzuai-oryx/Clima500/raw/main/README.md` (HTTP 401 Unauthorized because `gated=auto`); `raw.githubusercontent.com/xiangyu-mm/MSEarth/main/README.md` (HTTP 404); `huggingface.co/datasets/murathankurfali/ClimateEval/raw/main/README.md` (HTTP 404, though HF API + viewer `/size` succeeded).
