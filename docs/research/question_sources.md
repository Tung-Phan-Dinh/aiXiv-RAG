# Question sources (Phase C, 2026-11-26)

The full survey, with URL, licence, date and usable count per source, is in [`sources/C_question_sources.md`](sources/C_question_sources.md). It was written by a research agent; its licence statements were read from each site on 2026-11-26. This page records **what the bank actually uses** and how licences were handled.

## What question bank v3 uses

| Source | Licence | Used for | Items in v3 | How |
|---|---|---|---|---|
| `data/corpus.parquet` (arXiv geo-ph / ao-ph abstracts) | Per-paper arXiv licences (column `license`) | corpus_single, temporal, multi_hop, numeric, contested, some false_premise | 164 (`corpus_mined`) | Agents wrote **original** questions and ≤ 45-word paraphrased reference answers from candidate abstracts chosen by `scripts/mine_candidates.py` (seeded). No abstract text is in the bank; gold = arXiv ids |
| v2 hand-written questions | Repo | synthesis | 72 | Verbatim, same ids |
| Invented | n/a | unanswerable, false_premise | 46 | Fictitious entities, future dates, out-of-domain, false premises; checked against the corpus by regex search |
| Steven Earle, *Physical Geology* 2e, [opentextbc.ca](https://opentextbc.ca/physicalgeology2ed/) | CC BY 4.0 | parametric | 5 | Original questions on textbook facts; attributed via `source_url` + `licence` |
| Paul Webb, *Introduction to Oceanography*, [rwu.pressbooks.pub](https://rwu.pressbooks.pub/webboceanography/) | CC BY 4.0 | parametric | 4 | As above |
| Roland Stull, *Practical Meteorology*, [eoas.ubc.ca](https://www.eoas.ubc.ca/books/Practical_Meteorology/) | CC BY-NC-SA 4.0 | parametric / numeric | 2 | Original question on the concept; no text copied (NC/SA terms do not reach an original question) |
| MIT OCW 12.800, 12.510 | CC BY-NC-SA 4.0 | numeric, parametric | 3 | Original questions on standard formulas (Ekman depth, thermal wind, surface waves); no problem text copied |
| Earth Science SE / Physics SE ([ES 239](https://earthscience.stackexchange.com/questions/239), [ES 19134](https://earthscience.stackexchange.com/questions/19134), [Ph 721809](https://physics.stackexchange.com/questions/721809), [Ph 645854](https://physics.stackexchange.com/questions/645854)) | CC BY-SA 4.0 | parametric, corpus_single | 4 | Paraphrased from questions with accepted answers and 24–91 votes; URLs checked against the Stack Exchange API this session. Attribution in `source_url` |

The other 82 generated candidates are kept as a reserve in `data/qbank/reserve_v3.jsonl` (git-ignored); see `data/README.md`.

## Considered, not used (and why)

- **ClimaQA, EarthSE, SuperGPQA** (Apache-2.0 / MIT / ODC-By). These licences are permissive, but the items are textbook or exam knowledge with no arXiv gold ids.
  - They would add parametric controls only, and we already have enough for the ≥ 5% share.
  - They are the first place to look if the parametric category needs to grow. Download them into their own `data/raw/<name>/` directory, as the plan says.
- **GeoGPT-QA** (CC BY 4.0, DOI-grounded). This has the closest design to ours, but its documents are not in our corpus.
- **Reddit, Quora, ResearchGate.** Their terms of service and robots.txt prohibit scraping or AI use. Not used.
- **IESO/USESO, NY Regents, NSW HSC** (Crown copyright). No open licence. Not used, and no text was copied.
- **GeoBench (K2), ScienceQA, OpenBookQA, Climate-FEVER, SciEval.** Their licences are unclear or conflicting (survey, "Avoid Direct Reuse"). Not used.

## Copyright rule as applied

- No third-party text is in the repository. Questions are original; reference answers are short paraphrases.
- At most one short phrase is quoted per source in the survey notes.
- The candidate files with abstract text (`data/mining/`, `data/questions_raw.jsonl`) stay git-ignored. The README says derived text must not be published before the data licence is confirmed.
