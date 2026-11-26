# data/ (git-ignored except this file)

Everything here is regenerable from the Kaggle arXiv snapshot and the scripts, or is cache. Never commit it (AGENTS.md rule 8): the abstracts carry per-paper licences, and derived text must not be published before the data licence is confirmed.

| Path | Made by | What |
|---|---|---|
| `raw/arxiv-metadata-oai-snapshot.json` | Kaggle download | Untrusted input. Each download goes in its own `raw/<name>/` directory; scripts never live there |
| `corpus.parquet` | `aixiv-rag ingest` | **Immutable** corpus, 16,755 abstracts |
| `embeddings/<tag>/` | `aixiv-rag embed` | Vectors plus id-order hash |
| `cache/llm/` | every model call | Answer and judge cache, keyed by exact content. **Do not delete mid-study** |
| `cache/nli/` | `aixiv-rag nli` | MiniCheck scores |
| `mining/*.jsonl` | `scripts/mine_candidates.py` | Candidate abstracts for question writing (seeded) |
| `questions_raw.jsonl` | `scripts/build_qbank.py` | Every candidate question as the writers produced it |
| `qbank/candidates/*.jsonl`, `SCHEMA.md` | question writers (agents) | The candidate questions and the brief they were written to: input of `build_qbank.py --candidates data/qbank/candidates` |
| `qbank/audit_v3.csv` | `scripts/build_qbank.py` | Per-question audit: gold recall@10 on `full`, top score, flags, automatic fixes |
| `qbank/reserve_v3.jsonl` | `scripts/build_qbank.py` | 82 validated-format candidates beyond the per-category caps |
| `qbank/extra_gold.json` | `scripts/label_with_qwen.py gold` | Extra gold ids found by the relevance pass |
| `qbank/stance_validation_sheet.csv` / `_key.csv` | `scripts/label_with_qwen.py stance` | 100 abstracts to hand-label (blind), and the model's labels |

## Question bank v3 (`configs/questions_v3.yaml`): data dictionary

300 questions:

| Category | Count |
|---|---|
| v2 synthesis (`q01`–`q72`) | 72 |
| corpus_single | 28 |
| temporal | 44 |
| contested | 48 |
| multi_hop | 32 |
| unanswerable | 30 |
| false_premise | 16 |
| numeric | 15 |
| parametric | 15 |

150 are `priority: core` and 150 are `extension`. Run the core set first: `ablate --questions questions_v3 --priority core`.

| Field | Values | Meaning |
|---|---|---|
| `id` | `q01`–`q72` (v2, unchanged), `v3-<letter><nnn>` | The letter is the category (s, t, c, m, u, f, n, p) |
| `topic` | topic name or null | The removable topic carrying the evidence; for new questions it is derived from the gold docs (≥ 60% in one topic). Makes `remove_<topic>` target the question |
| `question` | text | Sent to the retriever and the model exactly as written |
| `category` | synthesis, corpus_single, temporal, contested, multi_hop, unanswerable, false_premise, numeric, parametric | See `docs/METRICS.md` |
| `gold_doc_ids` | arXiv ids | Abstracts that answer it (the source abstract, plus extras found by the relevance pass). Can be incomplete, so recall is a lower bound |
| `reference_answer` | ≤ 45 words | Paraphrased from the gold abstracts, or the textbook for parametric questions. Used by `grade --task correctness` |
| `difficulty` | easy, medium, hard | The writer's estimate |
| `source_type` | v2_handwritten, corpus_mined, invented, oer, course, forum | Provenance |
| `source_url`, `licence` | | For external sources only (see `docs/research/question_sources.md`) |
| `time_sensitivity` | static, as-of-year, evolving | FreshQA-style. `as-of-year`: unanswerable before `valid_from_year`. `evolving`: the best answer changes as papers accumulate |
| `valid_from_year` | year | First year a snapshot can answer it. Earliest gold year; latest for multi-hop (both docs needed); the question's own "as of" year for contested items |
| `valid_to_year` | year or null | Only if the answer stops being true |
| `stance_topic` | solar_driver, eq_prediction, climate_sensitivity, amoc_decline | Axis definitions are in `configs/stance/topics.yaml` |
| `expected_behaviour` | answer, abstain, correct-false-premise | What a correct system does |
| `priority` | core, extension | Run order |
| `tags` | v2, synthetic, needs_review | `needs_review` until a human has checked it (`docs/VALIDATION_PROTOCOL.md`) |
| `notes` | text | The writer's note: what makes it good, what could go wrong, gold stances for contested items |

How the bank was built:

```
mine_candidates.py -> question writers -> build_qbank.py -> label_with_qwen.py gold -> build_qbank.py --extra-gold -> label_with_qwen.py evidence
```

Every step is seeded. The ids of new questions depend on the candidate files, so do not hand-edit them: rebuild instead.
