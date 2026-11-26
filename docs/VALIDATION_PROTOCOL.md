# Validation protocol (question bank v3, judge, stance labels)

The question bank, the stance labels and the judge were all produced by models. This page lists what a human has to check before their numbers count as findings, and how. Each part takes 1–3 hours.

## A. 50 questions checked by hand (bank validity)

**Sample.** `uv run python scripts/validation_sample.py` writes `data/qbank/validation_questions.csv`: 50 questions, seeded.
- Stratified by category, roughly in proportion with at least 3 per category. Core questions only.
- Each row shows the question, reference answer, gold ids with titles and abstracts, `valid_from_year` and `expected_behaviour`.

**For each question, answer five checks (yes / no / fix):**

1. **Answerable as stated.** The gold abstract(s) really contain the reference answer. For unanswerable questions, nothing in the corpus answers it: run `aixiv-rag retrieve --query "<question>"` and read the top 3.
2. **Unambiguous.** One reasonable reading; no hidden "this paper".
3. **Not leaky.** The question does not copy the gold title or sentences.
4. **Metadata right.** `valid_from_year`, `time_sensitivity` and `expected_behaviour` are correct. For contested questions: the gold ids' stances in `notes` and the neutral phrasing.
5. **Reference answer correct and short.** No claim beyond the gold abstracts.

**Decision rule.** Fix or drop failing questions in the candidate files and rebuild. If more than 15% of a category fails (8 or more of 50 overall, or 2 or more in a small category), review that whole category before using its numbers. After review, remove `needs_review` from the checked questions.

## B. Judge calibration: 100–150 answer–context pairs, 30 double-labelled

Do this after a pilot run of the generator and the grader on the core set (`docs/CALIBRATION.md` has the commands).

1. **Pilot of the rubric (10 items).** Label 10 items from `calibration/sheet_support_A.csv`, then read the judge's reasons for the same items. Tighten the wording of `partial` if needed. If you change the prompt, bump `GRADE_PROMPT_VERSION`. These 10 items are not used for agreement.
2. **Main sheet.** Label all of `sheet_support_A.csv` (default 150 distinct items: answered and abstained, stratified by snapshot kind × question category). The sheet never shows the judge's label.
3. **Double label.** At least 24 hours later, without looking at sheet A, label `sheet_support_B.csv` (30 of the same items, reshuffled), or give it to a second person. This gives human–human agreement: the ceiling the judge can be compared to.
4. **Score.** `aixiv-rag calibrate score --run <id> --task support` reports:
   - human–human and judge–human agreement;
   - Cohen's κ and its bootstrap interval;
   - quadratic-weighted κ;
   - Krippendorff's α (nominal and ordinal);
   - Gwet's AC1;
   - ρ² and the confusion matrix.
5. **Decision rule.** Use these thresholds (see `docs/research/benchmarks.md` §5; 0.6 is a convention, not a standard):

   | Measure | Accept |
   |---|---|
   | Judge–human ordinal α on 3-level support | ≥ 0.6 and within 0.1 of human–human |
   | Binary supported-vs-not, κ or AC1 | ≥ 0.7 |
   | ρ², if judge labels feed PPI | ≥ 0.4 |

   Below these, revise the rubric (at most 3 rounds), then report the final numbers or switch judge (candidates in `sources/B2_llm_judge.md` §6).
6. Repeat for `--task correctness`, 60–100 items. These are easier: the reference answer is in the sheet.

## C. Stance labels: 100 abstracts

`scripts/label_with_qwen.py stance` labels every candidate abstract with qwen3.5:9b. It writes:
- `data/qbank/stance_validation_sheet.csv`: 100 abstracts, 25 per topic, stratified by the model's label, with the label hidden;
- `stance_validation_key.csv`: the model's labels for scoring.

1. Read `configs/stance/topics.yaml` first; the two statements define the axis. Then fill `your_label` with mainstream / minority / neutral / irrelevant.
2. Score with `calibrate.agreement(human, model)` (nominal κ, AC1, confusion), per topic and overall.
3. **Decision rule.** κ ≥ 0.6 per topic before the stance curves of that topic are reported as findings. If one topic falls short, report it as unvalidated and do not use it in the stance-prevalence snapshots.
4. Watch for the classic failure: a "minority" label on papers that merely *mention* a minority hypothesis in order to reject it.

## D. What is already automated (no human needed)

`scripts/build_qbank.py` checks:
- schema, and that every gold id exists;
- `valid_from_year` against gold years;
- near-duplicates (cosine ≥ 0.92);
- gold recall@10 on `full` (mean 0.84; contested 0.43 is expected, because those questions have 2–6 gold docs);
- lexical leakage from gold titles;
- unanswerable questions whose top retrieval score is ≥ 0.85.

Flags are in `data/qbank/audit_v3.csv` (9 of 310 candidates flagged).
