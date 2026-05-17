# ArchEHR-QA 2026 — Technical Implementation of Evaluation

This document describes the **technical implementation** of the ArchEHR-QA 2026 evaluation pipeline: the software stack, third-party libraries, data formats, and the step-by-step execution flow for each subtask's scoring script.

---

## Repository Structure

```
evaluation/
├── requirements.txt              # Python dependency specification
├── scoring_subtask_1.py          # Subtask 1 scoring entry point
├── scoring_subtask_2.py          # Subtask 2 scoring entry point
├── scoring_subtask_3.py          # Subtask 3 scoring entry point
├── scoring_subtask_4.py          # Subtask 4 scoring entry point
└── scorers/
    ├── align_scorer.py           # AlignScore wrapper
    ├── bert_scorer.py            # BERTScore wrapper
    ├── bleu_scorer.py            # BLEU wrapper
    ├── medcon_scorer.py          # MEDCON (UMLS concept overlap) scorer
    ├── rouge_scorer.py           # ROUGE wrapper
    └── sari_scorer.py            # SARI wrapper
```

---

## Technology Stack

### Runtime

| Component | Version | Purpose |
|-----------|---------|---------|
| Python | 3.8.18 | Runtime environment |
| PyTorch | 1.13.1 | Neural model inference backend (BERTScore, AlignScore) |
| CUDA (optional) | any compatible | GPU acceleration for neural models |

### Core NLP / Evaluation Libraries

| Library | Version | Used for |
|---------|---------|----------|
| `evaluate` | 0.4.0 | HuggingFace evaluation harness; provides ROUGE, BERTScore, BLEU, SARI |
| `rouge_score` | 0.1.2 | Backend for HuggingFace ROUGE implementation |
| `bert-score` | 0.3.12 | Backend for HuggingFace BERTScore implementation |
| `sacrebleu` | 2.5.1 | Backend for HuggingFace BLEU implementation |
| `sacremoses` | 0.1.1 | Tokenization backend for sacrebleu |
| `transformers` | 4.30.2 | HuggingFace Transformers; provides DistilBERT for BERTScore and RoBERTa for AlignScore |
| `alignscore` | git (pinned commit `a0936d5`) | AlignScore NLI-based alignment scoring |
| `quickumls` | 1.4.2 | Fast UMLS concept matching for MEDCON |
| `spacy` | 3.4.4 | NLP tokenization pipeline for MEDCON |
| `en_ner_bc5cdr_md` | scispaCy 0.5.1 | Biomedical NER model (spaCy); loaded alongside QuickUMLS |
| `nltk` | 3.8.1 | `punkt` sentence tokenizer (used for ROUGE-Lsum sentence splitting) |
| `numpy` | 1.24.4 | Numerical aggregation (mean, etc.) across per-case scores |
| `lxml` | 5.3.1 | XML parsing for `archehr-qa.xml` data file |

### External Data Dependency

| Dependency | Required for | Setup |
|------------|-------------|-------|
| QuickUMLS data directory | Subtasks 1 and 3 (MEDCON scorer) | Requires a UMLS license; generated per instructions at [Georgetown-IR-Lab/QuickUMLS](https://github.com/Georgetown-IR-Lab/QuickUMLS) |

---

## Installation

```bash
pip install --no-cache-dir -r requirements.txt
```

The `alignscore` package is installed directly from a pinned Git commit:

```
alignscore @ git+https://github.com/yuh-zha/AlignScore@a0936d5afee642a46b22f6c02a163478447aa493
```

The `en_ner_bc5cdr_md` spaCy model is installed from an AI2 S3 URL:

```
https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_ner_bc5cdr_md-0.5.1.tar.gz
```

The NLTK `punkt` tokenizer data is downloaded at runtime on first use (`nltk.download("punkt", quiet=True)`).

---

## Data Formats

### Input Data File (`archehr-qa.xml`)

XML file containing one `<case>` element per case:

```xml
<annotations>
  <case id="121">
    <patient_narrative>...</patient_narrative>
    <!-- Subtask 1 only -->
    <clinician_question>Why was valve replacement surgery repeated?</clinician_question>
  </case>
  ...
</annotations>
```

- **Used by:** Subtask 1 (as the reference key), Subtask 3 (as the source for SARI)
- **Parsed with:** `lxml.etree`

### Key File (`archehr-qa_key.json`)

JSON array, one object per case:

```json
[
  {
    "case_id": "1",
    "clinician_answer_without_citations": "...",
    "clinician_answer_sentences": [
      {
        "id": "1",
        "text": "...",
        "citations": ["3", "5"]
      },
      ...
    ],
    "answers": [
      {
        "sentence_id": "1",
        "text": "...",
        "relevance": "essential"
      },
      {
        "sentence_id": "2",
        "text": "...",
        "relevance": "supplementary"
      },
      ...
    ]
  },
  ...
]
```

- **`clinician_answer_without_citations`** — Used by Subtask 3 as the reference answer.
- **`answers`** — Sentence-level relevance annotations used by Subtask 2 to build gold evidence sets; also used by Subtask 4 to enumerate valid evidence sentence IDs.
- **`clinician_answer_sentences`** — Answer sentence–to–citation mappings used by Subtask 4 as the reference alignments.

### Submission File (`submission.json`)

JSON array, one object per case. Format varies by subtask:

**Subtask 1:**
```json
[{"case_id": "1", "prediction": "Why was ERCP repeated?"}]
```

**Subtask 2:**
```json
[{"case_id": "1", "prediction": ["1", "5", "6"]}]
```

**Subtask 3:**
```json
[{"case_id": "1", "prediction": "ERCP was performed to relieve..."}]
```

**Subtask 4:**
```json
[{
  "case_id": "1",
  "prediction": [
    {"answer_id": "1", "evidence_id": ["3"]},
    {"answer_id": "2", "evidence_id": ["5", "6"]}
  ]
}]
```

### Output File (`scores.json`)

JSON object with metric names as keys and scores (0–100) as values, plus an `overall_score` key. Written to disk at the end of each scoring script.

---

## Scorer Module Architecture

Each scorer in `scorers/` follows a common interface:

```python
class XxxScorer:
    def __init__(self, ...):   # loads model/metric
    def compute_scores(self, references, predictions, ...):   # returns per-case scores
    def compute_overall_score(self, references, predictions, ...):  # returns scalar
```

### `RougeScorer` (`scorers/rouge_scorer.py`)

- **Library:** `evaluate.load("rouge")` (wraps `rouge_score` backend)
- **Variants computed:** `rouge1`, `rouge2`, `rougeL`, `rougeLsum`
- **Computation:** Iterates over pairs, calls `rouge.compute(references=[r], predictions=[p])` per pair, collects per-case scores, returns `{variant: np.mean(scores)}` dict.

### `BertScorer` (`scorers/bert_scorer.py`)

- **Library:** `evaluate.load("bertscore")` (wraps `bert_score` backend)
- **Model:** `distilbert-base-uncased`, layer 4
- **Computation:** Calls `bertscore.compute(references, predictions, ...)` in a single batched call (batch_size=8, 4 threads). Returns per-case F1 list; overall score is `np.mean(f1_scores)`.
- **Key parameters:** `rescale_with_baseline=True`, `idf=False`, `lang="en"`, `all_layers=False`

### `BleuScorer` (`scorers/bleu_scorer.py`)

- **Library:** `evaluate.load("bleu")` (wraps `sacrebleu` backend)
- **Computation:** Iterates over pairs, calls `bleu.compute(references=[[r]], predictions=[p])` per pair (single reference, single prediction). Returns `bleu["bleu"]` per case; overall score is `np.mean(scores)`.

### `SariScorer` (`scorers/sari_scorer.py`)

- **Library:** `evaluate.load("sari")` (HuggingFace SARI implementation)
- **Computation:** Iterates over (reference, prediction, source) triples; calls `sari.compute(sources=[s], predictions=[p], references=[[r]])` per triple. Returns `sari["sari"]` per case (already 0–100); overall score is `np.mean(scores)`.

### `MedconScorer` (`scorers/medcon_scorer.py`)

- **Libraries:** `quickumls.QuickUMLS`, `spacy` (model `en_ner_bc5cdr_md`)
- **Initialization:**
  - Loads `en_ner_bc5cdr_md` spaCy model (downloads `en_core_web_sm` if not present as a fallback check).
  - Instantiates `QuickUMLS` with `window=5`, `threshold=1.0`, `accepted_semtypes=<64 UMLS semantic types>`.
- **Concept matching:** For each text, `QuickUMLS.match(text, ignore_syntax=True)` returns a list of match groups; each match group contains candidate concept entries with `cui` (CUI) and `term` fields. Unique (term → CUI list) pairs are recorded.
- **Scoring:** Per-pair F1 over UMLS CUI overlap (see [EVALUATION_CRITERIA.md](EVALUATION_CRITERIA.md) for the formula). Returns `np.mean(scores)`.

### `AlignScorer` (`scorers/align_scorer.py`)

- **Library:** `alignscore` (installed from Git)
- **Model:** `AlignScore-base` (`roberta-base` backbone), loaded from HuggingFace checkpoint URL `yzha/AlignScore/AlignScore-base.ckpt`
- **Initialization:** `AlignScore(model="roberta-base", device=device, batch_size=8, ckpt_path=<url>, evaluation_mode="nli_sp")`
- **Computation:** `align_scorer.score(contexts=contexts, claims=claims)` processes all pairs in batches; returns a list of per-pair scores. Overall score is `np.mean(scores)`.
- **Device:** GPU (`cuda`) if available, else CPU; passed in from the calling script via `torch.device`.

---

## Execution Flow

### Common Steps Across All Subtasks

All four scoring scripts follow the same high-level pipeline:

1. **Argument parsing** — Parse CLI arguments (or use fixed Codabench paths).
2. **Device detection** — `torch.device("cuda" if torch.cuda.is_available() else "cpu")` (Subtasks 1 and 3 only, for neural models).
3. **Load submission** — Parse `submission.json`, validate format, apply word-count truncation if needed.
4. **Load reference key** — Parse the reference XML or JSON key file.
5. **Validate submission** — Ensure the set of `case_id`s in the submission matches the key exactly; also validate sentence IDs for Subtasks 2 and 4.
6. **Compute scores** — Call the scorer(s) appropriate for the subtask.
7. **Compute leaderboard** — Convert raw scores to 0–100 scale and compute `overall_score`.
8. **Save output** — Write `scores.json` to the specified output path.

### Run Modes

Each script supports two execution modes:

| Mode | Trigger | Path resolution |
|------|---------|-----------------|
| **Local / manual** | Default (no `--codabench` flag) | All paths supplied via CLI arguments |
| **Codabench** | `--codabench` flag | Fixed paths under `/app/input/ref`, `/app/input/res`, `/app/output/` |

An optional `--case_ids_to_score` argument (supporting individual IDs and hyphenated ranges, e.g., `1-3 5 7-9`) allows scoring a subset of cases.

---

### Subtask 1: Question Interpretation

**Script:** `scoring_subtask_1.py`

**CLI:**
```bash
python scoring_subtask_1.py \
    --submission_path submission.json \
    --key_path archehr-qa.xml \
    --quickumls_path quickumls/ \
    --out_file_path scores.json
```

**Execution steps:**

1. **Load submission** (`load_submission`): Parse JSON; strip and validate each prediction string; truncate to 15 words if needed.
2. **Load key** (`load_key`): Parse `archehr-qa.xml` with `lxml.etree`; extract `<clinician_question>` text per case into a `{case_id → reference_text}` dict.
3. **Validate**: Check that submission and key `case_id` sets match exactly.
4. **Align**: Build parallel `references` and `predictions` lists in matching order.
5. **Compute scores** (`compute_text_similarity_scores`): Instantiate and run all four scorers sequentially (ROUGE → BERTScore → MEDCON → AlignScore). Each scorer calls `compute_overall_score(references, predictions)`.
6. **Leaderboard** (`get_leaderboard`): Scale each score to 0–100; compute `overall_score = mean(alignscore, rougeLsum, medcon, bertscore)`.
7. **Write** `scores.json`.

**Scorers used:** `RougeScorer`, `BertScorer`, `MedconScorer`, `AlignScorer`

---

### Subtask 2: Evidence Identification

**Script:** `scoring_subtask_2.py`

**CLI:**
```bash
python scoring_subtask_2.py \
    --submission_path submission.json \
    --key_path archehr-qa_key.json \
    --out_file_path scores.json
```

**Execution steps:**

1. **Load submission** (`load_submission`): Parse JSON; validate that each prediction is a list of strings (sentence IDs).
2. **Load key** (`load_key`): Parse `archehr-qa_key.json`; for each case, read the `answers` array and build:
   - `strict_evidence`: set of sentence IDs with `relevance == "essential"`
   - `lenient_evidence`: set of sentence IDs with `relevance == "essential"` or `"supplementary"`
   - `valid_sentence_ids`: set of all sentence IDs in the note excerpt (for validation)
3. **Validate**: Check `case_id` set match; check that all predicted sentence IDs exist in `valid_sentence_ids`.
4. **Compute scores** (`compute_evidence_scores`): For each case:
   - **Strict**: compute P/R/F1 between `predicted` and `strict_gold`.
   - **Lenient**: filter `supplementary_only` sentences from `predicted`, then compute P/R/F1 of `lenient_predicted` vs. `strict_gold`.
   - Accumulate per-case values for macro averaging and running totals for micro averaging.
   - Compute micro P/R/F1 from pooled totals.
5. **Leaderboard** (`get_leaderboard`): Scale all scores to 0–100; set `overall_score = strict_micro_f1`.
6. **Write** `scores.json`.

**Scorers used:** None (all scoring is pure Python set operations using `numpy` for averaging)

---

### Subtask 3: Answer Generation

**Script:** `scoring_subtask_3.py`

**CLI:**
```bash
python scoring_subtask_3.py \
    --submission_path submission.json \
    --key_path archehr-qa_key.json \
    --data_path archehr-qa.xml \
    --quickumls_path quickumls/ \
    --out_file_path scores.json
```

**Execution steps:**

1. **Load submission** (`load_submission`): Parse JSON; truncate predictions to 75 words if needed.
2. **Load key** (`load_key`): Parse `archehr-qa_key.json`; extract `clinician_answer_without_citations` per case.
3. **Load sources** (`load_sources`): Parse `archehr-qa.xml` with `lxml.etree`; extract `<patient_narrative>` per case (used as the SARI source text).
4. **Validate**: Check `case_id` set match between submission and key.
5. **Align**: Build parallel `references`, `predictions`, and `sources` lists.
6. **Compute scores** (`compute_text_similarity_scores`): Run all six scorers sequentially:
   - `BleuScorer` → BLEU
   - `RougeScorer` → ROUGE-{1,2,L,Lsum}
   - `SariScorer` → SARI (receives `sources` as additional argument)
   - `BertScorer` → BERTScore
   - `MedconScorer` → MEDCON
   - `AlignScorer` → AlignScore
7. **Leaderboard** (`get_leaderboard`): Scale scores to 0–100 (SARI is already 0–100, skips multiplication); compute `overall_score = mean(bleu, rougeLsum, sari, bertscore, alignscore, medcon)`.
8. **Write** `scores.json`.

**Scorers used:** `BleuScorer`, `RougeScorer`, `SariScorer`, `BertScorer`, `MedconScorer`, `AlignScorer`

---

### Subtask 4: Evidence Alignment

**Script:** `scoring_subtask_4.py`

**CLI:**
```bash
python scoring_subtask_4.py \
    --submission_path submission.json \
    --key_path archehr-qa_key.json \
    --out_file_path scores.json
```

**Execution steps:**

1. **Load submission** (`load_submission`): Parse JSON; validate that each prediction is a list of alignment objects; each object must have a string `answer_id` and a list of string `evidence_id` values.
2. **Load key** (`load_key`): Parse `archehr-qa_key.json`; for each case, build:
   - `alignments`: set of `(answer_sent_id, evidence_id)` tuples from `clinician_answer_sentences[*].citations`
   - `valid_answer_ids`: set of answer sentence IDs from `clinician_answer_sentences`
   - `valid_evidence_ids`: set of note excerpt sentence IDs from `answers`
3. **Validate**: Check `case_id` set match; check that all predicted `answer_id` and `evidence_id` values exist in their respective valid sets.
4. **Compute scores** (`compute_alignment_scores`): For each case:
   - Convert prediction to a flat set of `(answer_id, evidence_id)` tuples.
   - Compute true positives as intersection with gold alignment set.
   - Accumulate per-case P/R/F1 (for macro averaging) and running totals (for micro averaging).
   - Compute micro P/R/F1 from pooled totals.
5. **Leaderboard** (`get_leaderboard`): Scale all scores to 0–100; set `overall_score = micro_f1`.
6. **Write** `scores.json`.

**Scorers used:** None (all scoring is pure Python set operations using `numpy` for averaging)

---

## Output Format

All four scripts write a flat JSON object to `scores.json`. Example outputs:

**Subtask 1:**
```json
{
  "rouge1": 45.21,
  "rouge2": 22.10,
  "rougeL": 38.50,
  "rougeLsum": 38.60,
  "bertscore": 61.30,
  "medcon": 55.00,
  "alignscore": 48.75,
  "overall_score": 50.91
}
```

**Subtask 2:**
```json
{
  "strict_macro_precision": 72.00,
  "strict_macro_recall": 68.50,
  "strict_macro_f1": 70.20,
  "strict_micro_precision": 74.10,
  "strict_micro_recall": 70.00,
  "strict_micro_f1": 72.00,
  "lenient_macro_precision": 80.00,
  "lenient_macro_recall": 75.00,
  "lenient_macro_f1": 77.40,
  "lenient_micro_precision": 81.00,
  "lenient_micro_recall": 76.00,
  "lenient_micro_f1": 78.40,
  "overall_score": 72.00
}
```

**Subtask 3:**
```json
{
  "bleu": 12.50,
  "rouge1": 48.00,
  "rouge2": 25.00,
  "rougeL": 40.00,
  "rougeLsum": 40.10,
  "sari": 38.20,
  "bertscore": 62.00,
  "medcon": 58.00,
  "alignscore": 52.00,
  "overall_score": 43.80
}
```

**Subtask 4:**
```json
{
  "micro_precision": 68.00,
  "micro_recall": 65.00,
  "micro_f1": 66.47,
  "macro_precision": 70.00,
  "macro_recall": 67.00,
  "macro_f1": 68.47,
  "overall_score": 66.47
}
```

---

## Performance Considerations

- **Neural models** (BERTScore, AlignScore) are the computational bottleneck. GPU acceleration via CUDA is strongly recommended for large test sets.
- All neural scoring scripts auto-detect CUDA availability: `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
- BERTScore and AlignScore are instantiated once per scoring run and process all pairs in batches (batch_size=8).
- MEDCON requires a local QuickUMLS data directory built from UMLS (license required); it is not available in the Codabench environment without this setup.
- Subtasks 2 and 4 require no neural models and run entirely on CPU using Python set operations.
