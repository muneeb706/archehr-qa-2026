# ArchEHR-QA 2026 — Evaluation Criteria

This document describes the evaluation criteria for each of the four ArchEHR-QA 2026 subtasks at the **algorithmic level**: what metrics are used, exactly what each metric measures, and the precise evaluation methodology applied.

---

## Task Overview

ArchEHR-QA 2026 is a shared task on grounded question answering from electronic health records (EHRs). Each case consists of a **patient narrative** (a lay-language question about an ICU stay) paired with a **clinical note excerpt** from the corresponding EHR. The four subtasks form a pipeline:

| Subtask | Task | Input | Output |
|---------|------|-------|--------|
| 1 | Question Interpretation | Patient narrative + clinical note excerpt | Clinician-interpreted question (≤ 15 words) |
| 2 | Evidence Identification | Patient narrative + clinical note excerpt | Set of sentence IDs from the note excerpt |
| 3 | Answer Generation | Patient narrative + clinical note excerpt | Clinician-authored answer (≤ 75 words) |
| 4 | Evidence Alignment | Clinician answer + clinical note excerpt | Mapping from each answer sentence to supporting note sentences |

---

## Subtask 1: Question Interpretation

### Goal

Given a patient's informal, lay-language narrative about a hospital encounter, generate the concise clinical question a clinician would interpret as the core information need — in **at most 15 words**.

### Metrics

Four complementary metrics are computed. All are **macro-averaged** across cases (each case contributes equally), and all are reported on a 0–100 scale.

---

#### 1.1 ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

**What it measures:** Lexical surface overlap between the predicted question and the reference clinician-interpreted question, using n-gram matching.

Four ROUGE variants are computed:

| Variant | Unit of match | Description |
|---------|---------------|-------------|
| ROUGE-1 | Unigrams | Fraction of reference unigrams present in the prediction (recall-oriented F1) |
| ROUGE-2 | Bigrams | Fraction of reference bigrams present in the prediction |
| ROUGE-L | Longest Common Subsequence (LCS) per sentence | Measures in-order word overlap without requiring contiguous spans |
| ROUGE-Lsum | LCS across all sentences treated as a summary | Appropriate for multi-sentence outputs; ROUGE-Lsum is used as the representative ROUGE score in the overall score computation |

**Methodology:**

For each case independently, ROUGE F1 is computed between the prediction and the single reference. The per-case score for each ROUGE variant is then **macro-averaged** across all cases:

$$\text{ROUGE-X} = \frac{1}{N} \sum_{i=1}^{N} \text{ROUGE-X}(r_i, p_i)$$

where $r_i$ is the reference and $p_i$ is the prediction for case $i$.

If a prediction exceeds 15 words, it is **truncated** to the first 15 words before scoring.

---

#### 1.2 BERTScore

**What it measures:** Semantic similarity between the predicted question and the reference, computed by comparing contextual token embeddings rather than surface forms. This captures paraphrase and synonym relationships that ROUGE misses.

**Methodology:**

1. Both the prediction and the reference are tokenized and encoded using **DistilBERT-base-uncased** (layer 4 representations).
2. For each token in the reference, the maximum cosine similarity to any token in the prediction is computed (recall). The symmetric operation is computed for precision.
3. The F1 of precision and recall is the per-pair score.
4. Scores are **rescaled with a baseline** to improve interpretability (baseline rescaling is applied; `rescale_with_baseline=True` with the default English baseline).
5. The per-case F1 scores are **macro-averaged** across all cases.

$$\text{BERTScore} = \frac{1}{N} \sum_{i=1}^{N} F_1^{\text{BERT}}(r_i, p_i)$$

**Model configuration:**
- Model: `distilbert-base-uncased`
- Layer: 4 (out of 6 total)
- IDF weighting: disabled
- Batch size: 8

---

#### 1.3 MEDCON (Medical Concept Overlap)

**What it measures:** Overlap of **UMLS (Unified Medical Language System) medical concepts** between the predicted and reference questions. This captures clinical terminology accuracy that purely lexical or embedding-based metrics miss.

**Methodology:**

1. **Concept extraction:** For each text (prediction and reference), QuickUMLS is used to map spans to UMLS Concept Unique Identifiers (CUIs). QuickUMLS is configured with:
   - Window size: 5 tokens
   - Similarity threshold: 1.0 (exact string match to UMLS entries)
   - Accepted semantic types: 64 biomedical semantic types covering anatomy, chemicals, drugs, diseases, findings, procedures, and physiological processes (full list in `medcon_scorer.py`)
2. **Per-case F1:**
   - Let $C_r$ = set of unique medical concepts (by term) in the reference.
   - Let $C_p$ = set of unique medical concepts (by term) in the prediction.
   - True positives ($TP$): concepts in $C_r$ whose CUIs have any overlap with CUIs of concepts in $C_p$.
   - $\text{Precision} = TP / |C_p|$
   - $\text{Recall} = TP / |C_r|$
   - $F_1 = 2 \cdot \text{Precision} \cdot \text{Recall} / (\text{Precision} + \text{Recall})$
   - Returns 0 on zero-division.
3. Per-case F1 scores are **macro-averaged** across all cases.

**NLP model:** spaCy `en_ner_bc5cdr_md` (BC5CDR biomedical NER model, scispaCy v0.5.1) is loaded alongside QuickUMLS for tokenization, although UMLS matching is the primary concept extraction path.

---

#### 1.4 AlignScore

**What it measures:** Factual consistency and semantic alignment between the reference and the prediction, using a Natural Language Inference (NLI)-based scoring model trained on alignment tasks. It measures whether the content of the prediction is supported by the reference (and vice versa), going beyond lexical overlap to evaluate meaning-level faithfulness.

**Methodology:**

1. The reference is treated as the **context** and the prediction as the **claim** (and the AlignScore model scores whether the claim is entailed by / aligned with the context).
2. Alignment scores are computed using the **AlignScore-base** model (RoBERTa-base backbone fine-tuned on a mixture of NLI, fact-checking, and summarization alignment tasks) in `nli_sp` evaluation mode.
3. The per-case score is a continuous value in [0, 1].
4. Per-case scores are **macro-averaged** across all cases.

**Model configuration:**
- Backbone: `roberta-base`
- Checkpoint: `AlignScore-base.ckpt` (from `yzha/AlignScore` on HuggingFace)
- Evaluation mode: `nli_sp` (NLI + sentence pair)
- Batch size: 8

---

#### 1.5 Overall Score

The overall leaderboard score is the **arithmetic mean of four component scores** (all on the 0–100 scale):

$$\text{Overall} = \frac{\text{AlignScore} + \text{ROUGE-Lsum} + \text{MEDCON} + \text{BERTScore}}{4}$$

This ensures that the overall score reflects lexical overlap (ROUGE-Lsum), semantic similarity (BERTScore), clinical concept accuracy (MEDCON), and factual alignment (AlignScore) equally.

---

## Subtask 2: Evidence Identification

### Goal

Given the clinical note excerpt for a case, identify the subset of sentences (by sentence ID) that serve as evidence for answering the patient's question.

Each sentence in the note excerpt is annotated with one of three relevance labels:
- **Essential** (`essential`): The sentence is necessary to answer the question.
- **Supplementary** (`supplementary`): The sentence provides helpful but not strictly necessary context.
- **Not relevant** (`not-relevant`): The sentence is unrelated to the question.

Systems predict a list of sentence IDs. The evaluation is performed under two conditions: **strict** and **lenient**.

### Metrics

All metrics are Precision, Recall, and F1 on the set of predicted sentence IDs. Both **macro-averaged** (per-case then averaged) and **micro-averaged** (pooled across all cases) variants are reported.

---

#### 2.1 Strict Evaluation

**What it measures:** Whether the predicted sentence set exactly matches the set of *essential* sentences, penalizing both over-prediction (including supplementary sentences) and under-prediction (missing essential sentences).

**Gold set:** $G_{\text{strict}} = \{\text{sentence IDs with relevance} = \text{essential}\}$

**Per-case metrics:**

$$\text{Precision} = \frac{|P \cap G_{\text{strict}}|}{|P|}$$

$$\text{Recall} = \frac{|P \cap G_{\text{strict}}|}{|G_{\text{strict}}|}$$

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

where $P$ is the predicted set of sentence IDs.

Edge cases: If both $P$ and $G_{\text{strict}}$ are empty, all three metrics are 1.0. If only one is empty, all three are 0.0.

---

#### 2.2 Lenient Evaluation

**What it measures:** Whether the predicted sentence set covers the essential sentences, without penalizing predictions that include supplementary sentences. Supplementary sentences are considered acceptable inclusions.

**Methodology:**

The lenient evaluation **removes supplementary-only predictions** from the predicted set before computing scores against the strict gold (essential-only):

$$P_{\text{lenient}} = P \setminus S$$

where $S = G_{\text{lenient}} \setminus G_{\text{strict}}$ is the set of supplementary-only sentence IDs.

Metrics are then:

$$\text{Precision}_{\text{lenient}} = \frac{|P_{\text{lenient}} \cap G_{\text{strict}}|}{|P_{\text{lenient}}|}$$

$$\text{Recall}_{\text{lenient}} = \frac{|P_{\text{lenient}} \cap G_{\text{strict}}|}{|G_{\text{strict}}|}$$

This means a prediction of a supplementary sentence is neither counted as a true positive nor a false positive — it is effectively ignored. Recall is still computed against the essential-only gold, so essential sentences must still be found.

---

#### 2.3 Macro vs. Micro Averaging

Both strict and lenient evaluations produce two averaging modes:

**Macro-averaged:** Per-case P, R, F1 are computed, then averaged across all $N$ cases:
$$\text{Macro-F1} = \frac{1}{N} \sum_{i=1}^{N} F_1^{(i)}$$

**Micro-averaged:** Counts are pooled across all cases before computing P, R, F1:
$$\text{Micro-Precision} = \frac{\sum_i TP_i}{\sum_i |P_i|}$$
$$\text{Micro-Recall} = \frac{\sum_i TP_i}{\sum_i |G_i|}$$
$$\text{Micro-F1} = \frac{2 \cdot \text{Micro-P} \cdot \text{Micro-R}}{\text{Micro-P} + \text{Micro-R}}$$

Micro-averaging gives more weight to cases with more sentences (larger cases have greater influence).

---

#### 2.4 Overall Score

$$\text{Overall} = \text{Strict Micro-F1}$$

The strict micro-F1 is the primary leaderboard score. It is the most demanding measure: it requires covering all essential sentences precisely, computed at the corpus level.

---

## Subtask 3: Answer Generation

### Goal

Given the patient narrative and clinical note excerpt, generate a concise, clinician-quality answer to the patient's question in **at most 75 words**.

The reference answer is the `clinician_answer_without_citations` field — the verbatim clinician-authored answer with citation markers removed.

### Metrics

Six metrics are computed. All are **macro-averaged** across cases (except SARI which is computed per-pair then averaged), and all are reported on a 0–100 scale (SARI is already in [0, 100]).

---

#### 3.1 BLEU (Bilingual Evaluation Understudy)

**What it measures:** Precision of n-gram matches between the predicted answer and the reference, with a **brevity penalty** for predictions shorter than the reference. Originally designed for machine translation; rewards exact phrase reuse from the reference.

**Methodology:**

For each case, BLEU is computed against a **single reference** using the standard corpus-level BLEU formula (n-grams up to order 4, geometric mean of modified precisions, brevity penalty applied):

$$\text{BLEU} = BP \cdot \exp\left(\sum_{n=1}^{4} w_n \log p_n\right)$$

where $p_n$ is modified n-gram precision for order $n$, $w_n = 1/4$, and $BP$ is the brevity penalty.

Per-case BLEU scores are **macro-averaged** across all cases. If a prediction exceeds 75 words, it is truncated to 75 words before scoring.

---

#### 3.2 ROUGE

**What it measures:** Same as Subtask 1 ROUGE — lexical n-gram and sequence overlap. Four variants computed: ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum. ROUGE-Lsum is used in the overall score computation.

**Methodology:** Identical to Subtask 1 ROUGE. Per-pair computation, then macro-averaged.

---

#### 3.3 SARI (System Output Against References and against Input)

**What it measures:** Quality of text **simplification and rewriting** relative to both the source (patient question) and the reference answer. SARI rewards words that are correctly added (compared to source), correctly kept, and correctly deleted — making it uniquely sensitive to the transformation from lay question to clinical answer.

SARI is particularly relevant here because the answer should reuse key clinical content from the note (measured by keep/add operations) while dropping irrelevant patient phrasing.

**Methodology:**

For each case, SARI is computed using three components:

- **Add score:** F1 of n-grams in the prediction but not in the source, compared to those in the reference but not in the source.
- **Keep score:** F1 of n-grams that appear in both the source and the prediction, compared to those in both the source and the reference.
- **Delete score:** Precision of n-grams in the source that are deleted in the prediction, compared to those in the source but not in the reference.

$$\text{SARI} = \frac{1}{3}\left(\text{Add} + \text{Keep} + \text{Delete}\right)$$

The **source** for SARI is the **patient narrative** (the raw lay question). The reference is the clinician answer. Per-case SARI scores (already in [0, 100]) are **macro-averaged** across all cases.

---

#### 3.4 BERTScore

**What it measures:** Semantic similarity between predicted and reference answers using contextual embeddings. Captures paraphrase and meaning equivalence beyond surface overlap.

**Methodology:** Identical to Subtask 1 BERTScore configuration (DistilBERT-base-uncased, layer 4, baseline rescaling, macro-averaged F1).

---

#### 3.5 MEDCON

**What it measures:** Overlap of UMLS medical concepts between the predicted and reference answers. Ensures the answer contains clinically accurate and complete medical terminology.

**Methodology:** Identical to Subtask 1 MEDCON configuration (QuickUMLS, window=5, threshold=1.0, 64 biomedical semantic types, macro-averaged F1).

---

#### 3.6 AlignScore

**What it measures:** Factual consistency and semantic alignment. Measures whether the predicted answer is factually supported by and aligned with the reference answer.

**Methodology:** Identical to Subtask 1 AlignScore configuration (AlignScore-base, RoBERTa-base, `nli_sp` mode, macro-averaged).

---

#### 3.7 Overall Score

The overall leaderboard score is the **arithmetic mean of all six component scores** (all on the 0–100 scale):

$$\text{Overall} = \frac{\text{BLEU} + \text{ROUGE-Lsum} + \text{SARI} + \text{BERTScore} + \text{AlignScore} + \text{MEDCON}}{6}$$

This balances: n-gram precision (BLEU), n-gram recall (ROUGE-Lsum), rewriting quality (SARI), semantic similarity (BERTScore), factual alignment (AlignScore), and clinical concept accuracy (MEDCON).

---

## Subtask 4: Evidence Alignment

### Goal

Given the clinician-authored answer (split into sentences) and the clinical note excerpt (split into sentences), identify which note excerpt sentences **support** each answer sentence. The prediction is a mapping from each answer sentence ID to a list of supporting evidence sentence IDs.

The reference alignments are the citation annotations on the clinician answer sentences: each clinician answer sentence is paired with the sentence IDs it cites.

### Metrics

Evaluation is performed on the set of **(answer_id, evidence_id) pairs**. Both **micro-averaged** and **macro-averaged** Precision, Recall, and F1 are reported.

---

#### 4.1 Alignment Pair Set Representation

Each submission is converted into a flat set of pairs:

$$P = \{(a_j, e_k) \mid a_j \in \text{predicted answer sentences},\ e_k \in \text{predicted evidence for } a_j\}$$

The reference gold set is:

$$G = \{(a_j, e_k) \mid a_j \in \text{answer sentences},\ e_k \in \text{citations for } a_j\}$$

---

#### 4.2 Per-Case Precision, Recall, and F1

For each case:

$$\text{Precision} = \frac{|P \cap G|}{|P|}$$

$$\text{Recall} = \frac{|P \cap G|}{|G|}$$

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

If $|P| = 0$, precision is 0. If $|G| = 0$, recall is 0. If both are 0, F1 is 0.

---

#### 4.3 Macro vs. Micro Averaging

**Macro-averaged:** Per-case P, R, F1 are computed, then averaged across all $N$ cases:
$$\text{Macro-F1} = \frac{1}{N} \sum_{i=1}^{N} F_1^{(i)}$$

**Micro-averaged:** Alignment pair counts are pooled across all cases:
$$\text{Micro-Precision} = \frac{\sum_i |P_i \cap G_i|}{\sum_i |P_i|}$$
$$\text{Micro-Recall} = \frac{\sum_i |P_i \cap G_i|}{\sum_i |G_i|}$$
$$\text{Micro-F1} = \frac{2 \cdot \text{Micro-P} \cdot \text{Micro-R}}{\text{Micro-P} + \text{Micro-R}}$$

---

#### 4.4 Overall Score

$$\text{Overall} = \text{Micro-F1}$$

The micro-F1 on alignment pairs is the primary leaderboard score. It gives proportional weight to cases with more alignment pairs (longer answers with more citations have greater influence on the corpus-level score).

---

## Summary Table

| Subtask | Metrics | Overall Score Formula |
|---------|---------|----------------------|
| 1: Question Interpretation | ROUGE-{1,2,L,Lsum}, BERTScore, MEDCON, AlignScore (all macro-avg) | Mean(AlignScore, ROUGE-Lsum, MEDCON, BERTScore) |
| 2: Evidence Identification | Strict/Lenient × Macro/Micro × P/R/F1 | Strict Micro-F1 |
| 3: Answer Generation | BLEU, ROUGE-{1,2,L,Lsum}, SARI, BERTScore, MEDCON, AlignScore (all macro-avg) | Mean(BLEU, ROUGE-Lsum, SARI, BERTScore, AlignScore, MEDCON) |
| 4: Evidence Alignment | Macro/Micro × P/R/F1 on alignment pairs | Micro-F1 |
