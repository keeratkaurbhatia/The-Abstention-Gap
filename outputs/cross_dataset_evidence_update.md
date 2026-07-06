# Cross-Dataset Evidence Update

Date: 2026-06-22

## Why This Step Matters

GEDE-only results were useful but could still be criticized as single-dataset
evaluation. HC3 was added as a second public dataset to test whether the
detector behavior transfers outside GEDE.

HC3 was fetched from the official Hugging Face dataset rows API after cloning
the official HC3 repository metadata. The local Python certificate store failed,
so the fetch was completed with SSL verification disabled and recorded in the
fetch summary. The raw HC3 data is not intended for redistribution.

## HC3 Dataset Validation

Combined HC3 file:

`work/data/processed/hc3_all_flattened.csv`

Validation report:

`work/results/hc3_validation.json`

After exact-text deduplication:

- Rows: 79,330
- Human: 53,086
- ChatGPT: 26,244
- Empty texts: 0
- Exact duplicates removed: 6,101
- Domains: reddit_eli5, finance, open_qa, medicine, wiki_csai

## Cross-Dataset Runs

GEDE -> HC3:

`work/results/20260622T103321Z_cross_train_gede_test_hc3`

HC3 -> GEDE:

`work/results/20260622T103532Z_cross_train_hc3_test_gede`

Bootstrap CI tables:

- `outputs/paper_artifacts/tables/cross_gede_to_hc3_bootstrap_ci.csv`
- `outputs/paper_artifacts/tables/cross_hc3_to_gede_bootstrap_ci.csv`

## Key Results

### Train GEDE, Test HC3

Calibrated word TF-IDF logistic regression:

- F1: 0.2183, 95% CI [0.2129, 0.2238]
- ROC-AUC: 0.5660, 95% CI [0.5620, 0.5701]
- False-positive rate: 0.1530, 95% CI [0.1499, 0.1562]
- False-negative rate: 0.8395, 95% CI [0.8347, 0.8437]

Calibrated Complement Naive Bayes:

- F1: 0.0858, 95% CI [0.0810, 0.0901]
- ROC-AUC: 0.8330, 95% CI [0.8299, 0.8361]
- False-positive rate: 0.0013, 95% CI [0.0010, 0.0016]
- False-negative rate: 0.9551, 95% CI [0.9527, 0.9577]

Interpretation: GEDE-trained models do not transfer reliably to HC3. Some
models avoid false positives only by missing almost all generated text.

### Train HC3, Test GEDE

Calibrated word TF-IDF logistic regression:

- F1: 0.8367, 95% CI [0.8292, 0.8440]
- ROC-AUC: 0.7941, 95% CI [0.7768, 0.8102]
- False-positive rate: 0.3165, 95% CI [0.2907, 0.3422]
- False-negative rate: 0.2424, 95% CI [0.2323, 0.2545]

Calibrated Complement Naive Bayes:

- F1: 0.9241, 95% CI [0.9182, 0.9289]
- ROC-AUC: 0.9649, 95% CI [0.9600, 0.9694]
- False-positive rate: 0.0679, 95% CI [0.0515, 0.0851]
- False-negative rate: 0.1313, 95% CI [0.1230, 0.1399]

Interpretation: HC3 transfers to GEDE better than GEDE transfers to HC3, but
false-positive control remains model-dependent.

## Research Implication

The paper is now stronger than a GEDE-only calibration paper.

Updated central claim:

> AI-generated writing detectors can look strong inside one benchmark, but
> cross-dataset transfer exposes severe failures. For education-facing use,
> reporting F1/ROC-AUC is insufficient; false-positive risk, calibration,
> abstention, and dataset shift must be measured explicitly.

This is a better acceptance story than a plain "AI text detector" paper because
it now has:

- one education-focused dataset;
- one broader QA benchmark;
- within-dataset, leave-one-domain-out, and cross-dataset tests;
- confidence intervals;
- abstention tradeoffs;
- mixed-contribution holdout analysis.

## Remaining Gap

The earlier transformer gap has been closed with an imported, dataset-validated
DistilBERT Colab baseline. The remaining gap is submission-specific: the venue
CFP/template, author details, final PDF rendering, and similarity/format check.

Recommended next step:

Use the current manuscript and evidence package for faculty/venue review, then
render the final PDF after the official template and author information are
confirmed.
