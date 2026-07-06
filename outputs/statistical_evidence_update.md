# Statistical Evidence Update

Date: 2026-06-22

This update is generated after adding bootstrap confidence intervals and
error-slice analysis from saved prediction files. No models were rerun for this
step.

## New Tables

- `outputs/paper_artifacts/tables/within_gede_clear_bootstrap_ci.csv`
- `outputs/paper_artifacts/tables/within_gede_clear_error_slices.csv`
- `outputs/paper_artifacts/tables/domainshift_bawe_bootstrap_ci.csv`
- `outputs/paper_artifacts/tables/domainshift_bawe_error_slices.csv`

## Key Confidence Intervals

Model: calibrated word TF-IDF logistic regression.

### Within-Dataset GEDE Split

- F1: 0.9945, 95% bootstrap CI [0.9911, 0.9975]
- ROC-AUC: 0.9996, 95% bootstrap CI [0.9992, 0.9999]
- False-positive rate: 0.0492, 95% bootstrap CI [0.0179, 0.0836]

### Held-Out BAWE Domain Shift

- F1: 0.9759, 95% bootstrap CI [0.9721, 0.9801]
- ROC-AUC: 0.9964, 95% bootstrap CI [0.9946, 0.9978]
- False-positive rate: 0.2847, 95% bootstrap CI [0.2400, 0.3268]

## Interpretation

The false-positive risk under BAWE domain shift is not a small random artifact.
Even the lower bootstrap bound is about 0.24. That makes the paper's core
argument stronger:

> Aggregate detector quality remains high, but education-facing false-positive
> risk can become unacceptable under domain shift.

## Error Slices

For held-out BAWE, false positives vary by length bin:

- `(119.999, 291.0]`: false-positive rate 0.3289
- `(291.0, 304.0]`: false-positive rate 0.3719
- `(304.0, 316.0]`: false-positive rate 0.2128
- `(316.0, 426.0]`: false-positive rate 0.2778

This suggests the result is not confined to a single obvious text-length slice.

## Current Research Decision

The current evidence is strong enough to continue toward a student-friendly
indexed submission. A real DistilBERT Colab baseline has now been imported and
validated, so the remaining work is submission-specific rather than experimental.

Recommended next step:

1. Confirm the official venue CFP/template, page limit, proceedings path, and
   indexing claims.
2. Replace author and affiliation placeholders, then render the final PDF.
3. Keep the paper framed around education-facing calibration and abstention,
   not universal AI-text detection.
