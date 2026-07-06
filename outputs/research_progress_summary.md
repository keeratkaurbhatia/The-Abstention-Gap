# Research Progress Summary

Date: 2026-06-22

## Current Topic

**When Should AI-Generated Text Detectors Abstain? A Calibration-Aware Study in Educational Writing**

This is an empirical AI/ML paper, not a review paper.

## Implementation Status

Built a reproducible experiment scaffold with:

- GEDE dataset preparation from the authors' SQLite database.
- Official AAE import completed to fill missing human essays.
- Duplicate/empty-text validation.
- Word TF-IDF, character TF-IDF, hybrid TF-IDF + stylometric, and Naive Bayes baselines.
- Validation-set sigmoid calibration.
- Accuracy, precision, recall, F1, ROC-AUC, Brier score, ECE, false-positive rate, and abstention curves.
- Mixed-contribution holdout scoring without forcing ambiguous labels.

## Real Dataset Used

Primary dataset: GEDE, exported from:

`work/external/gede/database/database.db`

Clean binary dataset:

`work/data/processed/gede_clear_human_vs_generated.csv`

Validation report:

`work/results/gede_clear_validation.json`

After deduplication:

- Rows: 6,337
- Human: 913
- Generated: 5,424
- Empty texts: 0
- Exact duplicates removed: 3
- Domains: BAWE, argument-annotated-essays, persuade

## Initial Measured Results

These are actual script outputs, not estimated or fabricated metrics.

### Within-Dataset Baseline

Run directory:

`work/results/20260622T100054Z_gede_clear_within_baseline`

Best simple baseline by balanced usefulness:

`word_logreg`, calibrated sigmoid:

- Accuracy: 0.9905
- F1: 0.9945
- ROC-AUC: 0.9996
- Brier score: 0.0068
- ECE-10: 0.0086
- False-positive rate: 0.0492

Abstention on the same run:

- At confidence >= 0.80: coverage 0.9708, false-positive rate 0.0064
- At confidence >= 0.95: coverage 0.9377, false-positive rate 0.0000

Interpretation: abstention can sharply reduce false positives in the within-dataset setting.

### Domain-Shift Results

Leave-one-dataset-out results show why this paper is more research-worthy than a plain accuracy paper.

`word_logreg`, calibrated sigmoid:

| Held-out test domain | Accuracy | F1 | ROC-AUC | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| BAWE | 0.9577 | 0.9759 | 0.9964 | 0.2847 |
| argument-annotated-essays | 0.9941 | 0.9965 | 0.9997 | 0.0125 |
| persuade | 0.9593 | 0.9760 | 0.9989 | 0.0000 |

Important finding: even when F1 and ROC-AUC stay high, false-positive risk can become unacceptable under domain shift, especially on BAWE.

Extended abstention on held-out BAWE:

- Confidence >= 0.95: coverage 0.8457, false-positive rate 0.0612
- Confidence >= 0.97: coverage 0.8094, false-positive rate 0.0411
- Confidence >= 0.99: coverage 0.6695, false-positive rate 0.0000

Interpretation: stricter abstention can control false positives, but at a large coverage cost.

### Mixed-Contribution Holdout

Run directory:

`work/results/20260622T100315Z_gede_mixed_holdout_scores`

These rows are not treated as ordinary ground-truth binary labels. They are scored to study detector behavior on gray-zone student/LLM collaboration.

`word_logreg`, calibrated sigmoid:

| Contribution level | Rows | Mean AI probability | Percent predicted AI |
| --- | ---: | ---: | ---: |
| Improved-Human | 1,832 | 0.4184 | 0.4012 |
| Rewrite-Human | 1,832 | 0.8374 | 0.8810 |
| Humanize | 1,783 | 0.6867 | 0.7190 |
| Rewrite-LLM | 1,832 | 0.9935 | 0.9956 |

Interpretation: contribution level matters a lot. This supports a paper angle around uncertainty, false-positive risk, and abstention rather than direct accusation.

## Current Research Verdict

This topic passes the quality gate.

The strongest paper claim is not "we detect AI text with high accuracy." The stronger claim is:

> High aggregate detector performance hides education-relevant risk: false-positive rates can increase under domain shift, and abstention reduces risk only by sacrificing coverage.

## Next Steps

1. Add a stronger transformer baseline in Colab or local CPU-limited mode.
2. Add plots:
   - reliability diagrams
   - abstention vs false-positive rate
   - domain-shift comparison bars
   - mixed-contribution probability distributions
3. Add a second dataset such as HC3 or RAID subset if access is practical.
4. Decide target venue category: IEEE, Springer, or Scopus-indexed conference.
5. Draft paper outline after confirming the venue/page limit.

## Where User Input Is Needed

Immediate questions:

1. Are you okay with GEDE's non-commercial Creative Commons dataset license for university research?
2. Do you want us to keep this as an education/NLP paper, or frame it as broader trustworthy AI?
3. Should we prioritize IEEE or Springer first?

