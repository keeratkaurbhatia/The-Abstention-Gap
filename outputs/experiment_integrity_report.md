# Experiment Integrity Report

Generated: 2026-06-23T08:26:05.963706+00:00

Status: PASS

This report is generated from local validation reports, run metadata,
metrics files, prediction files, and submission audit outputs. It is meant
to make experimental hygiene visible for paper review.

## Dataset Validation

| Dataset | Raw rows | Deduplicated rows | Removed | Empty after dedup | Duplicates after dedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEDE clear | 6340 | 6337 | 3 | 0 | 0 |
| HC3 | 85431 | 79330 | 6101 | 0 | 0 |
| GEDE+HC3 combined | 91771 | 85667 | 6104 | 0 | 0 |

## Experiment Runs

| Setting | Task | Train | Validation | Test / Holdout | Calibration | Models |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Within-GEDE | within | 4118 | 951 | 1268 | sigmoid | word_logreg, char_logreg, hybrid_logreg, nb |
| Within-GEDE seed 7 | within | 4118 | 951 | 1268 | sigmoid | word_logreg |
| Within-GEDE seed 13 | within | 4118 | 951 | 1268 | sigmoid | word_logreg |
| Within-GEDE seed 99 | within | 4118 | 951 | 1268 | sigmoid | word_logreg |
| Held-out BAWE | domain-shift | 2791 | 493 | 3053 | sigmoid | word_logreg, char_logreg, hybrid_logreg, nb |
| Held-out argument-annotated-essays | domain-shift | 3075 | 543 | 2719 | sigmoid | word_logreg, char_logreg, hybrid_logreg, nb |
| Held-out persuade | domain-shift | 4906 | 866 | 565 | sigmoid | word_logreg, char_logreg, hybrid_logreg, nb |
| GEDE -> HC3 | domain-shift | 5386 | 951 | 79330 | sigmoid | word_logreg, char_logreg, nb |
| HC3 -> GEDE | domain-shift | 67430 | 11900 | 6337 | sigmoid | word_logreg, char_logreg, nb |
| Mixed-contribution holdout | scoring-only |  |  | 7279 | sigmoid | word_logreg, char_logreg, hybrid_logreg |

## Checks

All 129 checks passed.

## Integrity Boundaries

- Transformer metrics are included only after a real Colab output zip is imported and validated.
- It checks row-count consistency, duplicate cleanup, prediction file consistency, and passing claim/audit reports.
- It does not claim deployment readiness or novelty beyond the measured evidence.
