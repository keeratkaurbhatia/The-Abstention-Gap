# Within-GEDE Seed Stability

This file is generated from saved within-GEDE word-logistic-regression runs.
It checks whether the primary random split is an isolated result.

## Per-Seed Metrics

| Seed | F1 | ROC-AUC | FPR | FNR | Brier | ECE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 0.9963 | 0.9998 | 0.0328 | 0.0018 | 0.0048 | 0.0103 |
| 13 | 0.9963 | 0.9996 | 0.0219 | 0.0037 | 0.0055 | 0.0067 |
| 42 | 0.9945 | 0.9996 | 0.0492 | 0.0028 | 0.0068 | 0.0086 |
| 99 | 0.9958 | 0.9993 | 0.0055 | 0.0074 | 0.0071 | 0.0095 |

## Metric Ranges

| Metric | Min | Max | Mean | Std |
| --- | ---: | ---: | ---: | ---: |
| f1 | 0.9945 | 0.9963 | 0.9957 | 0.0007 |
| roc_auc | 0.9993 | 0.9998 | 0.9996 | 0.0002 |
| false_positive_rate | 0.0055 | 0.0492 | 0.0273 | 0.0159 |
| false_negative_rate | 0.0018 | 0.0074 | 0.0039 | 0.0021 |
| brier | 0.0048 | 0.0071 | 0.0061 | 0.0009 |
| ece_10 | 0.0067 | 0.0103 | 0.0088 | 0.0013 |

Interpretation: within-GEDE F1 and ROC-AUC are stable across these four
random seeds, while false-positive rate still varies enough to justify
reporting risk metrics rather than only aggregate F1.
