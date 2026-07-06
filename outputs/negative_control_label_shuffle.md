# Shuffled-Label Negative Control

This file is generated from a real rerun of the within-GEDE split with
train and validation labels shuffled. Test labels are not shuffled. The
purpose is to check whether the pipeline still reports high scores when
the training signal is intentionally destroyed.

Source table: `outputs/paper_artifacts/tables/negative_control_label_shuffle.csv`
Metadata: `outputs/paper_artifacts/tables/negative_control_label_shuffle_metadata.json`

| Model | F1 | Bal. acc. | MCC | ROC-AUC | FPR | FNR | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| word_logreg | 0.9222 | 0.5000 | 0.0000 | 0.5458 | 1.0000 | 0.0000 | 0.1232 | 0.0036 |
| char_logreg | 0.9222 | 0.5000 | 0.0000 | 0.5253 | 1.0000 | 0.0000 | 0.1234 | 0.0034 |
| hybrid_logreg | 0.9222 | 0.5000 | 0.0000 | 0.5102 | 1.0000 | 0.0000 | 0.1235 | 0.0070 |
| nb | 0.9222 | 0.5000 | 0.0000 | 0.6829 | 1.0000 | 0.0000 | 0.1226 | 0.0448 |

Interpretation: this is a leakage and pipeline sanity check, not a
competitive baseline. The shuffled-label models mostly behave like an
all-positive classifier at the default threshold: F1 remains high because
the test split is class-imbalanced, while false-positive rate becomes
1.0000, balanced accuracy is 0.5000, and MCC is 0.0000. This is why
the paper reports ROC-AUC, FPR, FNR, calibration, and imbalance-aware
checks instead of treating F1 alone as sufficient.
