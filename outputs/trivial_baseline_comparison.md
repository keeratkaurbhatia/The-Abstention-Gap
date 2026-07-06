# Trivial Baseline Comparison

This file is generated from saved test labels and calibrated metric tables.
It checks whether the reported primary models improve over simple class-prior baselines.

| Setting | Model | n | Positive rate | Accuracy | F1 | FPR | FNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | majority_class | 1268 | 0.8557 | 0.8557 | 0.9222 | 1.0000 | 0.0000 |
| Within-GEDE | word_logreg | 1268 | 0.8557 | 0.9905 | 0.9945 | 0.0492 | 0.0028 |
| Held-out BAWE | majority_class | 3053 | 0.8562 | 0.8562 | 0.9225 | 1.0000 | 0.0000 |
| Held-out BAWE | word_logreg | 3053 | 0.8562 | 0.9577 | 0.9759 | 0.2847 | 0.0015 |
| GEDE -> HC3 | majority_class | 79330 | 0.3308 | 0.6692 | 0.0000 | 0.0000 | 1.0000 |
| GEDE -> HC3 | word_logreg | 79330 | 0.3308 | 0.6199 | 0.2183 | 0.1530 | 0.8395 |
| HC3 -> GEDE | majority_class | 6337 | 0.8559 | 0.8559 | 0.9224 | 1.0000 | 0.0000 |
| HC3 -> GEDE | nb | 6337 | 0.8559 | 0.8779 | 0.9241 | 0.0679 | 0.1313 |

Interpretation:

- Majority-class baselines expose class imbalance and are not competitive with within-GEDE performance.
- GEDE -> HC3 is weak enough that the primary model's F1 is low, but it still differs from an always-human HC3 majority baseline by detecting some AI responses.
- Always-human and always-AI rows are retained in the CSV for auditability.
