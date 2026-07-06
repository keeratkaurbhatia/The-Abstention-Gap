# Base-Rate Sensitivity Audit

This generated audit projects measured false-positive and false-negative rates under hypothetical AI-use prevalence values.
It is not a new test-set measurement; it converts existing FPR/FNR into positive predictive value and false-discovery rate.

## 10% AI-Prevalence Projection

| Setting | Operating point | FPR | FNR | Flag rate | PPV | False-discovery rate | NPV |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | default_threshold | 0.0492 | 0.0028 | 0.1440 | 0.6926 | 0.3074 | 0.9997 |
| Held-out BAWE | default_threshold | 0.2847 | 0.0015 | 0.3561 | 0.2804 | 0.7196 | 0.9998 |
| GEDE -> HC3 | default_threshold | 0.1530 | 0.8395 | 0.1537 | 0.1044 | 0.8956 | 0.9008 |
| HC3 -> GEDE | default_threshold | 0.0679 | 0.1313 | 0.1480 | 0.5870 | 0.4130 | 0.9846 |
| Held-out BAWE | fpr_target_0.05 | 0.0411 | 0.0000 | 0.1370 | 0.7300 | 0.2700 | 1.0000 |
| GEDE -> HC3 | fpr_target_0.05 | 0.0342 | 0.9632 | 0.0345 | 0.1069 | 0.8931 | 0.9002 |
| HC3 -> GEDE | fpr_target_0.05 | 0.0428 | 0.0914 | 0.1293 | 0.7025 | 0.2975 | 0.9895 |

Interpretation:

- At 10% assumed AI prevalence, the held-out BAWE default-threshold model has PPV 0.2804 and false-discovery rate 0.7196 because its measured FPR is 0.2847.
- The held-out BAWE FPR-controlled operating point improves the same 10% prevalence projection to PPV 0.7300 and false-discovery rate 0.2700, but only after applying abstention/threshold control.
- These projections support treating detector flags as screening signals rather than standalone misconduct evidence.

Full prevalence grid is in `outputs/paper_artifacts/tables/base_rate_sensitivity.csv`.
