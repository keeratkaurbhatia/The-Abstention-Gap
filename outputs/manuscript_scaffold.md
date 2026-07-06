# When Should AI-Generated Text Detectors Abstain?

## Subtitle

A Calibration- and Shift-Aware Study of Educational Writing Detection

## Paper Type

Empirical AI/ML paper, not a review paper.

## Current Status

This scaffold uses only measured results already saved in the workspace. It does
not include transformer metrics yet.

## Candidate Abstract

AI-generated text detectors are increasingly discussed for academic integrity,
but high aggregate accuracy can hide failure modes that are especially harmful
in educational settings. We evaluate lightweight AI-generated writing detectors
on GEDE, an education-focused dataset, and HC3, a broader human-ChatGPT
comparison corpus. Instead of reporting only accuracy or F1, we measure
calibration, false-positive risk, abstention tradeoffs, leave-one-domain-out
generalization, and cross-dataset transfer. On GEDE, calibrated word TF-IDF
logistic regression achieves high within-dataset F1, but held-out BAWE testing
shows a false-positive rate of 0.2847 despite F1 of 0.9759. Strict abstention at
confidence >= 0.99 reduces false positives to 0.0000 on this held-out split, but
coverage falls to 0.6695. Cross-dataset experiments reveal stronger shift:
GEDE-trained word TF-IDF logistic regression reaches only 0.2183 F1 on HC3.
An imported Colab DistilBERT baseline improves the sampled GEDE -> HC3-sample
setting to F1 0.7347 but still has false-negative rate 0.2425. These results
suggest that education-facing AI-text detection should report false-positive
risk, calibration, abstention, base-rate sensitivity, and dataset-shift
behavior before deployment claims are made.

## Research Questions

1. How strong are lightweight AI-generated text detectors within an
   education-focused benchmark?
2. Does high within-dataset performance survive leave-one-domain-out evaluation?
3. Can calibrated abstention reduce false-positive risk, and what coverage cost
   does it impose?
4. How well do detectors transfer between GEDE and HC3?
5. How do detectors behave on mixed-contribution writing where binary labels are
   ethically ambiguous?

## Contributions

1. A reproducible evaluation pipeline for AI-generated writing detection with
   validation, deduplication, calibration, abstention, and bootstrap confidence
   intervals.
2. Evidence that high F1 and ROC-AUC can coexist with high false-positive risk
   under educational domain shift.
3. Cross-dataset experiments showing weak transfer between GEDE and HC3 for
   lightweight baselines, plus a real Colab DistilBERT neural baseline.
4. A mixed-contribution holdout analysis that avoids forcing ambiguous
   student-LLM collaboration into binary ground truth.

## Related-Work Positioning

- DetectGPT represents zero-shot probability-curvature detection.
- Watermarking is a separate generation-time detection route rather than a
  post-hoc classifier.
- Prior robustness work questions whether AI-generated text can be reliably
  detected under paraphrasing and distribution shift.
- Broad tests of public and commercial detector tools report reliability
  problems in academic settings.
- Prior fairness work reports that GPT detectors can misclassify non-native
  English writing as AI-generated, motivating the paper's emphasis on
  false-positive risk and due process.

## Datasets

### GEDE

Prepared from the authors' SQLite database after running the official AAE import
script.

Validation evidence:

`work/results/gede_clear_validation.json`

After deduplication:

- Rows: 6,337
- Human: 913
- Generated: 5,424
- Empty texts: 0
- Exact duplicates removed: 3
- Domains: BAWE, argument-annotated-essays, persuade

### HC3

Fetched from the official Hugging Face dataset rows API. The HC3 repo states
that the dataset generally follows CC-BY-SA unless a source split has stricter
terms. The fetch summary records that SSL verification was disabled because the
local Python certificate store failed.

Validation evidence:

`work/results/hc3_validation.json`

After deduplication:

- Rows: 79,330
- Human: 53,086
- ChatGPT: 26,244
- Empty texts: 0
- Exact duplicates removed: 6,101
- Domains: reddit_eli5, finance, open_qa, medicine, wiki_csai

### Dataset Composition Table

| Dataset | Rows | Human | Generated | Domains |
| --- | ---: | ---: | ---: | ---: |
| GEDE clear | 6337 | 913 | 5424 | 3 |
| HC3 | 79330 | 53086 | 26244 | 5 |
| GEDE+HC3 combined | 85667 | 53999 | 31668 | 8 |

### Domain-Level Label Composition

| Dataset | Domain | n | Human | Generated | Generated share |
| --- | --- | ---: | ---: | ---: | ---: |
| GEDE | BAWE | 3,053 | 439 | 2,614 | 0.8562 |
| GEDE | argument-annotated-essays | 2,719 | 399 | 2,320 | 0.8533 |
| GEDE | persuade | 565 | 75 | 490 | 0.8673 |
| HC3 | finance | 8,393 | 3,933 | 4,460 | 0.5314 |
| HC3 | medicine | 2,549 | 1,246 | 1,303 | 0.5112 |
| HC3 | open_qa | 4,689 | 1,171 | 3,518 | 0.7503 |
| HC3 | reddit_eli5 | 62,087 | 45,965 | 16,122 | 0.2597 |
| HC3 | wiki_csai | 1,612 | 771 | 841 | 0.5217 |

Interpretation: GEDE clear domains are consistently generated-heavy, while HC3
has both source-size imbalance and label-balance variation. The paper should
therefore keep FPR/FNR, calibration, and domain-shift results central rather
than leaning on aggregate F1 alone.

## Methods

### Lightweight Baselines

- Word TF-IDF logistic regression
- Character TF-IDF logistic regression
- Hybrid TF-IDF + stylometric logistic regression
- Complement Naive Bayes

### Metrics

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC
- Average precision
- Brier score
- Expected calibration error
- False-positive rate
- False-negative rate
- Bootstrap confidence intervals
- Abstention coverage and error tradeoffs

### Evaluation Settings

1. Within-GEDE split.
2. Leave-one-GEDE-domain-out evaluation.
3. GEDE -> HC3 cross-dataset transfer.
4. HC3 -> GEDE cross-dataset transfer.
5. Mixed-contribution GEDE holdout scoring.
6. Shuffled-label negative control on the within-GEDE split.
7. Length-only and style-only confounder baselines on reconstructed reported
   splits.
8. Lexical and class-prior shift audit on reconstructed reported splits.
9. Imported DistilBERT Colab baseline on capped/sampled transformer settings.

Exact-text split leakage audit:

- Reported run configurations checked: 10
- Partition comparisons checked: 33
- Maximum exact-text overlap count: 0

Near-duplicate split audit:

- Partition comparisons checked: 15
- Maximum word 5-gram Jaccard similarity: 1.0000
- Pairs with Jaccard >= 0.95: 10
- Test-partition pairs with Jaccard >= 0.95: 1
- Held-out BAWE affected test rows: 0
- GEDE -> HC3 affected test rows: 0
- HC3 -> GEDE affected test rows: 0
- Within-GEDE affected test rows: 1

Near-duplicate metric sensitivity:

| Setting | Variant | Excluded test rows | F1 | Bal. acc. | MCC | ROC-AUC | FPR | FNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | Original | 0 | 0.9945 | 0.9740 | 0.9613 | 0.9996 | 0.0492 | 0.0028 |
| Within-GEDE | Exclude Jaccard >= 0.95 | 1 | 0.9945 | 0.9739 | 0.9612 | 0.9996 | 0.0495 | 0.0028 |
| Held-out BAWE | Exclude Jaccard >= 0.95 | 0 | 0.9759 | 0.8569 | 0.8198 | 0.9964 | 0.2847 | 0.0015 |
| GEDE -> HC3 | Exclude Jaccard >= 0.95 | 0 | 0.2183 | 0.5037 | 0.0097 | 0.5660 | 0.1530 | 0.8395 |
| HC3 -> GEDE | Exclude Jaccard >= 0.95 | 0 | 0.9241 | 0.9004 | 0.6524 | 0.9649 | 0.0679 | 0.1313 |

Interpretation: the near-duplicate audit found high-similarity train-validation
pairs and one within-GEDE train-test pair. The main held-out BAWE and
cross-dataset test results have no high-similarity affected test rows under the
audit, so the paper should use those as the primary evidence and treat
within-GEDE as a sanity baseline.

Lexical and class-prior shift audit:

| Setting | Train gen. share | Test gen. share | Test OOV token rate | JS divergence |
| --- | ---: | ---: | ---: | ---: |
| Within-GEDE | 0.8560 | 0.8557 | 0.0068 | 0.0237 |
| Held-out BAWE | 0.8556 | 0.8562 | 0.0671 | 0.1649 |
| GEDE -> HC3 | 0.8559 | 0.3308 | 0.0506 | 0.2145 |
| HC3 -> GEDE | 0.3308 | 0.8559 | 0.0100 | 0.2137 |

Interpretation: random within-GEDE splitting has the lowest unigram
Jensen-Shannon divergence, while cross-dataset transfer has much larger
lexical and class-prior shift. GEDE -> HC3 also changes mean length sharply
from about 304 train words to about 139 test words. This supports framing the
cross-dataset results as dataset-shift evidence rather than universal detector
performance.

### Resource Use

Measured local wall-clock times for the primary reported classical baselines:

| Setting | Model | Train rows | Test rows | Fit seconds | Test seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Within-GEDE | Word LR | 4118 | 1268 | 1.2826 | 0.2647 |
| GEDE -> HC3 | Word LR | 5386 | 79330 | 1.7819 | 7.0550 |
| HC3 -> GEDE | Comp. NB | 67430 | 6337 | 8.3482 | 1.2519 |

Imported Colab DistilBERT baseline:

| Setting | Train rows | Validation rows | Test rows | F1 | ROC-AUC | FPR | FNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | 3952 | 848 | 1200 | 0.9923 | 0.9979 | 0.0925 | 0.0000 |
| HC3-sample -> GEDE | 17000 | 3000 | 6000 | 0.8300 | 0.9021 | 0.1119 | 0.2772 |
| GEDE -> HC3-sample | 3952 | 848 | 20000 | 0.7347 | 0.8923 | 0.1399 | 0.2425 |

Interpretation: DistilBERT adds a real neural baseline and improves the sampled
GEDE -> HC3-sample result compared with the full-corpus classical GEDE -> HC3
failure. The HC3 settings are capped/sampled Colab runs, so they should be
reported as transformer baseline evidence rather than exact replacements for
the full-corpus classical transfer tests.

## Key Measured Results

### Within-GEDE

Run:

`work/results/20260622T100054Z_gede_clear_within_baseline`

Calibrated word TF-IDF logistic regression:

- F1: 0.9945, 95% CI [0.9911, 0.9975]
- ROC-AUC: 0.9996, 95% CI [0.9992, 0.9999]
- False-positive rate: 0.0492, 95% CI [0.0179, 0.0836]

Seed-stability check across within-GEDE seeds 7, 13, 42, and 99:

- F1 range: 0.9945 to 0.9963
- ROC-AUC range: 0.9993 to 0.9998
- False-positive-rate range: 0.0055 to 0.0492

Shuffled-label negative control on the same within-GEDE split:

| Model | F1 | Bal. acc. | MCC | ROC-AUC | FPR | FNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Word LR | 0.9222 | 0.5000 | 0.0000 | 0.5458 | 1.0000 | 0.0000 |
| Char LR | 0.9222 | 0.5000 | 0.0000 | 0.5253 | 1.0000 | 0.0000 |
| Hybrid LR | 0.9222 | 0.5000 | 0.0000 | 0.5102 | 1.0000 | 0.0000 |
| Comp. NB | 0.9222 | 0.5000 | 0.0000 | 0.6829 | 1.0000 | 0.0000 |

Interpretation: the shuffled-label models behave like all-positive classifiers
at threshold 0.5. Their high F1 is a class-imbalance artifact, while FPR
1.0000, balanced accuracy 0.5000, and MCC 0.0000 show they are unusable for
education-facing decisions. This strengthens the case for reporting ROC-AUC,
imbalance-aware metrics, FPR, and FNR instead of F1 alone.

Length/style confounder audit:

| Setting | Features | F1 | Bal. acc. | MCC | FPR | FNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | Style | 0.9651 | 0.8373 | 0.7384 | 0.3060 | 0.0194 |
| BAWE | Style | 0.9399 | 0.6283 | 0.4597 | 0.7403 | 0.0031 |
| GEDE -> HC3 | Length | 0.4009 | 0.4232 | -0.1717 | 0.8206 | 0.3331 |
| HC3 -> GEDE | Length | 0.9256 | 0.6353 | 0.3557 | 0.6911 | 0.0383 |

Interpretation: the primary word TF-IDF model is not merely a length-only
classifier, but non-lexical cues are strongly predictive in some settings. This
supports cautious claims and makes false-positive rate, balanced accuracy, and
MCC necessary alongside F1.

### Leave-One-Domain-Out GEDE

Held-out BAWE, calibrated word TF-IDF logistic regression:

- F1: 0.9759, 95% CI [0.9721, 0.9801]
- ROC-AUC: 0.9964, 95% CI [0.9946, 0.9978]
- False-positive rate: 0.2847, 95% CI [0.2400, 0.3268]

Word TF-IDF logistic regression across held-out GEDE domains:

| Held-out domain | F1 | ROC-AUC | FPR | FNR |
| --- | ---: | ---: | ---: | ---: |
| BAWE | 0.9759 | 0.9964 | 0.2847 | 0.0015 |
| AAE | 0.9965 | 0.9997 | 0.0125 | 0.0047 |
| Persuade | 0.9760 | 0.9989 | 0.0000 | 0.0469 |

Held-out BAWE comparison across lightweight calibrated baselines:

| Model | F1 | FPR | FNR |
| --- | ---: | ---: | ---: |
| Word LR | 0.9759 | 0.2847 | 0.0015 |
| Char LR | 0.9663 | 0.4055 | 0.0015 |
| Hybrid LR | 0.9574 | 0.5103 | 0.0031 |
| Comp. NB | 0.9461 | 0.0592 | 0.0933 |

Selected calibration summary:

| Setting | Model | Brier | ECE |
| --- | --- | ---: | ---: |
| Within-GEDE | Word LR | 0.0068 | 0.0086 |
| Held-out BAWE | Word LR | 0.0293 | 0.0161 |
| GEDE -> HC3 | Word LR | 0.3179 | 0.2863 |
| HC3 -> GEDE | Comp. NB | 0.0879 | 0.0043 |

Raw versus calibrated probability quality and false-positive rate:

| Setting | Raw ECE | Cal. ECE | Raw FPR | Cal. FPR |
| --- | ---: | ---: | ---: | ---: |
| Within-GEDE | 0.1548 | 0.0086 | 0.0109 | 0.0492 |
| BAWE | 0.1754 | 0.0161 | 0.2437 | 0.2847 |
| GEDE -> HC3 | 0.1088 | 0.2863 | 0.1279 | 0.1530 |
| HC3 -> GEDE | 0.0228 | 0.0043 | 0.0416 | 0.0679 |

Strict abstention on held-out BAWE:

- Confidence >= 0.99
- Coverage: 0.6695
- False-positive rate: 0.0000
- F1 on covered samples: 1.0000

Operating points at measured false-positive rate <= 0.05:

| Setting | Cutoff | Coverage | False-positive rate | False-negative rate |
| --- | ---: | ---: | ---: | ---: |
| BAWE | 0.9700 | 0.8094 | 0.0411 | 0.0000 |
| GEDE -> HC3 | 0.9500 | 0.6032 | 0.0342 | 0.9632 |
| HC3 -> GEDE | 0.6500 | 0.8873 | 0.0428 | 0.0914 |

Base-rate sensitivity under hypothetical 10% AI-generated prevalence:

| Setting | Operating point | FPR | FNR | Flag rate | PPV | False-discovery rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Within-GEDE | Default | 0.0492 | 0.0028 | 0.1440 | 0.6926 | 0.3074 |
| BAWE | Default | 0.2847 | 0.0015 | 0.3561 | 0.2804 | 0.7196 |
| GEDE -> HC3 | Default | 0.1530 | 0.8395 | 0.1537 | 0.1044 | 0.8956 |
| HC3 -> GEDE | Default | 0.0679 | 0.1313 | 0.1480 | 0.5870 | 0.4130 |
| BAWE | FPR <= 0.05 | 0.0411 | 0.0000 | 0.1370 | 0.7300 | 0.2700 |
| GEDE -> HC3 | FPR <= 0.05 | 0.0342 | 0.9632 | 0.0345 | 0.1069 | 0.8931 |
| HC3 -> GEDE | FPR <= 0.05 | 0.0428 | 0.0914 | 0.1293 | 0.7025 | 0.2975 |

Interpretation: under a low-prevalence education scenario, predictive value
can be much weaker than F1 suggests. For held-out BAWE, the default-threshold
model has PPV 0.2804 and false-discovery rate 0.7196 at 10% assumed AI
prevalence; FPR control improves this to PPV 0.7300 and false-discovery rate
0.2700. These are prevalence projections from measured FPR/FNR, not measured
institutional base rates.

Selected slice-level risks from saved prediction audits:

| Setting | Slice | n | FPR | FNR | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BAWE | 291--304 words | 767 | 0.3719 | 0.0015 | 45 | 1 |
| GEDE -> HC3 | open_qa | 4689 | 0.8753 | 0.4918 | 1025 | 1730 |
| GEDE -> HC3 | medicine | 2549 | 0.0843 | 0.9478 | 105 | 1235 |
| HC3 -> GEDE | persuade | 565 | 0.0133 | 0.2327 | 1 | 114 |

### GEDE -> HC3

Run:

`work/results/20260622T103321Z_cross_train_gede_test_hc3`

Calibrated word TF-IDF logistic regression:

- F1: 0.2183, 95% CI [0.2129, 0.2238]
- ROC-AUC: 0.5660, 95% CI [0.5620, 0.5701]
- False-positive rate: 0.1530, 95% CI [0.1499, 0.1562]
- False-negative rate: 0.8395, 95% CI [0.8347, 0.8437]

Trivial-baseline audit:

- Always-human majority baseline accuracy: 0.6692
- Always-human majority baseline F1: 0.0000
- GEDE-trained word logistic regression accuracy: 0.6199
- GEDE-trained word logistic regression F1: 0.2183

### HC3 -> GEDE

Run:

`work/results/20260622T103532Z_cross_train_hc3_test_gede`

Calibrated Complement Naive Bayes:

- F1: 0.9241, 95% CI [0.9182, 0.9289]
- ROC-AUC: 0.9649, 95% CI [0.9600, 0.9694]
- False-positive rate: 0.0679, 95% CI [0.0515, 0.0851]
- False-negative rate: 0.1313, 95% CI [0.1230, 0.1399]

### Mixed-Contribution Holdout

Run:

`work/results/20260622T100315Z_gede_mixed_holdout_scores`

Calibrated word TF-IDF logistic regression with percentile bootstrap intervals:

| Contribution level | Rows | Mean AI probability | 95% CI | Predicted AI share | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Improved-Human | 1,832 | 0.4184 | [0.4032, 0.4347] | 0.4012 | [0.3772, 0.4225] |
| Rewrite-Human | 1,832 | 0.8374 | [0.8258, 0.8482] | 0.8810 | [0.8652, 0.8957] |
| Humanize | 1,783 | 0.6867 | [0.6711, 0.7018] | 0.7190 | [0.6977, 0.7392] |
| Rewrite-LLM | 1,832 | 0.9935 | [0.9903, 0.9964] | 0.9956 | [0.9924, 0.9984] |

## Discussion Points

1. Within-benchmark results are not enough for education-facing claims.
2. False positives deserve direct reporting because a false accusation is
   practically more harmful than a missed AI-generated answer in many academic
   workflows.
3. Abstention is useful, but it trades coverage for safety.
4. GEDE and HC3 represent different writing settings; poor transfer means a
   detector trained in one setting should not be presented as universally
   reliable.
5. Mixed-contribution texts should not be treated as simple binary labels.

## Limitations

1. DistilBERT baseline is included, but only as a capped/sampled Colab
   transformer baseline rather than exhaustive full-corpus neural training.
2. HC3 license/source split terms are mixed; raw data should not be redistributed.
3. GEDE and HC3 are not Indian institutional submission datasets.
4. The current evaluation is English-only and may not cover different language backgrounds.
5. No real institutional deployment study is claimed.
6. Model outputs must not be treated as standalone proof of misconduct; any use
   must preserve human review, transparent appeals, and student due process.
7. Length and style cues can be predictive without lexical content, so the
   results should be framed as shift-aware risk evaluation rather than proof of
   semantic authorship understanding.
8. The near-duplicate audit found one high-similarity within-GEDE train-test
   pair and several HC3 train-validation pairs. Sensitivity checks show no
   affected test rows for held-out BAWE or cross-dataset transfer, but the
   limitation should be disclosed.

## Pending Before Submission

1. Choose target venue and page format.
2. Add or refine related work with properly verified citations.
3. Finalize title, author list, and venue-specific ethical/data-use wording.
4. Render the final PDF and run the target venue's similarity/format check.
