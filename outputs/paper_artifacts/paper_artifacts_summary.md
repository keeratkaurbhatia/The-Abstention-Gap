# Paper Artifact Summary

This file is generated from saved experiment outputs. It excludes smoke-test data.

## Source Runs

- Within-dataset: `work/results/20260622T100054Z_gede_clear_within_baseline`
- Domain shift BAWE: `work/results/20260622T100432Z_gede_domainshift_test_bawe_extended_abstention`
- Domain shift argument-annotated-essays: `work/results/20260622T100144Z_gede_domainshift_test_aae`
- Domain shift persuade: `work/results/20260622T100144Z_gede_domainshift_test_persuade`
- HC3 external dataset validation and cross-dataset evidence are included when
  the corresponding saved runs exist.
- Cross-dataset GEDE -> HC3: `work/results/20260622T103321Z_cross_train_gede_test_hc3`
- Cross-dataset HC3 -> GEDE: `work/results/20260622T103532Z_cross_train_hc3_test_gede`
- Mixed holdout: `work/results/20260622T100315Z_gede_mixed_holdout_scores`

## Dataset Composition

| dataset | raw_rows | deduplicated_rows | human_rows | generated_rows | domain_count |
| --- | --- | --- | --- | --- | --- |
| GEDE clear | 6340 | 6337 | 913 | 5424 | 3 |
| HC3 | 85431 | 79330 | 53086 | 26244 | 5 |
| GEDE+HC3 combined | 91771 | 85667 | 53999 | 31668 | 8 |

Domain-level label composition:

| dataset | domain | n | human_rows | generated_rows | generated_share |
| --- | --- | --- | --- | --- | --- |
| GEDE clear | BAWE | 3053 | 439 | 2614 | 0.8562 |
| GEDE clear | argument-annotated-essays | 2719 | 399 | 2320 | 0.8533 |
| GEDE clear | persuade | 565 | 75 | 490 | 0.8673 |
| HC3 | finance | 8393 | 3933 | 4460 | 0.5314 |
| HC3 | medicine | 2549 | 1246 | 1303 | 0.5112 |
| HC3 | open_qa | 4689 | 1171 | 3518 | 0.7503 |
| HC3 | reddit_eli5 | 62087 | 45965 | 16122 | 0.2597 |
| HC3 | wiki_csai | 1612 | 771 | 841 | 0.5217 |

## Main Evidence So Far

The strongest current result is not high aggregate accuracy. It is the mismatch
between high domain-shift F1 and false-positive risk.

For `word_logreg`, the hardest held-out domain is `BAWE`:

- F1: 0.9759
- ROC-AUC: 0.9964
- False-positive rate: 0.2847

Held-out BAWE model comparison:

| model_label | f1 | roc_auc | false_positive_rate | false_negative_rate |
| --- | --- | --- | --- | --- |
| Word TF-IDF LR | 0.9759 | 0.9964 | 0.2847 | 0.0015 |
| Char TF-IDF LR | 0.9663 | 0.9928 | 0.4055 | 0.0015 |
| Hybrid LR | 0.9574 | 0.9566 | 0.5103 | 0.0031 |
| Complement NB | 0.9461 | 0.9778 | 0.0592 | 0.0933 |

Word-logistic-regression leave-one-domain summary:

| heldout_domain | f1 | roc_auc | false_positive_rate | false_negative_rate |
| --- | --- | --- | --- | --- |
| BAWE | 0.9759 | 0.9964 | 0.2847 | 0.0015 |
| argument-annotated-essays | 0.9965 | 0.9997 | 0.0125 | 0.0047 |
| persuade | 0.9760 | 0.9989 | 0.0000 | 0.0469 |

On held-out BAWE, strict abstention at confidence >= 0.99 gives:

- Coverage: 0.6695
- False-positive rate: 0.0000
- F1 on covered samples: 1.0000

Mixed-contribution holdout, `word_logreg`:

| contribution_level | n | mean_prob_ai | pct_predicted_ai |
| --- | --- | --- | --- |
| Improved-Human | 1832 | 0.4184 | 0.4012 |
| Rewrite-Human | 1832 | 0.8374 | 0.8810 |
| Humanize | 1783 | 0.6867 | 0.7190 |
| Rewrite-LLM | 1832 | 0.9935 | 0.9956 |

Selected calibration summary:

| setting | model_label | brier | ece_10 |
| --- | --- | --- | --- |
| Within-GEDE | Word TF-IDF LR | 0.0068 | 0.0086 |
| Held-out BAWE | Word TF-IDF LR | 0.0293 | 0.0161 |
| GEDE -> HC3 | Word TF-IDF LR | 0.3179 | 0.2863 |
| HC3 -> GEDE | Complement NB | 0.0879 | 0.0043 |

Raw vs calibrated effect summary:

| setting | model_label | raw_ece_10 | calibrated_ece_10 | raw_false_positive_rate | calibrated_false_positive_rate |
| --- | --- | --- | --- | --- | --- |
| Within-GEDE | Word TF-IDF LR | 0.1548 | 0.0086 | 0.0109 | 0.0492 |
| Held-out BAWE | Word TF-IDF LR | 0.1754 | 0.0161 | 0.2437 | 0.2847 |
| GEDE -> HC3 | Word TF-IDF LR | 0.1088 | 0.2863 | 0.1279 | 0.1530 |
| HC3 -> GEDE | Complement NB | 0.0228 | 0.0043 | 0.0416 | 0.0679 |

Selected local runtime summary:

| setting | model_label | train_rows | test_rows | train_seconds | test_inference_seconds |
| --- | --- | --- | --- | --- | --- |
| Within-GEDE | Word TF-IDF LR | 4118 | 1268 | 1.2826 | 0.2647 |
| GEDE -> HC3 | Word TF-IDF LR | 5386 | 79330 | 1.7819 | 7.0550 |
| HC3 -> GEDE | Complement NB | 67430 | 6337 | 8.3482 | 1.2519 |

## Cross-Dataset Evidence

GEDE-trained `word_logreg` transfers poorly to HC3:

- F1: 0.2183
- ROC-AUC: 0.5660
- False-positive rate: 0.1530
- False-negative rate: 0.8395

HC3-trained `nb` transfers better to GEDE, but still has measurable errors:

- F1: 0.9241
- ROC-AUC: 0.9649
- False-positive rate: 0.0679
- False-negative rate: 0.1313

## Imported DistilBERT Colab Evidence

The real Colab transformer baseline has been imported and validated against the local dataset manifest. HC3 settings are capped/sampled Colab runs and should not be described as exact full-corpus replacements.

| setting | train_rows | validation_rows | test_rows | f1 | roc_auc | false_positive_rate | false_negative_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Within-GEDE | 3952 | 848 | 1200 | 0.9923 | 0.9979 | 0.0925 | 0.0000 |
| HC3-sample -> GEDE | 17000 | 3000 | 6000 | 0.8300 | 0.9021 | 0.1119 | 0.2772 |
| GEDE -> HC3-sample | 3952 | 848 | 20000 | 0.7347 | 0.8923 | 0.1399 | 0.2425 |

## Generated Tables

- `tables/within_dataset_calibrated_metrics.csv`
- `tables/dataset_composition.csv`
- `tables/domain_label_composition.csv`
- `tables/runtime_summary.csv`
- `tables/bawe_model_comparison.csv`
- `tables/domain_shift_word_logreg_summary.csv`
- `tables/domain_shift_calibrated_metrics.csv`
- `tables/cross_dataset_calibrated_metrics.csv`
- `tables/distilbert_colab_summary.csv`
- `tables/distilbert_colab_metrics.csv`
- `tables/distilbert_colab_summary_metadata.json`
- `tables/calibration_summary.csv`
- `tables/calibration_effect.csv`
- `tables/bawe_word_logreg_abstention.csv`
- `tables/mixed_contribution_word_logreg_summary.csv`
- `tables/slice_risk_summary.csv` (generated by `scripts/summarize_slice_risks.py`)
- `tables/abstention_operating_points.csv` (generated by `scripts/summarize_operating_points.py`)
- `tables/trivial_baseline_comparison.csv` (generated by `scripts/summarize_trivial_baselines.py`)
- `tables/*_error_slices.csv`

## Generated Figures

- `figures/domain_shift_f1_fpr.png`
- `figures/cross_dataset_transfer_f1_fpr.png`
- `figures/bawe_abstention_tradeoff.png`
- `figures/mixed_contribution_ai_probability.png`
- `figures/reliability_within_word_logreg.png`
- `figures/reliability_bawe_shift_word_logreg.png`

## Not Done Yet

- Venue framing is not finalized.
