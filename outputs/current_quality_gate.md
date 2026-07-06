# Current Quality Gate

Date: 2026-06-23

## Status

The implementation is now past the local implementation and reproducibility
gate. The latest full runner completed 27/27 checks on 2026-06-23.

Evidence exists for:

- real GEDE dataset preparation;
- official AAE import to complete missing human essays;
- duplicate and empty-text validation;
- per-domain label composition after deduplication;
- software environment/version provenance;
- within-dataset baselines;
- leave-one-dataset-out domain-shift baselines;
- calibration and abstention analysis;
- base-rate sensitivity projections derived from measured FPR/FNR;
- imported and dataset-validated Colab DistilBERT transformer baseline;
- shuffled-label negative-control analysis;
- length/style confounder baseline analysis;
- exact-text and near-duplicate split leakage audits;
- affected-row near-duplicate metric sensitivity analysis;
- lexical and class-prior shift analysis over reconstructed reported splits;
- mixed-contribution holdout scoring;
- mixed-contribution bootstrap uncertainty intervals;
- HC3 as a second public dataset;
- GEDE -> HC3 and HC3 -> GEDE cross-dataset transfer;
- paper-ready tables and figures generated from saved run directories.
- a Colab DistilBERT package with dataset hash, row-count, group-count, and
  label-count validation before any transformer metrics can be imported.

Primary generated artifacts:

- `outputs/paper_artifacts/paper_artifacts_summary.md`
- `outputs/paper_artifacts/tables/dataset_composition.csv`
- `outputs/paper_artifacts/tables/domain_label_composition.csv`
- `outputs/paper_artifacts/tables/runtime_summary.csv`
- `outputs/paper_artifacts/tables/bawe_model_comparison.csv`
- `outputs/paper_artifacts/tables/domain_shift_word_logreg_summary.csv`
- `outputs/paper_artifacts/tables/domain_shift_calibrated_metrics.csv`
- `outputs/paper_artifacts/tables/cross_dataset_calibrated_metrics.csv`
- `outputs/paper_artifacts/tables/calibration_summary.csv`
- `outputs/paper_artifacts/tables/calibration_effect.csv`
- `outputs/paper_artifacts/tables/bawe_word_logreg_abstention.csv`
- `outputs/paper_artifacts/figures/domain_shift_f1_fpr.png`
- `outputs/paper_artifacts/figures/cross_dataset_transfer_f1_fpr.png`
- `outputs/paper_artifacts/figures/bawe_abstention_tradeoff.png`
- `outputs/paper_artifacts/figures/mixed_contribution_ai_probability.png`
- `outputs/slice_risk_summary.md`
- `outputs/abstention_operating_points.md`
- `outputs/trivial_baseline_comparison.md`
- `outputs/base_rate_sensitivity.md`
- `outputs/paper_artifacts/tables/base_rate_sensitivity.csv`
- `outputs/distilbert_colab_summary.md`
- `outputs/paper_artifacts/tables/distilbert_colab_summary.csv`
- `outputs/confounder_baseline_audit.md`
- `outputs/paper_artifacts/tables/confounder_baseline_comparison.csv`
- `outputs/within_seed_stability.md`
- `outputs/negative_control_label_shuffle.md`
- `outputs/paper_artifacts/tables/negative_control_label_shuffle.csv`
- `outputs/split_leakage_audit.md`
- `outputs/near_duplicate_split_audit.md`
- `outputs/near_duplicate_metric_sensitivity.md`
- `outputs/paper_artifacts/tables/near_duplicate_split_audit.csv`
- `outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.csv`
- `outputs/lexical_shift_summary.md`
- `outputs/paper_artifacts/tables/lexical_shift_summary.csv`
- `outputs/mixed_contribution_uncertainty.md`
- `outputs/paper_artifacts/tables/mixed_contribution_uncertainty.csv`
- `outputs/experiment_integrity_report.md`
- `outputs/data_provenance_report.md`
- `outputs/manuscript_draft_ieee.tex`
- `outputs/references.bib`
- `outputs/manuscript_preflight_report.md`
- `outputs/manuscript_preflight_report.json`
- `outputs/evidence_manifest.json`
- `outputs/software_environment_report.md`
- `outputs/software_environment_report.json`
- `outputs/quality_gate_run_report.json`
- `outputs/colab_package.zip`
- `outputs/colab_dataset_manifest.json`
- `outputs/colab_run_instructions.md`

## Strongest Current Research Finding

High aggregate performance hides education-relevant false-positive risk.

For calibrated word TF-IDF logistic regression under held-out BAWE domain shift:

- F1: 0.9759
- ROC-AUC: 0.9964
- False-positive rate: 0.2847

At confidence >= 0.99:

- Coverage: 0.6695
- False-positive rate: 0.0000
- F1 on covered samples: 1.0000

Cross-dataset transfer strengthens the story:

- GEDE -> HC3, calibrated word TF-IDF logistic regression: F1 0.2183,
  ROC-AUC 0.5660, false-positive rate 0.1530, false-negative rate 0.8395.
- HC3 -> GEDE, calibrated Complement Naive Bayes: F1 0.9241,
  false-positive rate 0.0679.

This supports a paper about calibration, abstention, and dataset shift, not a
plain detector accuracy paper.

The shuffled-label negative control also supports the metric-framing choice:
when train and validation labels are randomized on the within-GEDE split, all
four lightweight models predict every test item as AI at the default threshold,
producing F1 0.9222 but false-positive rate 1.0000, balanced accuracy 0.5000,
and MCC 0.0000. This is included as a sanity check and a warning against
relying on F1 alone.

The length/style confounder audit strengthens the same caution. Within-GEDE,
a style-only non-lexical baseline reaches F1 0.9651 but false-positive rate
0.3060. On held-out BAWE, style-only reaches F1 0.9399 but false-positive rate
0.7403. Under HC3 -> GEDE transfer, a length-only baseline reaches F1 0.9256
but balanced accuracy only 0.6353 and false-positive rate 0.6911. This shows
that non-lexical cues can be predictive without being safe for education-facing
claims.

The near-duplicate split audit found 10 high-similarity pairs with word
5-gram Jaccard >= 0.95 across 15 partition comparisons, but only 1 involved a
test partition. The main held-out BAWE, GEDE -> HC3, and HC3 -> GEDE test
results have 0 affected high-similarity test rows. Excluding the one affected
within-GEDE test row leaves F1 0.9945 and changes false-positive rate from
0.0492 to 0.0495.

The mixed-contribution holdout now reports percentile bootstrap uncertainty
intervals. Improved-Human has mean AI probability 0.4184 with 95% CI
[0.4032, 0.4347], while Rewrite-LLM has mean AI probability 0.9935 with 95%
CI [0.9903, 0.9964]. These intervals quantify score uncertainty without
treating mixed-contribution rows as misconduct labels.

The domain-label composition table makes source imbalance visible: GEDE clear
domains are all about 85% generated, while HC3 has much stronger variation,
including reddit_eli5 with generated share 0.2597 and open_qa with generated
share 0.7503. This supports the paper's decision to emphasize domain shift,
FPR/FNR, and calibration rather than aggregate F1.

The base-rate sensitivity audit translates measured FPR/FNR into predictive
value under hypothetical AI-use prevalence. At 10% assumed AI-generated-text
prevalence, the held-out BAWE default-threshold model has projected PPV 0.2804
and false-discovery rate 0.7196. FPR control improves the same BAWE projection
to PPV 0.7300 and false-discovery rate 0.2700, while GEDE -> HC3 remains weak
under FPR control with PPV 0.1069 because its false-negative rate is 0.9632.
These are scenario projections, not claims about any real institution's base
rate.

The lexical-shift audit gives measured support for the cross-dataset
interpretation. Within-GEDE has JS divergence 0.0237 and test OOV token rate
0.0068, held-out BAWE has JS divergence 0.1649 and OOV token rate 0.0671,
GEDE -> HC3 has JS divergence 0.2145 and OOV token rate 0.0506, and HC3 ->
GEDE has JS divergence 0.2137 and OOV token rate 0.0100. The cross-dataset
settings also reverse the generated-class prior, so transfer results should be
framed as dataset-shift evidence rather than universal detector performance.

The imported DistilBERT Colab baseline is now validated against the local
dataset manifest. Within-GEDE DistilBERT reaches F1 0.9923 and ROC-AUC 0.9979
with false-positive rate 0.0925 and false-negative rate 0.0000. In sampled
cross-dataset transformer settings, HC3-sample -> GEDE reaches F1 0.8300,
ROC-AUC 0.9021, false-positive rate 0.1119, and false-negative rate 0.2772,
while GEDE -> HC3-sample reaches F1 0.7347, ROC-AUC 0.8923, false-positive
rate 0.1399, and false-negative rate 0.2425. These strengthen the paper, but
they remain sampled Colab transformer runs rather than full-corpus neural
training.

## Not Strong Enough Yet

Before submitting to a stronger IEEE/ACM-style venue, this should still be
added if possible:

1. Venue-specific formatting, citations, and a full limitations/ethics section.
2. A deliberate paper scope that clearly says the contribution is
   education-facing risk analysis, not a universal AI-text detector.

For a student-friendly Scopus/Springer/IEEE conference track, the implementation
is now usable if the writing is careful. For a stronger IEEE main-track target,
the paper now has a real DistilBERT baseline, but it still needs venue-specific
formatting, author approval, and official CFP verification.

The current local quality gate can be rerun with:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_quality_gate.py
```

Latest result:

- Quality gate: 27/27 steps passed after importing `distilbert_outputs.zip`.
- Claim verification: 370/370 checks passed.
- Manuscript preflight: passed, with expected warnings for author
  placeholders, missing local `pdflatex`, and table density.
- Submission/package audit: passed, with expected warnings for author
  placeholders and missing local `pdflatex`.
- Release package audit: passed; raw dataset CSV is not included in either the
  submission package or the Colab package.

## Confirmed Constraints

- Prioritize the highest realistic acceptance chance, with IEEE preferred if
  the venue is credible and aligned.
- Do not use paid compute. The transformer baseline was completed with free
  Colab.
- Treat registration fees as a post-acceptance/admin decision for now. During
  venue selection, still avoid unclear, predatory, or pay-first publication
  paths.
- Faculty is in the loop, but final authorship still needs explicit approval
  because they are not contributing to the work.

## Remaining Decisions / Blockers

1. Verify an official CFP, indexing/proceedings path, page limit, and
   template for the selected venue.
2. Confirm faculty approval, author order, affiliations, and corresponding
   author details.
3. Render the final PDF in Overleaf/TeX Live and run a similarity/format check.
