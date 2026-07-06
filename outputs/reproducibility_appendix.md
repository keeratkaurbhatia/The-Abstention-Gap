# Reproducibility Appendix

Date: 2026-06-23

This appendix records the local evidence chain for the current paper package.
It should be adapted into the final manuscript or supplementary material after
the target venue is chosen.

## Environment

The local experiments use Python dependencies listed in `requirements.txt`.
The actual local interpreter, package versions, platform summary, CLI tool
availability, and requirements-file hash are recorded in:

```text
outputs/software_environment_report.md
outputs/software_environment_report.json
```

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepared Datasets

The current paper evidence uses these prepared CSV files:

| Dataset file | Role |
| --- | --- |
| `work/data/processed/gede_clear_human_vs_generated.csv` | Clear GEDE human vs generated binary task. |
| `work/data/processed/gede_mixed_contribution_holdout.csv` | GEDE mixed-contribution holdout scoring. |
| `work/data/processed/hc3_all_flattened.csv` | HC3 external dataset. |
| `work/data/processed/gede_hc3_combined.csv` | Combined source for cross-dataset experiments and Colab baseline. |

Dataset hashes and CSV row counts are recorded in:

```text
outputs/evidence_manifest.json
```

## Core Experiment Runs

Current saved runs used by the paper artifacts:

| Setting | Run directory |
| --- | --- |
| Within-GEDE | `work/results/20260622T100054Z_gede_clear_within_baseline` |
| Held-out BAWE | `work/results/20260622T100432Z_gede_domainshift_test_bawe_extended_abstention` |
| Held-out argument-annotated-essays | `work/results/20260622T100144Z_gede_domainshift_test_aae` |
| Held-out persuade | `work/results/20260622T100144Z_gede_domainshift_test_persuade` |
| Mixed-contribution holdout | `work/results/20260622T100315Z_gede_mixed_holdout_scores` |
| GEDE -> HC3 transfer | `work/results/20260622T103321Z_cross_train_gede_test_hc3` |
| HC3 -> GEDE transfer | `work/results/20260622T103532Z_cross_train_hc3_test_gede` |

Each run directory contains `metadata.json`, `metrics.csv`, and prediction or
holdout score files. Smoke-test runs are excluded from paper artifacts.

## Recommended Quality Gate

Run this command before sharing the draft package or changing reported metrics:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_quality_gate.py
```

If a real Colab transformer output zip is available, import it through the same
gate:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_quality_gate.py \
  --distilbert-zip distilbert_outputs.zip \
  --force-import
```

The runner compiles the source files, builds the software-environment report,
optionally imports verified DistilBERT outputs, regenerates paper artifacts,
summarizes slice-level risks, summarizes abstention operating points, refreshes
trivial baselines, trains length/style confounder baselines, refreshes the
Colab package, audits exact and near-duplicate split leakage, summarizes
near-duplicate metric sensitivity, verifies reported claims, audits the
submission package, builds the experiment integrity report, builds the data
provenance report, rebuilds the Overleaf zip, audits the release zips, and
refreshes the evidence manifest.

The run report is written to:

```text
outputs/quality_gate_run_report.json
```

## Regenerate Paper Tables and Figures

```bash
PYTHONPATH=src .venv/bin/python scripts/make_paper_artifacts.py
```

Generated outputs:

```text
outputs/paper_artifacts/paper_artifacts_summary.md
outputs/paper_artifacts/tables/
outputs/paper_artifacts/figures/
outputs/slice_risk_summary.md
```

The generated table `outputs/paper_artifacts/tables/runtime_summary.csv`
records measured local fit and test-probability inference times for the primary
reported classical baselines.

The generated table `outputs/paper_artifacts/tables/domain_label_composition.csv`
records per-domain human/generated composition after deduplication without raw
text.

The slice-risk summary is generated from saved error-slice tables with:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_slice_risks.py
```

The abstention operating-point summary is generated from saved abstention
curves with:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_operating_points.py
```

Generated outputs:

```text
outputs/abstention_operating_points.md
outputs/paper_artifacts/tables/abstention_operating_points.csv
```

The trivial-baseline comparison is generated from saved test labels and
calibrated metric tables with:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_trivial_baselines.py
```

Generated outputs:

```text
outputs/trivial_baseline_comparison.md
outputs/paper_artifacts/tables/trivial_baseline_comparison.csv
```

The base-rate sensitivity audit projects measured false-positive and
false-negative rates under hypothetical AI-use prevalence values. These are
derived scenario calculations, not new test-set measurements:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_base_rate_sensitivity.py
```

Generated outputs:

```text
outputs/base_rate_sensitivity.md
outputs/paper_artifacts/tables/base_rate_sensitivity.csv
outputs/paper_artifacts/tables/base_rate_sensitivity_metadata.json
```

The length/style confounder audit is generated from reconstructed reported
splits with:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_confounder_baselines.py
```

Generated outputs:

```text
outputs/confounder_baseline_audit.md
outputs/paper_artifacts/tables/confounder_baseline_comparison.csv
outputs/paper_artifacts/tables/confounder_baseline_comparison_metadata.json
```

The mixed-contribution holdout uncertainty intervals are generated from saved
holdout scores with:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_mixed_uncertainty.py
```

Generated outputs:

```text
outputs/mixed_contribution_uncertainty.md
outputs/paper_artifacts/tables/mixed_contribution_uncertainty.csv
outputs/paper_artifacts/tables/mixed_contribution_uncertainty_metadata.json
```

The near-duplicate split audit and affected-row metric sensitivity are
generated with:

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_near_duplicate_leakage.py
PYTHONPATH=src .venv/bin/python scripts/summarize_near_duplicate_sensitivity.py
```

Generated outputs:

```text
outputs/near_duplicate_split_audit.md
outputs/near_duplicate_metric_sensitivity.md
outputs/paper_artifacts/tables/near_duplicate_split_audit.csv
outputs/paper_artifacts/tables/near_duplicate_split_audit.json
outputs/paper_artifacts/tables/near_duplicate_split_top_pairs.csv
outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.csv
outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.json
```

The lexical and class-prior shift audit reconstructs the reported splits,
computes aggregate unigram distribution shift, test out-of-vocabulary rates,
class-prior shift, and mean word counts, and writes no raw text:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_lexical_shift.py
```

Generated outputs:

```text
outputs/lexical_shift_summary.md
outputs/paper_artifacts/tables/lexical_shift_summary.csv
outputs/paper_artifacts/tables/lexical_shift_summary_metadata.json
```

The within-GEDE seed-stability summary is generated from the primary seed 42
run plus additional saved seed 7, 13, and 99 word-logistic-regression runs:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_seed_stability.py
```

Generated outputs:

```text
outputs/within_seed_stability.md
outputs/paper_artifacts/tables/within_seed_stability.csv
outputs/paper_artifacts/tables/within_seed_stability_summary.csv
```

The exact-text split leakage audit reconstructs saved splits from metadata and
compares normalized text hashes across train, validation, test, and mixed
holdout partitions:

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_split_leakage.py
```

Generated outputs:

```text
outputs/split_leakage_audit.md
outputs/paper_artifacts/tables/split_leakage_audit.csv
outputs/paper_artifacts/tables/split_leakage_audit.json
```

## Experiment Integrity Report

Run:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_experiment_integrity_report.py
```

Generated outputs:

```text
outputs/experiment_integrity_report.md
outputs/experiment_integrity_report.json
```

This report checks dataset validation files, duplicate/empty-text cleanup,
split row accounting, domain separation for domain-shift runs, prediction row
counts, binary labels, mixed-holdout score counts, and passing claim/audit
reports.

## Data Provenance and Release Package Audits

Run:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_data_provenance_report.py
PYTHONPATH=src .venv/bin/python scripts/audit_release_packages.py
```

Generated outputs:

```text
outputs/data_provenance_report.md
outputs/data_provenance_report.json
outputs/release_package_audit.json
```

The provenance report records source-document license notes, validation row
counts, and processed-file hashes. The release audit checks the final
submission and Colab zip files for accidental raw dataset paths, database
files, raw-text CSV headers, or bundled dataset CSV files.

## Manuscript Draft

The current IEEE-style draft and BibTeX file are:

```text
outputs/manuscript_draft_ieee.tex
outputs/references.bib
```

The draft includes transformer metrics only after the real Colab
`distilbert_outputs.zip` has been imported and verified against the local
dataset manifest.

## Verify Reported Claims

Run this before editing or submitting the manuscript:

```bash
PYTHONPATH=src .venv/bin/python scripts/verify_reported_claims.py
```

The verifier checks that key reported values in the manuscript scaffold and
summary documents match the generated metric tables. The current passing report
is:

```text
outputs/claim_verification_report.json
```

## Audit Submission Package

Run this before venue formatting or upload:

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_submission_package.py
```

The audit checks required outputs, LaTeX figure paths, citation keys, labels,
claim verification status, manifest coverage, placeholder author fields, and
unsupported transformer claims. The current report is:

```text
outputs/submission_package_audit.json
```

## Build Overleaf Package

After the claim verifier and submission audit pass, build the Overleaf-ready
draft package:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_submission_package.py
```

Generated package outputs:

```text
outputs/submission_package/
outputs/submission_package.zip
```

The package includes `main.tex`, `references.bib`, required figures, selected
metric tables, and audit evidence. It intentionally excludes raw GEDE and HC3
data files.

## Refresh Evidence Manifest

```bash
PYTHONPATH=src .venv/bin/python scripts/build_evidence_manifest.py
```

The manifest records SHA-256 hashes, file sizes, and CSV row counts for the
local evidence package:

```text
outputs/evidence_manifest.json
```

## Imported Colab DistilBERT Baseline

The transformer baseline has been imported from the real Colab output zip and
summarized in generated evidence files.

Prepared notebook/package files:

```text
outputs/colab_run_instructions.md
outputs/colab_distilbert_baseline.py
outputs/colab_distilbert_baseline.ipynb
outputs/colab_dataset_manifest.json
outputs/colab_package.zip
```

Refresh the Colab notebook and package with:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_colab_package.py
```

Imported evidence files:

```text
outputs/distilbert_colab_summary.md
outputs/paper_artifacts/tables/distilbert_colab_metrics.csv
outputs/paper_artifacts/tables/distilbert_colab_summary.csv
outputs/paper_artifacts/tables/distilbert_colab_summary_metadata.json
outputs/paper_artifacts/distilbert_import_manifest.json
```

To re-import the returned zip, run:

```bash
PYTHONPATH=src .venv/bin/python scripts/import_transformer_results.py \
  --zip distilbert_outputs.zip \
  --outdir outputs/paper_artifacts \
  --force
```

Then regenerate the DistilBERT summary with:

```bash
PYTHONPATH=src .venv/bin/python scripts/summarize_distilbert_colab.py
```

Do not manually edit transformer metrics in the manuscript. Use only values
from the generated DistilBERT evidence files.

## Paper Integrity Rules

1. Report only values in generated tables, imported transformer outputs, or
   the claim-verification report.
2. Do not use smoke-test outputs as evidence.
3. Do not redistribute raw HC3 data.
4. State that GEDE and HC3 are English public datasets, not an Indian
   institutional deployment study.
5. Get faculty approval before listing them as an author.
