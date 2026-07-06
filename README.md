# AI-Generated Student Writing Detection

Research scaffold for an empirical paper on calibration-aware detection of
AI-generated student-style writing. This is not a review-paper project. The
current workspace contains real GEDE and HC3-derived experiment outputs under
`work/results/` and paper-facing artifacts under `outputs/`.

## Research Target

Working title:

> When Should AI-Generated Text Detectors Abstain? A Calibration- and
> Shift-Aware Study of Educational Writing Detection

Core idea: evaluate AI-generated text detectors not only by accuracy/F1, but
also by false-positive risk, calibration quality, abstention behavior,
cross-domain robustness, cross-dataset transfer, and mixed-contribution writing.

The current strongest claim is intentionally conservative: high aggregate
performance can hide education-relevant false-positive risk and poor transfer.
Do not claim universal detector reliability from these experiments.

## Data Schema

Place real datasets under `work/data/raw/` or `work/data/processed/`.

The experiment scripts expect a CSV or Parquet file with at least:

| column | meaning |
| --- | --- |
| `text` | the student/human/AI answer text |
| `label` | `0`/`human` for human text, `1`/`ai`/`generated` for AI text |
| `domain` | optional but strongly recommended, e.g. `essay`, `qa`, `science` |

No paper metric should be reported from synthetic or smoke-test data.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Validate A Dataset

```bash
python scripts/validate_dataset.py \
  --data work/data/processed/your_dataset.csv \
  --text-col text \
  --label-col label \
  --domain-col domain \
  --out work/results/dataset_validation.json
```

## Run A Baseline Experiment

```bash
python scripts/run_experiment.py \
  --name first_real_run \
  --data work/data/processed/your_dataset.csv \
  --text-col text \
  --label-col label \
  --domain-col domain \
  --models word_logreg char_logreg hybrid_logreg nb \
  --outdir work/results
```

Domain-shift run:

```bash
python scripts/run_experiment.py \
  --name train_essay_test_qa \
  --data work/data/processed/your_dataset.csv \
  --text-col text \
  --label-col label \
  --domain-col domain \
  --task domain-shift \
  --train-domain essay \
  --test-domain qa \
  --models word_logreg char_logreg hybrid_logreg \
  --outdir work/results
```

## Output Files

Each run creates a timestamped folder under `work/results/` with:

- `metadata.json`: run settings, split sizes, deduplication report
- `metrics.csv`: raw and calibrated model metrics
- `abstention.csv`: coverage/abstention tradeoffs
- `predictions_<model>.csv`: non-text prediction audit trail

## Regenerate Paper Artifacts

Recommended full quality gate:

```bash
PYTHONPATH=src python scripts/run_quality_gate.py
```

If you have a real Colab `distilbert_outputs.zip`, import it as part of the
same gate:

```bash
PYTHONPATH=src python scripts/run_quality_gate.py \
  --distilbert-zip distilbert_outputs.zip \
  --force-import
```

The runner writes:

```text
outputs/quality_gate_run_report.json
```

Individual commands, useful for debugging a specific step:

```bash
PYTHONPATH=src python scripts/make_paper_artifacts.py
PYTHONPATH=src python scripts/verify_reported_claims.py
PYTHONPATH=src python scripts/audit_submission_package.py
PYTHONPATH=src python scripts/build_submission_package.py
PYTHONPATH=src python scripts/build_evidence_manifest.py
```

Primary user-facing files:

- `outputs/paper_artifacts/paper_artifacts_summary.md`
- `outputs/paper_artifacts/tables/`
- `outputs/paper_artifacts/figures/`
- `outputs/paper_artifacts/tables/calibration_summary.csv`
- `outputs/slice_risk_summary.md`
- `outputs/abstention_operating_points.md`
- `outputs/trivial_baseline_comparison.md`
- `outputs/manuscript_draft_ieee.tex`
- `outputs/references.bib`
- `outputs/claim_verification_report.json`
- `outputs/manuscript_preflight_report.md`
- `outputs/submission_package_audit.json`
- `outputs/experiment_integrity_report.md`
- `outputs/data_provenance_report.md`
- `outputs/release_package_audit.json`
- `outputs/submission_package/`
- `outputs/submission_package.zip`
- `outputs/evidence_manifest.json`
- `outputs/quality_gate_run_report.json`
- `outputs/submission_readiness_plan.md`
- `outputs/authorship_and_submission_checklist.md`

## Transformer Baseline Status

The local implementation now includes an imported and validated DistilBERT
Colab baseline. The remaining submission work is venue-specific formatting,
author/affiliation replacement, final PDF rendering, and similarity/format
checks. See:

- `outputs/colab_run_instructions.md`
- `outputs/colab_distilbert_baseline.py`
- `outputs/colab_distilbert_baseline.ipynb`
- `outputs/colab_package.zip`
- `outputs/distilbert_colab_summary.md`

Build or refresh the Colab package with:

```bash
PYTHONPATH=src python scripts/build_colab_package.py
```
