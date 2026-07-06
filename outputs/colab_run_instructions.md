# Colab Run Instructions

## Goal

Run a real DistilBERT transformer baseline and return the generated metrics, so
the paper can compare lightweight baselines against a modern neural baseline.

## Files You Need

Recommended upload/open file:

1. `outputs/colab_distilbert_baseline.ipynb`

Backup notebook-style script:

1. `outputs/colab_distilbert_baseline.py`

Dataset to upload when prompted:

1. `work/data/processed/gede_hc3_combined.csv`

Convenience package:

1. `outputs/colab_package.zip`

The CSV is local data and may be large. Do not redistribute it publicly.
The package zip intentionally does not include the CSV.

The exact local CSV path in this workspace is:

```text
/Users/kekaur/Documents/Codex/2026-06-22/ne/work/data/processed/gede_hc3_combined.csv
```

## Colab Setup

1. Open Google Colab.
2. Runtime -> Change runtime type -> T4 GPU.
3. Upload/open `outputs/colab_distilbert_baseline.ipynb`.
4. Run cells from top to bottom.
5. When prompted, upload `gede_hc3_combined.csv`.
6. Keep the browser tab awake until `distilbert_outputs.zip` downloads.

The notebook verifies the uploaded CSV against `outputs/colab_dataset_manifest.json`
using SHA-256, row count, dataset-group counts, and label counts. If the notebook
raises a dataset validation error, stop and re-upload the exact local CSV instead
of using the generated results.

If Colab disconnects before the final zip is produced, rerun the notebook from
the start. Do not combine partial folders from multiple interrupted runs.

## Expected Warnings / Troubleshooting

Hugging Face token warnings are acceptable for this notebook as long as
`distilbert-base-uncased` downloads successfully. The public model does not
require a token; authentication only affects rate limits.

Warnings about missing or newly initialized classifier-head weights are also
expected. The DistilBERT base checkpoint does not contain the binary
classification head for this task, so that head is trained during the notebook.

If Colab raises:

```text
TypeError: Trainer.__init__() got an unexpected keyword argument 'tokenizer'
```

use the latest notebook in this package. It uses version-compatible Trainer
initialization with `processing_class` when Colab's Transformers version
requires it.

## Expected Runtime

Approximate on free T4 Colab:

- Within-GEDE DistilBERT: 5-10 minutes.
- HC3-sample -> GEDE: 15-30 minutes.
- GEDE -> HC3-sample: 10-20 minutes.

Total expected: 30-60 minutes.

## Output To Send Back

At the end Colab downloads:

`distilbert_outputs.zip`

Send that zip back into this workspace. I will parse the metrics and compare
them against the real classical baseline results.

A valid zip must contain:

- `summary_metrics.json`
- `colab_run_manifest.json`
- `within_gede_distilbert/metrics.json`
- `train_hc3_sample_test_gede_distilbert/metrics.json`
- `train_gede_test_hc3_sample_distilbert/metrics.json`
- matching `predictions_no_text.csv` files for all three runs

## Do Not Report Yet

Do not manually type metrics into the paper. We will only use metrics from:

- `distilbert_outputs/summary_metrics.json`
- `distilbert_outputs/colab_run_manifest.json`
- per-run `metrics.json`
- per-run `predictions_no_text.csv`

The local importer also rejects the zip if the Colab manifest does not match the
local dataset manifest.

## Local Import Command

After Colab downloads `distilbert_outputs.zip`, place it in this workspace root:

```text
/Users/kekaur/Documents/Codex/2026-06-22/ne/distilbert_outputs.zip
```

Then rerun the full gate with the real zip:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_quality_gate.py \
  --distilbert-zip distilbert_outputs.zip \
  --force-import
```

If only the importer is needed, run:

```bash
PYTHONPATH=src .venv/bin/python scripts/import_transformer_results.py \
  --zip distilbert_outputs.zip \
  --outdir outputs/paper_artifacts \
  --force
```

The full gate is preferred because it rebuilds the tables, evidence manifest,
submission package, and audits after importing the transformer metrics.
