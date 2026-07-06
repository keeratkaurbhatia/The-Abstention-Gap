# Travel Handoff Checklist

## Safe To Pause

It is safe for the laptop to sleep now. No long-running local experiment is
currently required.

Completed work is saved in the workspace:

- GEDE preparation and validation
- HC3 preparation and validation
- within-GEDE experiments
- leave-one-domain-out GEDE experiments
- GEDE <-> HC3 cross-dataset experiments
- bootstrap CI and error-slice analyses
- paper artifact tables and figures
- manuscript scaffold
- Colab DistilBERT baseline script

## Do Not Delete

Keep these files/folders:

- `src/`
- `scripts/`
- `requirements.txt`
- `work/data/processed/gede_hc3_combined.csv`
- `work/results/`
- `outputs/`

The large raw/external folders are useful but not part of final paper sharing.

## Next User Action

When you can keep Colab open:

1. Open Google Colab.
2. Enable T4 GPU.
3. Upload/open `outputs/colab_distilbert_baseline.py`.
4. Upload `work/data/processed/gede_hc3_combined.csv` when prompted.
5. Run all cells.
6. Download `distilbert_outputs.zip`.
7. Put `distilbert_outputs.zip` in this workspace.

## Next Assistant Action After Zip Is Available

Run the full quality gate with the returned zip:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_quality_gate.py \
  --distilbert-zip distilbert_outputs.zip \
  --force-import
```

Then compare `outputs/paper_artifacts/tables/distilbert_colab_metrics.csv`
against the lightweight baselines and update the manuscript scaffold.

## Current Best Paper Claim

Do not claim "we built the best AI-text detector."

Current defensible claim:

> AI-generated writing detectors can look strong inside one benchmark, but
> cross-dataset transfer exposes severe failures. Education-facing evaluation
> should report false-positive risk, calibration, abstention, and dataset shift.
