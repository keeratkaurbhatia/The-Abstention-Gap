#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd


EXPECTED_RUNS = [
    "within_gede_distilbert",
    "train_hc3_sample_test_gede_distilbert",
    "train_gede_test_hc3_sample_distilbert",
]


def main() -> None:
    args = parse_args()
    zip_path = Path(args.zip)
    outdir = Path(args.outdir)
    extract_dir = outdir / "distilbert_outputs_extracted"
    tables_dir = outdir / "tables"
    outdir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    if extract_dir.exists() and not args.force:
        raise FileExistsError(
            f"{extract_dir} already exists. Pass --force after confirming this is the right zip."
        )
    if extract_dir.exists():
        import shutil

        shutil.rmtree(extract_dir)

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)

    root = find_distilbert_root(extract_dir)
    colab_manifest_path = root / "colab_run_manifest.json"
    colab_manifest = (
        json.loads(colab_manifest_path.read_text(encoding="utf-8"))
        if colab_manifest_path.exists()
        else None
    )
    if colab_manifest is None:
        raise ValueError(f"Missing required Colab run manifest: {colab_manifest_path}")
    local_manifest_path = outdir.parent / "colab_dataset_manifest.json"
    if not local_manifest_path.exists():
        raise FileNotFoundError(
            f"Missing local dataset manifest for Colab validation: {local_manifest_path}"
        )
    local_dataset_manifest = json.loads(local_manifest_path.read_text(encoding="utf-8"))
    validate_dataset_manifest(colab_manifest, local_dataset_manifest)

    rows = []
    missing = []
    row_mismatches = []
    for run_name in EXPECTED_RUNS:
        metrics_path = root / run_name / "metrics.json"
        predictions_path = root / run_name / "predictions_no_text.csv"
        if not metrics_path.exists() or not predictions_path.exists():
            missing.append(run_name)
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        predictions = pd.read_csv(predictions_path)
        prediction_rows = int(len(predictions))
        expected_rows = metrics.get("n") or metrics.get("test_rows")
        if expected_rows is not None and int(expected_rows) != prediction_rows:
            row_mismatches.append(
                {
                    "run_name": run_name,
                    "metrics_rows": int(expected_rows),
                    "prediction_rows": prediction_rows,
                }
            )
        rows.append(
            {
                "run_name": run_name,
                "model": metrics.get("model", "distilbert"),
                "n": metrics.get("n"),
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "roc_auc": metrics.get("roc_auc"),
                "average_precision": metrics.get("average_precision"),
                "brier": metrics.get("brier"),
                "false_positive_rate": metrics.get("false_positive_rate"),
                "false_negative_rate": metrics.get("false_negative_rate"),
                "train_seconds": metrics.get("train_seconds"),
                "train_rows": metrics.get("train_rows"),
                "validation_rows": metrics.get("validation_rows"),
                "test_rows": metrics.get("test_rows"),
                "prediction_rows": prediction_rows,
                "metrics_path": str(metrics_path),
                "predictions_path": str(predictions_path),
            }
        )

    if missing:
        raise ValueError(f"Missing expected DistilBERT run outputs: {missing}")
    if row_mismatches:
        raise ValueError(f"DistilBERT prediction row counts do not match metrics: {row_mismatches}")

    summary = pd.DataFrame(rows)
    summary_path = tables_dir / "distilbert_colab_metrics.csv"
    manifest_path = outdir / "distilbert_import_manifest.json"
    summary.to_csv(summary_path, index=False)
    manifest = {
        "zip": str(zip_path),
        "extract_dir": str(extract_dir),
        "root": str(root),
        "summary_csv": str(summary_path),
        "expected_runs": EXPECTED_RUNS,
        "colab_run_manifest": str(colab_manifest_path),
        "local_dataset_manifest": str(local_manifest_path),
        "dataset_sha256": colab_manifest.get("dataset_sha256"),
        "expected_dataset_sha256": local_dataset_manifest.get("sha256"),
        "dataset_rows_after_empty_text_filter": colab_manifest.get(
            "dataset_rows_after_empty_text_filter"
        ),
        "expected_dataset_rows": local_dataset_manifest.get("rows"),
        "dataset_group_counts": colab_manifest.get("dataset_group_counts"),
        "expected_dataset_group_counts": local_dataset_manifest.get("dataset_counts"),
        "label_counts": colab_manifest.get("label_counts"),
        "expected_label_counts": local_dataset_manifest.get("label_counts"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def find_distilbert_root(extract_dir: Path) -> Path:
    candidates = [path for path in extract_dir.rglob("summary_metrics.json")]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one summary_metrics.json in {extract_dir}, found {len(candidates)}."
        )
    return candidates[0].parent


def validate_dataset_manifest(colab_manifest: dict, local_manifest: dict) -> None:
    checks = [
        (
            "dataset_sha256",
            colab_manifest.get("dataset_sha256"),
            local_manifest.get("sha256"),
        ),
        (
            "dataset_rows_after_empty_text_filter",
            colab_manifest.get("dataset_rows_after_empty_text_filter"),
            local_manifest.get("rows"),
        ),
        (
            "dataset_group_counts",
            normalize_counts(colab_manifest.get("dataset_group_counts")),
            normalize_counts(local_manifest.get("dataset_counts")),
        ),
        (
            "label_counts",
            normalize_counts(colab_manifest.get("label_counts")),
            normalize_counts(local_manifest.get("label_counts")),
        ),
    ]
    mismatches = [
        {"field": field, "observed": observed, "expected": expected}
        for field, observed, expected in checks
        if observed != expected
    ]
    if mismatches:
        raise ValueError(
            "Colab dataset manifest does not match the local dataset manifest: "
            f"{mismatches}"
        )


def normalize_counts(counts) -> dict:
    if counts is None:
        return {}
    return {str(key): int(value) for key, value in counts.items()}


def parse_args():
    parser = argparse.ArgumentParser(description="Import DistilBERT Colab output zip.")
    parser.add_argument("--zip", required=True, help="Path to distilbert_outputs.zip from Colab.")
    parser.add_argument("--outdir", default="outputs/paper_artifacts")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
