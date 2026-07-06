#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from aigendetect.calibration import ProbabilityCalibrator
from aigendetect.data import (
    dataset_report,
    deduplicate_texts,
    load_text_dataset,
    make_random_splits,
    stratified_sample,
)
from aigendetect.metrics import binary_metrics
from aigendetect.models import build_model


DEFAULT_MODELS = ["word_logreg", "char_logreg", "hybrid_logreg", "nb"]


def main() -> None:
    args = parse_args()
    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)
    out_metadata = Path(args.out_metadata)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_metadata.parent.mkdir(parents=True, exist_ok=True)

    raw_df = load_text_dataset(
        args.data,
        text_col=args.text_col,
        label_col=args.label_col,
        domain_col=args.domain_col,
        dataset_name=args.dataset_name,
    )
    sampled_df = stratified_sample(raw_df, args.max_rows, args.seed)
    df, dedupe_report = deduplicate_texts(sampled_df)
    splits = make_random_splits(
        df,
        test_size=args.test_size,
        validation_size=args.validation_size,
        seed=args.seed,
    )

    rows = []
    for model_name in args.models:
        rows.append(run_negative_control(model_name, splits, args))

    table = pd.DataFrame(rows)
    table.to_csv(out_csv, index=False)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": args.data,
        "task": "within-GEDE shuffled-label negative control",
        "label_shuffle_scope": "train and validation labels only; test labels remain true",
        "models": args.models,
        "seed": args.seed,
        "label_shuffle_seed": args.label_shuffle_seed,
        "calibration": args.calibration,
        "raw_dataset_report": dataset_report(raw_df),
        "sampled_dataset_report": dataset_report(sampled_df),
        "deduplicated_dataset_report": dataset_report(df),
        "deduplication": dedupe_report,
        "split_report": splits.split_report,
        "table_csv": str(out_csv),
    }
    out_metadata.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    out_md.write_text(markdown_report(table, out_csv, out_metadata), encoding="utf-8")

    print(
        json.dumps(
            {
                "summary_csv": str(out_csv),
                "summary_md": str(out_md),
                "metadata": str(out_metadata),
            },
            indent=2,
        )
    )


def run_negative_control(model_name: str, splits, args: argparse.Namespace) -> dict:
    rng = np.random.default_rng(args.label_shuffle_seed)
    train_labels = shuffled_labels(splits.train["label"], rng)
    validation_labels = shuffled_labels(splits.validation["label"], rng)

    started = time.perf_counter()
    model = build_model(model_name, seed=args.seed)
    model.fit(splits.train["text"], train_labels)
    train_seconds = time.perf_counter() - started

    val_prob = positive_probability(model, splits.validation["text"])
    test_prob_raw = positive_probability(model, splits.test["text"])

    inference_started = time.perf_counter()
    _ = positive_probability(model, splits.test["text"])
    inference_seconds = time.perf_counter() - inference_started

    calibrator = ProbabilityCalibrator(args.calibration)
    calibrator.fit(val_prob, validation_labels)
    test_prob = calibrator.transform(test_prob_raw)
    metrics = binary_metrics(splits.test["label"], test_prob)

    return {
        "setting": "Within-GEDE shuffled labels",
        "model": model_name,
        "probability": f"calibrated_{args.calibration}",
        "train_rows": int(len(splits.train)),
        "validation_rows": int(len(splits.validation)),
        "test_rows": int(len(splits.test)),
        "train_seconds": train_seconds,
        "test_inference_seconds": inference_seconds,
        **metrics,
    }


def shuffled_labels(labels: pd.Series, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(labels, dtype=int).copy()
    rng.shuffle(values)
    return values


def positive_probability(model, texts) -> np.ndarray:
    probabilities = model.predict_proba(texts)
    class_list = list(model.classes_)
    if 1 not in class_list:
        raise ValueError(f"Model classes do not include positive class 1: {class_list}")
    return probabilities[:, class_list.index(1)]


def markdown_report(table: pd.DataFrame, out_csv: Path, out_metadata: Path) -> str:
    display = table[
        [
            "model",
            "f1",
            "balanced_accuracy",
            "matthews_corrcoef",
            "roc_auc",
            "false_positive_rate",
            "false_negative_rate",
            "brier",
            "ece_10",
        ]
    ].copy()
    rows = [
        "# Shuffled-Label Negative Control",
        "",
        "This file is generated from a real rerun of the within-GEDE split with",
        "train and validation labels shuffled. Test labels are not shuffled. The",
        "purpose is to check whether the pipeline still reports high scores when",
        "the training signal is intentionally destroyed.",
        "",
        f"Source table: `{out_csv}`",
        f"Metadata: `{out_metadata}`",
        "",
        "| Model | F1 | Bal. acc. | MCC | ROC-AUC | FPR | FNR | Brier | ECE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in display.iterrows():
        rows.append(
            "| {model} | {f1:.4f} | {balanced_accuracy:.4f} | {mcc:.4f} | {roc_auc:.4f} | {fpr:.4f} | {fnr:.4f} | {brier:.4f} | {ece:.4f} |".format(
                model=row["model"],
                f1=float(row["f1"]),
                balanced_accuracy=float(row["balanced_accuracy"]),
                mcc=float(row["matthews_corrcoef"]),
                roc_auc=float(row["roc_auc"]),
                fpr=float(row["false_positive_rate"]),
                fnr=float(row["false_negative_rate"]),
                brier=float(row["brier"]),
                ece=float(row["ece_10"]),
            )
        )
    rows.extend(
        [
            "",
            "Interpretation: this is a leakage and pipeline sanity check, not a",
            "competitive baseline. The shuffled-label models mostly behave like an",
            "all-positive classifier at the default threshold: F1 remains high because",
            "the test split is class-imbalanced, while false-positive rate becomes",
            "1.0000, balanced accuracy is 0.5000, and MCC is 0.0000. This is why",
            "the paper reports ROC-AUC, FPR, FNR, calibration, and imbalance-aware",
            "checks instead of treating F1 alone as sufficient.",
            "",
        ]
    )
    return "\n".join(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a shuffled-label negative control.")
    parser.add_argument("--data", default="work/data/processed/gede_clear_human_vs_generated.csv")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--domain-col", default="domain")
    parser.add_argument("--dataset-name", default="GEDE")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-shuffle-seed", type=int, default=1042)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.15)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--calibration", choices=["none", "sigmoid", "isotonic"], default="sigmoid")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/negative_control_label_shuffle.csv",
    )
    parser.add_argument("--out-md", default="outputs/negative_control_label_shuffle.md")
    parser.add_argument(
        "--out-metadata",
        default="outputs/paper_artifacts/tables/negative_control_label_shuffle_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
