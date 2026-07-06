#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from aigendetect.metrics import binary_metrics


SETTINGS = [
    {
        "setting": "Within-GEDE",
        "prediction_file": "work/results/20260622T100054Z_gede_clear_within_baseline/predictions_word_logreg.csv",
        "primary_table": "outputs/paper_artifacts/tables/within_dataset_calibrated_metrics.csv",
        "primary_filter": {"model": "word_logreg"},
    },
    {
        "setting": "Held-out BAWE",
        "prediction_file": "work/results/20260622T100432Z_gede_domainshift_test_bawe_extended_abstention/predictions_word_logreg.csv",
        "primary_table": "outputs/paper_artifacts/tables/domain_shift_calibrated_metrics.csv",
        "primary_filter": {"heldout_domain": "BAWE", "model": "word_logreg"},
    },
    {
        "setting": "GEDE -> HC3",
        "prediction_file": "work/results/20260622T103321Z_cross_train_gede_test_hc3/predictions_word_logreg.csv",
        "primary_table": "outputs/paper_artifacts/tables/cross_dataset_calibrated_metrics.csv",
        "primary_filter": {"transfer_setting": "GEDE -> HC3", "model": "word_logreg"},
    },
    {
        "setting": "HC3 -> GEDE",
        "prediction_file": "work/results/20260622T103532Z_cross_train_hc3_test_gede/predictions_nb.csv",
        "primary_table": "outputs/paper_artifacts/tables/cross_dataset_calibrated_metrics.csv",
        "primary_filter": {"transfer_setting": "HC3 -> GEDE", "model": "nb"},
    },
]

BASELINES = [
    ("always_human", 0.0),
    ("always_ai", 1.0),
]

KEEP_COLUMNS = [
    "setting",
    "model",
    "n",
    "positive_rate",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "brier",
    "false_positive_rate",
    "false_negative_rate",
    "tp",
    "fp",
    "tn",
    "fn",
    "source",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    rows = []
    for spec in SETTINGS:
        labels = read_labels(root, spec["prediction_file"])
        rows.extend(trivial_rows(spec, labels))
        rows.append(primary_model_row(root, spec, labels))

    summary = pd.DataFrame(rows)[KEEP_COLUMNS]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    out_md.write_text(render_markdown(summary), encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "summary_csv": args.out_csv,
                "summary_markdown": args.out_md,
                "settings": SETTINGS,
                "notes": [
                    "Trivial baselines are computed from each saved test prediction file's labels.",
                    "always_human uses probability 0.0; always_ai uses probability 1.0.",
                    "majority_class uses the observed test-set majority class for that setting.",
                    "Primary model rows are copied from generated calibrated-metrics tables.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(out_csv), "summary_md": str(out_md)}, indent=2))


def read_labels(root: Path, rel_path: str) -> np.ndarray:
    path = root / rel_path
    if not path.exists():
        raise FileNotFoundError(path)
    labels = pd.read_csv(path, usecols=["label"])["label"].to_numpy(dtype=int)
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError(f"Labels in {path} are not binary 0/1")
    return labels


def trivial_rows(spec: dict, labels: np.ndarray) -> list[dict]:
    rows = []
    positive_rate = float(labels.mean())
    majority_prob = 1.0 if positive_rate >= 0.5 else 0.0
    baselines = [*BASELINES, ("majority_class", majority_prob)]
    for name, prob in baselines:
        metrics = binary_metrics(labels, np.full(len(labels), prob))
        rows.append(format_metric_row(spec["setting"], name, positive_rate, metrics, "computed_from_test_labels"))
    return rows


def primary_model_row(root: Path, spec: dict, labels: np.ndarray) -> dict:
    table = pd.read_csv(root / spec["primary_table"])
    mask = pd.Series(True, index=table.index)
    for column, value in spec["primary_filter"].items():
        mask &= table[column] == value
    selected = table[mask]
    if selected.empty:
        raise ValueError(f"No primary model row found for {spec['setting']}")
    row = selected.iloc[0]
    metrics = {
        "n": int(len(labels)),
        "accuracy": row["accuracy"],
        "precision": row["precision"],
        "recall": row["recall"],
        "f1": row["f1"],
        "roc_auc": row["roc_auc"],
        "brier": row["brier"],
        "false_positive_rate": row["false_positive_rate"],
        "false_negative_rate": row["false_negative_rate"],
        "tp": np.nan,
        "fp": np.nan,
        "tn": np.nan,
        "fn": np.nan,
    }
    return format_metric_row(
        spec["setting"],
        str(row["model"]),
        float(labels.mean()),
        metrics,
        spec["primary_table"],
    )


def format_metric_row(setting: str, model: str, positive_rate: float, metrics: dict, source: str) -> dict:
    return {
        "setting": setting,
        "model": model,
        "n": int(metrics["n"]),
        "positive_rate": positive_rate,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "brier": metrics["brier"],
        "false_positive_rate": metrics["false_positive_rate"],
        "false_negative_rate": metrics["false_negative_rate"],
        "tp": metrics.get("tp", np.nan),
        "fp": metrics.get("fp", np.nan),
        "tn": metrics.get("tn", np.nan),
        "fn": metrics.get("fn", np.nan),
        "source": source,
    }


def render_markdown(summary: pd.DataFrame) -> str:
    focus = summary[summary["model"].isin(["majority_class", "word_logreg", "nb"])].copy()
    lines = [
        "# Trivial Baseline Comparison",
        "",
        "This file is generated from saved test labels and calibrated metric tables.",
        "It checks whether the reported primary models improve over simple class-prior baselines.",
        "",
        "| Setting | Model | n | Positive rate | Accuracy | F1 | FPR | FNR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in focus.iterrows():
        lines.append(
            "| {setting} | {model} | {n} | {positive_rate:.4f} | {accuracy:.4f} | "
            "{f1:.4f} | {fpr:.4f} | {fnr:.4f} |".format(
                setting=row["setting"],
                model=row["model"],
                n=int(row["n"]),
                positive_rate=float(row["positive_rate"]),
                accuracy=float(row["accuracy"]),
                f1=float(row["f1"]),
                fpr=float(row["false_positive_rate"]),
                fnr=float(row["false_negative_rate"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Majority-class baselines expose class imbalance and are not competitive with within-GEDE performance.",
            "- GEDE -> HC3 is weak enough that the primary model's F1 is low, but it still differs from an always-human HC3 majority baseline by detecting some AI responses.",
            "- Always-human and always-AI rows are retained in the CSV for auditability.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize trivial baselines for key test settings.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/trivial_baseline_comparison.csv",
    )
    parser.add_argument("--out-md", default="outputs/trivial_baseline_comparison.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/trivial_baseline_comparison_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
