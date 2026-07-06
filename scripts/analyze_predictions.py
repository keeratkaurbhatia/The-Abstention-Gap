#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aigendetect.metrics import binary_metrics


MODEL_LABELS = {
    "word_logreg": "Word TF-IDF LR",
    "char_logreg": "Char TF-IDF LR",
    "hybrid_logreg": "Hybrid LR",
    "nb": "Complement NB",
}


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    enrich = build_enrichment(args.data, args.dataset_name)
    all_bootstrap = []
    all_slices = []

    for pred_path in sorted(run_dir.glob("predictions_*.csv")):
        model = pred_path.stem.replace("predictions_", "")
        predictions = pd.read_csv(pred_path)
        predictions = predictions.merge(enrich, on="row_id", how="left", validate="one_to_one")
        predictions["word_count"] = predictions["word_count"].fillna(-1).astype(int)
        predictions["length_bin"] = make_length_bins(predictions["word_count"])
        predictions["confidence"] = np.maximum(
            predictions[args.prob_col], 1.0 - predictions[args.prob_col]
        )
        predictions["predicted_label"] = (predictions[args.prob_col] >= args.threshold).astype(int)
        predictions["error_type"] = np.select(
            [
                (predictions["label"] == 0) & (predictions["predicted_label"] == 1),
                (predictions["label"] == 1) & (predictions["predicted_label"] == 0),
                predictions["label"] == predictions["predicted_label"],
            ],
            ["false_positive", "false_negative", "correct"],
            default="unknown",
        )

        bootstrap = bootstrap_metrics(
            predictions["label"].to_numpy(),
            predictions[args.prob_col].to_numpy(),
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            threshold=args.threshold,
        )
        bootstrap.insert(0, "model", model)
        bootstrap.insert(1, "model_label", MODEL_LABELS.get(model, model))
        all_bootstrap.append(bootstrap)

        slices = []
        for group_col in ["domain", "length_bin"]:
            slices.append(slice_metrics(predictions, group_col, args.prob_col, args.threshold))
        slices = pd.concat(slices, ignore_index=True)
        slices.insert(0, "model", model)
        slices.insert(1, "model_label", MODEL_LABELS.get(model, model))
        all_slices.append(slices)

    bootstrap_out = pd.concat(all_bootstrap, ignore_index=True)
    slices_out = pd.concat(all_slices, ignore_index=True)

    bootstrap_path = outdir / f"{args.name}_bootstrap_ci.csv"
    slices_path = outdir / f"{args.name}_error_slices.csv"
    metadata_path = outdir / f"{args.name}_analysis_metadata.json"
    bootstrap_out.to_csv(bootstrap_path, index=False)
    slices_out.to_csv(slices_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "data": args.data,
                "dataset_name": args.dataset_name,
                "prob_col": args.prob_col,
                "threshold": args.threshold,
                "n_bootstrap": args.n_bootstrap,
                "seed": args.seed,
                "outputs": {
                    "bootstrap_ci": str(bootstrap_path),
                    "error_slices": str(slices_path),
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"bootstrap_ci": str(bootstrap_path), "error_slices": str(slices_path)}, indent=2))


def build_enrichment(data_path: str, dataset_name: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    text = df["text"].fillna("").astype(str)
    enrichment = pd.DataFrame(
        {
            "row_id": [f"{dataset_name}:{idx}" for idx in df.index],
            "word_count": text.str.split().map(len),
        }
    )
    for col in ["dataset", "contribution_level", "text_author"]:
        if col in df.columns:
            enrichment[col] = df[col]
    return enrichment


def make_length_bins(word_count: pd.Series) -> pd.Series:
    valid = word_count[word_count >= 0]
    if valid.nunique() < 4:
        return pd.Series(["all"] * len(word_count), index=word_count.index)
    bins = pd.qcut(valid, q=4, duplicates="drop")
    out = pd.Series("unknown", index=word_count.index, dtype="object")
    out.loc[valid.index] = bins.astype(str)
    return out


def bootstrap_metrics(
    y_true,
    prob,
    *,
    n_bootstrap: int,
    seed: int,
    threshold: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    prob = np.asarray(prob, dtype=float)
    rows = []
    point = binary_metrics(y_true, prob, threshold=threshold)
    for metric in selected_metric_names():
        rows.append(
            {
                "metric": metric,
                "point": point[metric],
                "ci_low": np.nan,
                "ci_high": np.nan,
                "n": len(y_true),
                "n_bootstrap": n_bootstrap,
            }
        )

    boot = {metric: [] for metric in selected_metric_names()}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        sample_y = y_true[idx]
        sample_prob = prob[idx]
        sample = binary_metrics(sample_y, sample_prob, threshold=threshold)
        for metric in selected_metric_names():
            if not np.isnan(sample[metric]):
                boot[metric].append(sample[metric])

    for row in rows:
        values = np.asarray(boot[row["metric"]], dtype=float)
        if len(values):
            row["ci_low"] = float(np.percentile(values, 2.5))
            row["ci_high"] = float(np.percentile(values, 97.5))
    return pd.DataFrame(rows)


def slice_metrics(df: pd.DataFrame, group_col: str, prob_col: str, threshold: float) -> pd.DataFrame:
    rows = []
    for group_value, group in df.groupby(group_col, dropna=False):
        metrics = binary_metrics(group["label"], group[prob_col], threshold=threshold)
        error_counts = group["error_type"].value_counts().to_dict()
        rows.append(
            {
                "slice_type": group_col,
                "slice_value": str(group_value),
                "n": int(len(group)),
                "accuracy": metrics["accuracy"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "brier": metrics["brier"],
                "ece_10": metrics["ece_10"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
                "false_positive_count": int(error_counts.get("false_positive", 0)),
                "false_negative_count": int(error_counts.get("false_negative", 0)),
            }
        )
    return pd.DataFrame(rows)


def selected_metric_names() -> list[str]:
    return [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "brier",
        "ece_10",
        "false_positive_rate",
        "false_negative_rate",
    ]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze saved prediction files with bootstrap CIs and error slices."
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--dataset-name", default="GEDE-clear")
    parser.add_argument("--outdir", default="outputs/paper_artifacts/tables")
    parser.add_argument("--prob-col", default="prob_calibrated")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    main()

