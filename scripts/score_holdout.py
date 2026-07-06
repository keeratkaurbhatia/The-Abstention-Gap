#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from aigendetect.calibration import ProbabilityCalibrator
from aigendetect.data import (
    deduplicate_texts,
    load_text_dataset,
    make_random_splits,
    write_json,
)
from aigendetect.models import build_model


def main() -> None:
    args = parse_args()
    started_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.outdir) / f"{started_at}_{args.name}"
    run_dir.mkdir(parents=True, exist_ok=False)

    clear = load_text_dataset(
        args.train_data,
        text_col=args.text_col,
        label_col=args.label_col,
        domain_col=args.domain_col,
        dataset_name="GEDE-clear",
    )
    clear, dedupe_report = deduplicate_texts(clear)
    splits = make_random_splits(
        clear,
        test_size=args.test_size,
        validation_size=args.validation_size,
        seed=args.seed,
    )

    holdout_raw = pd.read_csv(args.holdout_data)
    if args.text_col not in holdout_raw.columns:
        raise ValueError(f"Holdout file lacks text column {args.text_col!r}.")
    holdout = holdout_raw.copy()
    holdout["text"] = holdout[args.text_col].fillna("").astype(str)
    holdout = holdout[holdout["text"].str.strip().astype(bool)].copy()
    holdout["domain"] = (
        holdout[args.domain_col].fillna("unknown").astype(str)
        if args.domain_col in holdout.columns
        else "unknown"
    )

    metadata = {
        "name": args.name,
        "started_at_utc": started_at,
        "train_data": args.train_data,
        "holdout_data": args.holdout_data,
        "models": args.models,
        "seed": args.seed,
        "calibration": args.calibration,
        "deduplication": dedupe_report,
        "split_report": splits.split_report,
        "holdout_rows": int(len(holdout)),
        "holdout_columns": list(holdout_raw.columns),
    }
    write_json(metadata, run_dir / "metadata.json")

    summaries = []
    for model_name in args.models:
        model = build_model(model_name, seed=args.seed)
        model.fit(splits.train["text"], splits.train["label"])

        val_prob = positive_probability(model, splits.validation["text"])
        calibrator = ProbabilityCalibrator(args.calibration)
        calibrator.fit(val_prob, splits.validation["label"])

        raw_prob = positive_probability(model, holdout["text"])
        calibrated_prob = calibrator.transform(raw_prob)
        scored = holdout.copy()
        scored["prob_raw"] = raw_prob
        scored["prob_calibrated"] = calibrated_prob
        scored["predicted_ai_calibrated"] = (scored["prob_calibrated"] >= 0.5).astype(int)
        scored.to_csv(run_dir / f"holdout_scores_{model_name}.csv", index=False)

        for group_cols in [["contribution_level"], ["domain"], ["domain", "contribution_level"]]:
            available_cols = [col for col in group_cols if col in scored.columns]
            if not available_cols:
                continue
            grouped = (
                scored.groupby(available_cols)
                .agg(
                    n=("prob_calibrated", "size"),
                    mean_prob_ai=("prob_calibrated", "mean"),
                    median_prob_ai=("prob_calibrated", "median"),
                    pct_predicted_ai=("predicted_ai_calibrated", "mean"),
                )
                .reset_index()
            )
            grouped.insert(0, "model", model_name)
            grouped.insert(1, "grouping", "+".join(available_cols))
            summaries.append(grouped)

    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(run_dir / "holdout_summary.csv", index=False)
    else:
        pd.DataFrame().to_csv(run_dir / "holdout_summary.csv", index=False)

    print(json.dumps({"run_dir": str(run_dir)}, indent=2))


def positive_probability(model, texts):
    probabilities = model.predict_proba(texts)
    class_list = list(model.classes_)
    if 1 not in class_list:
        raise ValueError(f"Model classes do not include positive class 1: {class_list}")
    return probabilities[:, class_list.index(1)]


def parse_args():
    parser = argparse.ArgumentParser(description="Score ambiguous/mixed contribution holdout data.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--holdout-data", required=True)
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--domain-col", default="domain")
    parser.add_argument("--models", nargs="+", default=["word_logreg", "char_logreg"])
    parser.add_argument("--outdir", default="work/results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.15)
    parser.add_argument("--calibration", choices=["none", "sigmoid", "isotonic"], default="sigmoid")
    return parser.parse_args()


if __name__ == "__main__":
    main()

