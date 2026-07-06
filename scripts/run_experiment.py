#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from aigendetect.calibration import ProbabilityCalibrator
from aigendetect.data import (
    dataset_report,
    deduplicate_texts,
    load_text_dataset,
    make_domain_shift_splits,
    make_random_splits,
    stratified_sample,
    write_json,
)
from aigendetect.metrics import abstention_curve, binary_metrics
from aigendetect.models import build_model


def main() -> None:
    args = parse_args()
    started_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.outdir) / f"{started_at}_{args.name}"
    run_dir.mkdir(parents=True, exist_ok=False)

    raw_df = load_text_dataset(
        args.data,
        text_col=args.text_col,
        label_col=args.label_col,
        domain_col=args.domain_col,
        dataset_name=args.dataset_name,
    )
    sampled_df = stratified_sample(raw_df, args.max_rows, args.seed)
    df, dedupe_report = deduplicate_texts(sampled_df)

    if args.task == "within":
        splits = make_random_splits(
            df,
            test_size=args.test_size,
            validation_size=args.validation_size,
            seed=args.seed,
        )
    else:
        splits = make_domain_shift_splits(
            df,
            train_domains=args.train_domain,
            test_domains=args.test_domain,
            validation_size=args.validation_size,
            seed=args.seed,
        )

    metadata = {
        "name": args.name,
        "started_at_utc": started_at,
        "source_path": str(Path(args.data)),
        "task": args.task,
        "models": args.models,
        "seed": args.seed,
        "calibration": args.calibration,
        "max_rows": args.max_rows,
        "raw_dataset_report": dataset_report(raw_df),
        "sampled_dataset_report": dataset_report(sampled_df),
        "deduplicated_dataset_report": dataset_report(df),
        "deduplication": dedupe_report,
        "split_report": splits.split_report,
        "arguments": vars(args),
    }
    write_json(metadata, run_dir / "metadata.json")

    metrics_rows = []
    abstention_rows = []
    for model_name in args.models:
        model_started = time.perf_counter()
        model = build_model(model_name, seed=args.seed)
        model.fit(splits.train["text"], splits.train["label"])
        train_seconds = time.perf_counter() - model_started

        val_prob = positive_probability(model, splits.validation["text"])
        test_prob_raw = positive_probability(model, splits.test["text"])

        inference_started = time.perf_counter()
        _ = positive_probability(model, splits.test["text"])
        inference_seconds = time.perf_counter() - inference_started

        raw_metrics = binary_metrics(splits.test["label"], test_prob_raw)
        metrics_rows.append(
            {
                "model": model_name,
                "probability": "raw",
                "train_seconds": train_seconds,
                "test_inference_seconds": inference_seconds,
                **raw_metrics,
            }
        )

        calibrator = ProbabilityCalibrator(args.calibration)
        calibrator.fit(val_prob, splits.validation["label"])
        test_prob_calibrated = calibrator.transform(test_prob_raw)
        calibrated_metrics = binary_metrics(splits.test["label"], test_prob_calibrated)
        metrics_rows.append(
            {
                "model": model_name,
                "probability": f"calibrated_{args.calibration}",
                "train_seconds": train_seconds,
                "test_inference_seconds": inference_seconds,
                **calibrated_metrics,
            }
        )

        curve = abstention_curve(splits.test["label"], test_prob_calibrated)
        curve.insert(0, "model", model_name)
        curve.insert(1, "probability", f"calibrated_{args.calibration}")
        abstention_rows.extend(curve.to_dict(orient="records"))

        predictions = pd.DataFrame(
            {
                "row_id": splits.test["row_id"].values,
                "domain": splits.test["domain"].values,
                "label": splits.test["label"].values,
                "prob_raw": test_prob_raw,
                "prob_calibrated": test_prob_calibrated,
            }
        )
        predictions.to_csv(run_dir / f"predictions_{model_name}.csv", index=False)

    pd.DataFrame(metrics_rows).to_csv(run_dir / "metrics.csv", index=False)
    pd.DataFrame(abstention_rows).to_csv(run_dir / "abstention.csv", index=False)
    print(json.dumps({"run_dir": str(run_dir)}, indent=2))


def positive_probability(model, texts) -> list[float]:
    probabilities = model.predict_proba(texts)
    class_list = list(model.classes_)
    if 1 not in class_list:
        raise ValueError(f"Model classes do not include positive class 1: {class_list}")
    positive_idx = class_list.index(1)
    return probabilities[:, positive_idx]


def parse_args():
    parser = argparse.ArgumentParser(description="Run reproducible AI-text detector experiments.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--domain-col", default=None)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["word_logreg", "char_logreg", "hybrid_logreg", "nb"],
    )
    parser.add_argument("--task", choices=["within", "domain-shift"], default="within")
    parser.add_argument("--train-domain", nargs="*", default=[])
    parser.add_argument("--test-domain", nargs="*", default=[])
    parser.add_argument("--outdir", default="work/results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.15)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--calibration", choices=["none", "sigmoid", "isotonic"], default="sigmoid")
    args = parser.parse_args()

    if args.task == "domain-shift" and (not args.train_domain or not args.test_domain):
        parser.error("--task domain-shift requires --train-domain and --test-domain.")
    return args


if __name__ == "__main__":
    main()

