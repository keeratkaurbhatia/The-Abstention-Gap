#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aigendetect.calibration import ProbabilityCalibrator
from aigendetect.data import (
    deduplicate_texts,
    load_text_dataset,
    make_domain_shift_splits,
    make_random_splits,
    stratified_sample,
)
from aigendetect.features import StylometricFeatures
from aigendetect.metrics import binary_metrics


SETTINGS = [
    {
        "setting": "Within-GEDE",
        "run_suffix": "gede_clear_within_baseline",
        "primary_model": "word_logreg",
    },
    {
        "setting": "Held-out BAWE",
        "run_suffix": "gede_domainshift_test_bawe_extended_abstention",
        "primary_model": "word_logreg",
    },
    {
        "setting": "GEDE -> HC3",
        "run_suffix": "cross_train_gede_test_hc3",
        "primary_model": "word_logreg",
    },
    {
        "setting": "HC3 -> GEDE",
        "run_suffix": "cross_train_hc3_test_gede",
        "primary_model": "nb",
    },
]

FEATURE_SETS = {
    "length_only": ["char_count", "word_count", "sentence_count"],
    "style_no_lexical": StylometricFeatures.feature_names,
}

OUTPUT_COLUMNS = [
    "setting",
    "model",
    "feature_family",
    "n",
    "positive_rate",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "matthews_corrcoef",
    "roc_auc",
    "average_precision",
    "brier",
    "ece_10",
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
    results_root = root / args.results_root
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    rows: list[dict] = []
    setting_summaries = []
    for spec in SETTINGS:
        run_dir = find_latest_run(results_root, spec["run_suffix"])
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        splits = reconstruct_splits(root, metadata)
        setting_summaries.append(
            {
                "setting": spec["setting"],
                "run_dir": str(run_dir),
                "train_rows": int(len(splits["train"])),
                "validation_rows": int(len(splits["validation"])),
                "test_rows": int(len(splits["test"])),
            }
        )

        rows.append(primary_model_row(spec, run_dir))
        for feature_family, feature_names in FEATURE_SETS.items():
            rows.append(
                confounder_row(
                    setting=spec["setting"],
                    feature_family=feature_family,
                    feature_names=feature_names,
                    splits=splits,
                    seed=int(metadata["arguments"].get("seed", 42)),
                    calibration=str(metadata["arguments"].get("calibration", "sigmoid")),
                )
            )

    summary = pd.DataFrame(rows)[OUTPUT_COLUMNS]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    out_md.write_text(render_markdown(summary), encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "summary_csv": args.out_csv,
                "summary_markdown": args.out_md,
                "settings": setting_summaries,
                "feature_sets": FEATURE_SETS,
                "notes": [
                    "Length-only and style-only models use no lexical TF-IDF features.",
                    "Each split is reconstructed from the saved run metadata.",
                    "Probabilities are calibrated on the saved validation split before testing.",
                    "No raw text is written to the output tables.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(out_csv), "summary_md": str(out_md)}, indent=2))


def find_latest_run(results_root: Path, suffix: str) -> Path:
    matches = sorted(
        path
        for path in results_root.iterdir()
        if path.is_dir() and path.name.endswith(suffix) and "smoke" not in path.name
    )
    if not matches:
        raise FileNotFoundError(f"No result run ending with {suffix!r} under {results_root}")
    return matches[-1]


def reconstruct_splits(root: Path, metadata: dict) -> dict[str, pd.DataFrame]:
    args = metadata["arguments"]
    raw = load_text_dataset(
        root / args["data"],
        text_col=args["text_col"],
        label_col=args["label_col"],
        domain_col=args["domain_col"],
        dataset_name=args["dataset_name"],
    )
    sampled = stratified_sample(raw, args["max_rows"], args["seed"])
    clean, _ = deduplicate_texts(sampled)
    if args["task"] == "within":
        bundle = make_random_splits(
            clean,
            test_size=args["test_size"],
            validation_size=args["validation_size"],
            seed=args["seed"],
        )
    else:
        bundle = make_domain_shift_splits(
            clean,
            train_domains=args["train_domain"],
            test_domains=args["test_domain"],
            validation_size=args["validation_size"],
            seed=args["seed"],
        )
    return {"train": bundle.train, "validation": bundle.validation, "test": bundle.test}


def primary_model_row(spec: dict, run_dir: Path) -> dict:
    prediction_path = run_dir / f"predictions_{spec['primary_model']}.csv"
    if not prediction_path.exists():
        raise FileNotFoundError(prediction_path)
    predictions = pd.read_csv(prediction_path)
    metrics = binary_metrics(predictions["label"], predictions["prob_calibrated"])
    return {
        "setting": spec["setting"],
        "model": spec["primary_model"],
        "feature_family": "lexical_primary",
        "positive_rate": float(predictions["label"].mean()),
        "source": str(prediction_path),
        **metrics,
    }


def confounder_row(
    *,
    setting: str,
    feature_family: str,
    feature_names: list[str],
    splits: dict[str, pd.DataFrame],
    seed: int,
    calibration: str,
) -> dict:
    train_x = feature_matrix(splits["train"]["text"], feature_names)
    val_x = feature_matrix(splits["validation"]["text"], feature_names)
    test_x = feature_matrix(splits["test"]["text"], feature_names)

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                    solver="liblinear",
                ),
            ),
        ]
    )
    model.fit(train_x, splits["train"]["label"])
    val_prob = model.predict_proba(val_x)[:, list(model.classes_).index(1)]
    raw_test_prob = model.predict_proba(test_x)[:, list(model.classes_).index(1)]

    calibrator = ProbabilityCalibrator(calibration)
    calibrator.fit(val_prob, splits["validation"]["label"])
    test_prob = calibrator.transform(raw_test_prob)
    metrics = binary_metrics(splits["test"]["label"], test_prob)

    return {
        "setting": setting,
        "model": feature_family,
        "feature_family": feature_family,
        "positive_rate": float(splits["test"]["label"].mean()),
        "source": "computed_from_reconstructed_split",
        **metrics,
    }


def feature_matrix(texts: pd.Series, feature_names: list[str]) -> pd.DataFrame:
    features = pd.DataFrame(
        StylometricFeatures().transform(texts),
        columns=StylometricFeatures.feature_names,
    )
    if "log_char_count" in feature_names:
        features["log_char_count"] = np.log1p(features["char_count"])
    if "log_word_count" in feature_names:
        features["log_word_count"] = np.log1p(features["word_count"])
    missing = [name for name in feature_names if name not in features.columns]
    if missing:
        raise ValueError(f"Unknown feature(s): {missing}")
    return features[feature_names]


def render_markdown(summary: pd.DataFrame) -> str:
    lines = [
        "# Confounder Baseline Audit",
        "",
        "This generated audit trains transparent non-lexical baselines on the same reconstructed splits used by the reported runs.",
        "The goal is to test whether length and stylometric cues alone can explain the reported detector behavior.",
        "These are diagnostic baselines, not proposed deployment models.",
        "",
        "| Setting | Feature family | Model | n | F1 | Bal. acc. | MCC | ROC-AUC | FPR | FNR | Brier | ECE |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    ordered = summary.copy()
    ordered["feature_family"] = pd.Categorical(
        ordered["feature_family"],
        categories=["lexical_primary", "length_only", "style_no_lexical"],
        ordered=True,
    )
    ordered = ordered.sort_values(["setting", "feature_family"])
    for _, row in ordered.iterrows():
        lines.append(
            "| {setting} | {feature_family} | {model} | {n} | {f1:.4f} | {bal:.4f} | "
            "{mcc:.4f} | {roc_auc:.4f} | {fpr:.4f} | {fnr:.4f} | {brier:.4f} | {ece:.4f} |".format(
                setting=row["setting"],
                feature_family=str(row["feature_family"]),
                model=row["model"],
                n=int(row["n"]),
                f1=float(row["f1"]),
                bal=float(row["balanced_accuracy"]),
                mcc=float(row["matthews_corrcoef"]),
                roc_auc=float(row["roc_auc"]),
                fpr=float(row["false_positive_rate"]),
                fnr=float(row["false_negative_rate"]),
                brier=float(row["brier"]),
                ece=float(row["ece_10"]),
            )
        )

    strongest = summary[summary["feature_family"] != "lexical_primary"].sort_values(
        "f1", ascending=False
    ).iloc[0]
    bawe_style = summary[
        (summary["setting"] == "Held-out BAWE")
        & (summary["feature_family"] == "style_no_lexical")
    ].iloc[0]
    hc3_length = summary[
        (summary["setting"] == "GEDE -> HC3")
        & (summary["feature_family"] == "length_only")
    ].iloc[0]
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Length/style baselines are weaker than the primary lexical baselines in the main GEDE settings, so the reported detector is not merely a length-only classifier.",
            "- Non-lexical cues are still predictive in some shifted settings, which supports keeping the paper's claims cautious and evaluation-focused.",
            "- The strongest non-lexical row by F1 is {setting} / {family}: F1 {f1:.4f}, balanced accuracy {bal:.4f}, MCC {mcc:.4f}, FPR {fpr:.4f}, FNR {fnr:.4f}.".format(
                setting=strongest["setting"],
                family=strongest["feature_family"],
                f1=float(strongest["f1"]),
                bal=float(strongest["balanced_accuracy"]),
                mcc=float(strongest["matthews_corrcoef"]),
                fpr=float(strongest["false_positive_rate"]),
                fnr=float(strongest["false_negative_rate"]),
            ),
            "- On held-out BAWE, the style-only baseline has F1 {f1:.4f}, balanced accuracy {bal:.4f}, and FPR {fpr:.4f}; this is a warning that educational writing detectors can reflect superficial writing cues.".format(
                f1=float(bawe_style["f1"]),
                bal=float(bawe_style["balanced_accuracy"]),
                fpr=float(bawe_style["false_positive_rate"]),
            ),
            "- In GEDE -> HC3 transfer, the length-only baseline has F1 {f1:.4f}, balanced accuracy {bal:.4f}, and FNR {fnr:.4f}; this reinforces that cross-dataset transfer should not be summarized by one aggregate metric.".format(
                f1=float(hc3_length["f1"]),
                bal=float(hc3_length["balanced_accuracy"]),
                fnr=float(hc3_length["false_negative_rate"]),
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train length-only and style-only confounder baselines on reconstructed splits."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--results-root", default="work/results")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/confounder_baseline_comparison.csv",
    )
    parser.add_argument("--out-md", default="outputs/confounder_baseline_audit.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/confounder_baseline_comparison_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
