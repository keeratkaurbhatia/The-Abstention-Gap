#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from aigendetect.metrics import binary_metrics
from audit_split_leakage import find_latest_run


PRIMARY_RUNS = [
    {
        "setting": "Within-GEDE",
        "run_suffix": "gede_clear_within_baseline",
        "prediction_file": "predictions_word_logreg.csv",
        "model": "word_logreg",
    },
    {
        "setting": "Held-out BAWE",
        "run_suffix": "gede_domainshift_test_bawe_extended_abstention",
        "prediction_file": "predictions_word_logreg.csv",
        "model": "word_logreg",
    },
    {
        "setting": "GEDE -> HC3",
        "run_suffix": "cross_train_gede_test_hc3",
        "prediction_file": "predictions_word_logreg.csv",
        "model": "word_logreg",
    },
    {
        "setting": "HC3 -> GEDE",
        "run_suffix": "cross_train_hc3_test_gede",
        "prediction_file": "predictions_nb.csv",
        "model": "nb",
    },
]

KEEP_COLUMNS = [
    "setting",
    "model",
    "variant",
    "excluded_test_rows",
    "n",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "matthews_corrcoef",
    "roc_auc",
    "brier",
    "ece_10",
    "false_positive_rate",
    "false_negative_rate",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    results_root = root / args.results_root
    top_pairs_path = root / args.top_pairs
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    if not top_pairs_path.exists():
        raise FileNotFoundError(top_pairs_path)
    top_pairs = pd.read_csv(top_pairs_path)

    rows = []
    excluded_by_setting = {
        spec["setting"]: affected_test_row_ids(top_pairs, spec["setting"], args.threshold)
        for spec in PRIMARY_RUNS
    }
    for spec in PRIMARY_RUNS:
        run_dir = find_latest_run(results_root, spec["run_suffix"])
        predictions_path = run_dir / spec["prediction_file"]
        predictions = pd.read_csv(predictions_path)
        excluded = excluded_by_setting[spec["setting"]]
        rows.append(metric_row(spec, "original", predictions, set()))
        rows.append(metric_row(spec, f"exclude_jaccard_ge_{args.threshold:.2f}", predictions, excluded))

    table = pd.DataFrame(rows)[KEEP_COLUMNS]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_md.write_text(render_markdown(table, excluded_by_setting, args.threshold), encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "threshold": args.threshold,
                "top_pairs_source": args.top_pairs,
                "summary_csv": args.out_csv,
                "summary_markdown": args.out_md,
                "excluded_test_row_counts": {
                    setting: len(row_ids) for setting, row_ids in excluded_by_setting.items()
                },
                "notes": [
                    "Metrics are recomputed from saved prediction files, not rerun models.",
                    "Only test rows involved in high-similarity train-test or validation-test pairs are excluded.",
                    "If a setting has zero affected test rows, original and sensitivity rows are identical.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(out_csv), "summary_md": str(out_md)}, indent=2))


def affected_test_row_ids(top_pairs: pd.DataFrame, setting: str, threshold: float) -> set[str]:
    rows = top_pairs[(top_pairs["setting"] == setting) & (top_pairs["jaccard"] >= threshold)]
    affected: set[str] = set()
    for _, row in rows.iterrows():
        if row["left_partition"] == "test":
            affected.add(str(row["left_row_id"]))
        if row["right_partition"] == "test":
            affected.add(str(row["right_row_id"]))
    return affected


def metric_row(spec: dict, variant: str, predictions: pd.DataFrame, excluded: set[str]) -> dict:
    if excluded:
        scored = predictions[~predictions["row_id"].astype(str).isin(excluded)].copy()
    else:
        scored = predictions.copy()
    metrics = binary_metrics(scored["label"], scored["prob_calibrated"])
    return {
        "setting": spec["setting"],
        "model": spec["model"],
        "variant": variant,
        "excluded_test_rows": int(len(excluded)),
        **metrics,
    }


def render_markdown(table: pd.DataFrame, excluded_by_setting: dict[str, set[str]], threshold: float) -> str:
    lines = [
        "# Near-Duplicate Metric Sensitivity",
        "",
        "This sensitivity check recomputes primary reported metrics after excluding",
        f"test rows that appear in near-duplicate pairs with Jaccard >= {threshold:.2f}.",
        "It uses saved prediction files; no models are rerun and no raw text is written.",
        "",
        "| Setting | Variant | Excluded test rows | n | F1 | Bal. acc. | MCC | ROC-AUC | FPR | FNR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| {setting} | {variant} | {excluded} | {n} | {f1:.4f} | {bal:.4f} | {mcc:.4f} | {auc:.4f} | {fpr:.4f} | {fnr:.4f} |".format(
                setting=row["setting"],
                variant=row["variant"],
                excluded=int(row["excluded_test_rows"]),
                n=int(row["n"]),
                f1=float(row["f1"]),
                bal=float(row["balanced_accuracy"]),
                mcc=float(row["matthews_corrcoef"]),
                auc=float(row["roc_auc"]),
                fpr=float(row["false_positive_rate"]),
                fnr=float(row["false_negative_rate"]),
            )
        )

    affected_summary = ", ".join(
        f"{setting}: {len(row_ids)}" for setting, row_ids in excluded_by_setting.items()
    )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            f"- Affected test-row counts: {affected_summary}.",
            "- The main held-out BAWE and cross-dataset test results have no high-similarity affected test rows under this audit.",
            "- Any within-GEDE sensitivity difference should be treated as a bounded limitation of the within-benchmark sanity check, not hidden.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute primary metrics after excluding high-similarity affected test rows."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--results-root", default="work/results")
    parser.add_argument(
        "--top-pairs",
        default="outputs/paper_artifacts/tables/near_duplicate_split_top_pairs.csv",
    )
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.csv",
    )
    parser.add_argument("--out-md", default="outputs/near_duplicate_metric_sensitivity.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
