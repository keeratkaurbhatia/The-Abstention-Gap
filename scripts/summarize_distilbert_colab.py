#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


RUN_LABELS = {
    "within_gede_distilbert": "Within-GEDE",
    "train_hc3_sample_test_gede_distilbert": "HC3-sample -> GEDE",
    "train_gede_test_hc3_sample_distilbert": "GEDE -> HC3-sample",
}

OUTPUT_COLUMNS = [
    "setting",
    "run_name",
    "model",
    "train_rows",
    "validation_rows",
    "test_rows",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "brier",
    "false_positive_rate",
    "false_negative_rate",
    "train_seconds",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    source = root / args.source_csv
    import_manifest_path = root / args.import_manifest
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    if not source.exists():
        raise FileNotFoundError(source)
    if not import_manifest_path.exists():
        raise FileNotFoundError(import_manifest_path)

    table = pd.read_csv(source)
    table["setting"] = table["run_name"].map(RUN_LABELS).fillna(table["run_name"])
    table = table[OUTPUT_COLUMNS]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)

    import_manifest = json.loads(import_manifest_path.read_text(encoding="utf-8"))
    out_md.write_text(render_markdown(table, import_manifest), encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_csv": args.source_csv,
                "summary_csv": args.out_csv,
                "summary_markdown": args.out_md,
                "import_manifest": args.import_manifest,
                "dataset_sha256": import_manifest.get("dataset_sha256"),
                "expected_dataset_sha256": import_manifest.get("expected_dataset_sha256"),
                "notes": [
                    "Metrics are imported from the real Colab distilbert_outputs.zip.",
                    "Prediction files contain labels, domains, probabilities, and predictions, but no raw text.",
                    "HC3-sample settings are sampled Colab transformer runs and should not be described as full-corpus HC3 transfer.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(out_csv), "summary_md": str(out_md)}, indent=2))


def render_markdown(table: pd.DataFrame, import_manifest: dict) -> str:
    lines = [
        "# DistilBERT Colab Results",
        "",
        "This generated summary is parsed from the real Colab `distilbert_outputs.zip`.",
        "The importer validated the uploaded dataset against the local manifest before writing these results.",
        "",
        f"- Dataset SHA-256: `{import_manifest.get('dataset_sha256')}`",
        f"- Rows after empty-text filtering: {int(import_manifest.get('dataset_rows_after_empty_text_filter'))}",
        "- Model: `distilbert-base-uncased`",
        "- Max token length: 256",
        "- Epochs: 2",
        "- The cross-dataset transformer runs use capped/sampled Colab splits, so they are neural-baseline evidence rather than exact replacements for full-corpus classical transfer.",
        "",
        "| Setting | Train | Val | Test | F1 | ROC-AUC | FPR | FNR | Train sec. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| {setting} | {train_rows} | {validation_rows} | {test_rows} | {f1:.4f} | {roc_auc:.4f} | {fpr:.4f} | {fnr:.4f} | {seconds:.2f} |".format(
                setting=row["setting"],
                train_rows=int(row["train_rows"]),
                validation_rows=int(row["validation_rows"]),
                test_rows=int(row["test_rows"]),
                f1=float(row["f1"]),
                roc_auc=float(row["roc_auc"]),
                fpr=float(row["false_positive_rate"]),
                fnr=float(row["false_negative_rate"]),
                seconds=float(row["train_seconds"]),
            )
        )
    within = table[table["setting"] == "Within-GEDE"].iloc[0]
    gede_to_hc3 = table[table["setting"] == "GEDE -> HC3-sample"].iloc[0]
    hc3_to_gede = table[table["setting"] == "HC3-sample -> GEDE"].iloc[0]
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Within-GEDE DistilBERT is strong, but still has measured FPR {fpr:.4f}; the lightweight baseline remains a useful reproducible reference.".format(
                fpr=float(within["false_positive_rate"]),
            ),
            "- GEDE -> HC3-sample improves substantially over the full-corpus classical GEDE -> HC3 failure, with F1 {f1:.4f} and FNR {fnr:.4f}, but this is a sampled transformer run rather than the exact full HC3 test.".format(
                f1=float(gede_to_hc3["f1"]),
                fnr=float(gede_to_hc3["false_negative_rate"]),
            ),
            "- HC3-sample -> GEDE reaches F1 {f1:.4f} with FPR {fpr:.4f} and FNR {fnr:.4f}, so the transformer baseline does not remove the need to report both error directions.".format(
                f1=float(hc3_to_gede["f1"]),
                fpr=float(hc3_to_gede["false_positive_rate"]),
                fnr=float(hc3_to_gede["false_negative_rate"]),
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize imported DistilBERT Colab metrics.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--source-csv",
        default="outputs/paper_artifacts/tables/distilbert_colab_metrics.csv",
    )
    parser.add_argument(
        "--import-manifest",
        default="outputs/paper_artifacts/distilbert_import_manifest.json",
    )
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/distilbert_colab_summary.csv",
    )
    parser.add_argument("--out-md", default="outputs/distilbert_colab_summary.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/distilbert_colab_summary_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
