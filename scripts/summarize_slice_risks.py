#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


SLICE_SPECS = [
    {
        "setting": "Held-out BAWE",
        "source": "outputs/paper_artifacts/tables/domainshift_bawe_error_slices.csv",
        "metadata": "outputs/paper_artifacts/tables/domainshift_bawe_analysis_metadata.json",
        "model": "word_logreg",
        "model_label": "Word TF-IDF LR",
        "selections": [
            ("overall domain", "domain", "BAWE", None),
            ("highest length-bin FPR", "length_bin", None, "false_positive_rate"),
        ],
    },
    {
        "setting": "GEDE -> HC3",
        "source": "outputs/paper_artifacts/tables/cross_gede_to_hc3_error_slices.csv",
        "metadata": "outputs/paper_artifacts/tables/cross_gede_to_hc3_analysis_metadata.json",
        "model": "word_logreg",
        "model_label": "Word TF-IDF LR",
        "selections": [
            ("highest domain FPR", "domain", None, "false_positive_rate"),
            ("highest domain FNR", "domain", None, "false_negative_rate"),
            ("highest length-bin FNR", "length_bin", None, "false_negative_rate"),
        ],
    },
    {
        "setting": "HC3 -> GEDE",
        "source": "outputs/paper_artifacts/tables/cross_hc3_to_gede_error_slices.csv",
        "metadata": "outputs/paper_artifacts/tables/cross_hc3_to_gede_analysis_metadata.json",
        "model": "nb",
        "model_label": "Complement NB",
        "selections": [
            ("highest domain FPR", "domain", None, "false_positive_rate"),
            ("highest domain FNR", "domain", None, "false_negative_rate"),
            ("highest length-bin FNR", "length_bin", None, "false_negative_rate"),
        ],
    },
]


KEEP_COLUMNS = [
    "setting",
    "risk_slice",
    "model",
    "model_label",
    "slice_type",
    "slice_value",
    "n",
    "f1",
    "roc_auc",
    "false_positive_rate",
    "false_negative_rate",
    "false_positive_count",
    "false_negative_count",
    "source_table",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    rows = []
    metadata_checks = []
    for spec in SLICE_SPECS:
        table_path = root / spec["source"]
        metadata_path = root / spec["metadata"]
        if not table_path.exists():
            raise FileNotFoundError(table_path)
        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)
        metadata_checks.append(validate_metadata(root, metadata_path))

        table = pd.read_csv(table_path)
        model_rows = table[table["model"] == spec["model"]].copy()
        if model_rows.empty:
            raise ValueError(f"No rows for {spec['model']} in {table_path}")

        for risk_slice, slice_type, fixed_value, sort_col in spec["selections"]:
            candidates = model_rows[model_rows["slice_type"] == slice_type].copy()
            if fixed_value is not None:
                candidates = candidates[candidates["slice_value"] == fixed_value].copy()
            if candidates.empty:
                raise ValueError(
                    f"No candidate rows for {spec['setting']} / {risk_slice} in {table_path}"
                )
            if sort_col is not None:
                selected = candidates.sort_values(sort_col, ascending=False).iloc[0]
            else:
                selected = candidates.iloc[0]
            record = {column: selected.get(column) for column in KEEP_COLUMNS if column in selected}
            record.update(
                {
                    "setting": spec["setting"],
                    "risk_slice": risk_slice,
                    "model": spec["model"],
                    "model_label": spec["model_label"],
                    "source_table": spec["source"],
                }
            )
            rows.append(record)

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
                "metadata_checks": metadata_checks,
                "notes": [
                    "Rows are selected from saved prediction-slice analyses.",
                    "This script summarizes actual saved metrics; it does not recompute or invent metrics.",
                    "Use the source tables for the full slice audit.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(out_csv), "summary_md": str(out_md)}, indent=2))


def validate_metadata(root: Path, metadata_path: Path) -> dict:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    run_dir = root / metadata["run_dir"]
    data = root / metadata["data"]
    outputs = metadata.get("outputs", {})
    missing = []
    for path in [run_dir, data]:
        if not path.exists():
            missing.append(str(path))
    for output_path in outputs.values():
        if not (root / output_path).exists():
            missing.append(output_path)
    if missing:
        raise FileNotFoundError(f"Missing slice-analysis provenance paths: {missing}")
    return {
        "metadata_path": str(metadata_path.relative_to(root)),
        "run_dir": metadata["run_dir"],
        "data": metadata["data"],
        "threshold": metadata.get("threshold"),
        "prob_col": metadata.get("prob_col"),
        "n_bootstrap": metadata.get("n_bootstrap"),
    }


def render_markdown(summary: pd.DataFrame) -> str:
    lines = [
        "# Slice Risk Summary",
        "",
        "This file is generated from saved error-slice tables. It highlights selected",
        "failure modes for the current paper narrative without adding new or manual",
        "metrics.",
        "",
        "| Setting | Slice | Model | n | F1 | ROC-AUC | FPR | FNR | FP | FN |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            "| {setting} | {risk_slice}: {slice_type}={slice_value} | {model_label} | "
            "{n} | {f1:.4f} | {roc_auc:.4f} | {fpr:.4f} | {fnr:.4f} | {fp} | {fn} |".format(
                setting=row["setting"],
                risk_slice=row["risk_slice"],
                slice_type=row["slice_type"],
                slice_value=row["slice_value"],
                model_label=row["model_label"],
                n=int(row["n"]),
                f1=float(row["f1"]),
                roc_auc=float(row["roc_auc"]),
                fpr=float(row["false_positive_rate"]),
                fnr=float(row["false_negative_rate"]),
                fp=int(row["false_positive_count"]),
                fn=int(row["false_negative_count"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Held-out BAWE shows that false-positive risk persists inside the education-focused GEDE setting.",
            "- GEDE -> HC3 shows severe missed-detection risk on several HC3 slices.",
            "- HC3 -> GEDE performs better overall with Complement NB, but domain and length slices still expose errors.",
            "",
            "Full source tables are under `outputs/paper_artifacts/tables/*_error_slices.csv`.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a concise slice-risk summary.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/slice_risk_summary.csv",
    )
    parser.add_argument("--out-md", default="outputs/slice_risk_summary.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/slice_risk_summary_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
