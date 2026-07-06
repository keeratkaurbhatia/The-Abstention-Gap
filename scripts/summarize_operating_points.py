#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


TARGET_FPR = [0.10, 0.05, 0.01]

OPERATING_SPECS = [
    {
        "setting": "Held-out BAWE",
        "run_dir": "work/results/20260622T100432Z_gede_domainshift_test_bawe_extended_abstention",
        "model": "word_logreg",
        "model_label": "Word TF-IDF LR",
    },
    {
        "setting": "GEDE -> HC3",
        "run_dir": "work/results/20260622T103321Z_cross_train_gede_test_hc3",
        "model": "word_logreg",
        "model_label": "Word TF-IDF LR",
    },
    {
        "setting": "HC3 -> GEDE",
        "run_dir": "work/results/20260622T103532Z_cross_train_hc3_test_gede",
        "model": "nb",
        "model_label": "Complement NB",
    },
]


KEEP_COLUMNS = [
    "setting",
    "model",
    "model_label",
    "target_false_positive_rate",
    "confidence_cutoff",
    "coverage",
    "abstention_rate",
    "covered_n",
    "f1",
    "false_positive_rate",
    "false_negative_rate",
    "tp",
    "fp",
    "tn",
    "fn",
    "source_run_dir",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    rows = []
    for spec in OPERATING_SPECS:
        rows.extend(select_operating_points(root, spec))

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
                "target_false_positive_rates": TARGET_FPR,
                "selection_rule": (
                    "For each setting/model/target FPR, choose the highest-coverage "
                    "abstention row whose measured false-positive rate is at or below the target."
                ),
                "notes": [
                    "Rows are selected from saved abstention.csv files.",
                    "This script summarizes actual saved metrics; it does not recompute or invent metrics.",
                    "Low FPR operating points can still have high false-negative rates.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(out_csv), "summary_md": str(out_md)}, indent=2))


def select_operating_points(root: Path, spec: dict) -> list[dict]:
    run_dir = root / spec["run_dir"]
    abstention_path = run_dir / "abstention.csv"
    metadata_path = run_dir / "metadata.json"
    if not abstention_path.exists():
        raise FileNotFoundError(abstention_path)
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    abstention = pd.read_csv(abstention_path)
    rows = abstention[
        (abstention["model"] == spec["model"])
        & (abstention["probability"].str.startswith("calibrated"))
    ].copy()
    if rows.empty:
        raise ValueError(f"No calibrated abstention rows for {spec['model']} in {abstention_path}")

    output_rows = []
    for target in TARGET_FPR:
        feasible = rows[rows["false_positive_rate"] <= target].copy()
        if feasible.empty:
            output_rows.append(
                {
                    "setting": spec["setting"],
                    "model": spec["model"],
                    "model_label": spec["model_label"],
                    "target_false_positive_rate": target,
                    "confidence_cutoff": pd.NA,
                    "coverage": pd.NA,
                    "abstention_rate": pd.NA,
                    "covered_n": pd.NA,
                    "f1": pd.NA,
                    "false_positive_rate": pd.NA,
                    "false_negative_rate": pd.NA,
                    "tp": pd.NA,
                    "fp": pd.NA,
                    "tn": pd.NA,
                    "fn": pd.NA,
                    "source_run_dir": spec["run_dir"],
                }
            )
            continue
        selected = feasible.sort_values(["coverage", "confidence_cutoff"], ascending=[False, True]).iloc[0]
        output_rows.append(
            {
                "setting": spec["setting"],
                "model": spec["model"],
                "model_label": spec["model_label"],
                "target_false_positive_rate": target,
                "confidence_cutoff": selected["confidence_cutoff"],
                "coverage": selected["coverage"],
                "abstention_rate": selected["abstention_rate"],
                "covered_n": int(selected["covered_n"]),
                "f1": selected["f1"],
                "false_positive_rate": selected["false_positive_rate"],
                "false_negative_rate": selected["false_negative_rate"],
                "tp": int(selected["tp"]),
                "fp": int(selected["fp"]),
                "tn": int(selected["tn"]),
                "fn": int(selected["fn"]),
                "source_run_dir": spec["run_dir"],
            }
        )
    return output_rows


def render_markdown(summary: pd.DataFrame) -> str:
    lines = [
        "# Abstention Operating Points",
        "",
        "This file is generated from saved abstention curves. For each setting and",
        "target false-positive rate, it selects the highest-coverage operating point",
        "whose measured false-positive rate is at or below the target.",
        "",
        "| Setting | Model | Target FPR | Cutoff | Coverage | FPR | FNR | F1 | Covered n | FP | FN |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            "| {setting} | {model_label} | {target:.2f} | {cutoff} | {coverage} | "
            "{fpr} | {fnr} | {f1} | {covered_n} | {fp} | {fn} |".format(
                setting=row["setting"],
                model_label=row["model_label"],
                target=float(row["target_false_positive_rate"]),
                cutoff=format_optional_float(row["confidence_cutoff"]),
                coverage=format_optional_float(row["coverage"]),
                fpr=format_optional_float(row["false_positive_rate"]),
                fnr=format_optional_float(row["false_negative_rate"]),
                f1=format_optional_float(row["f1"]),
                covered_n=format_optional_int(row["covered_n"]),
                fp=format_optional_int(row["fp"]),
                fn=format_optional_int(row["fn"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- These are not recommended deployment thresholds; they expose the coverage-risk tradeoff.",
            "- On GEDE -> HC3, low false-positive operating points still retain very high false-negative rates.",
            "- Use the full `abstention.csv` files when a target venue asks for more threshold detail.",
        ]
    )
    return "\n".join(lines) + "\n"


def format_optional_float(value) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.4f}"


def format_optional_int(value) -> str:
    if pd.isna(value):
        return "NA"
    return str(int(value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize abstention operating points.")
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/abstention_operating_points.csv",
    )
    parser.add_argument("--out-md", default="outputs/abstention_operating_points.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/abstention_operating_points_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
