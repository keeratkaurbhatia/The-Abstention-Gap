#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PREVALENCES = [0.05, 0.10, 0.20, 0.50]

PRIMARY_SPECS = [
    {
        "setting": "Within-GEDE",
        "operating_point": "default_threshold",
        "model": "word_logreg",
        "source": "outputs/paper_artifacts/tables/within_dataset_calibrated_metrics.csv",
        "filter": {"model": "word_logreg"},
    },
    {
        "setting": "Held-out BAWE",
        "operating_point": "default_threshold",
        "model": "word_logreg",
        "source": "outputs/paper_artifacts/tables/domain_shift_calibrated_metrics.csv",
        "filter": {"heldout_domain": "BAWE", "model": "word_logreg"},
    },
    {
        "setting": "GEDE -> HC3",
        "operating_point": "default_threshold",
        "model": "word_logreg",
        "source": "outputs/paper_artifacts/tables/cross_dataset_calibrated_metrics.csv",
        "filter": {"transfer_setting": "GEDE -> HC3", "model": "word_logreg"},
    },
    {
        "setting": "HC3 -> GEDE",
        "operating_point": "default_threshold",
        "model": "nb",
        "source": "outputs/paper_artifacts/tables/cross_dataset_calibrated_metrics.csv",
        "filter": {"transfer_setting": "HC3 -> GEDE", "model": "nb"},
    },
]

FPR_CONTROLLED_SPECS = [
    {
        "setting": "Held-out BAWE",
        "operating_point": "fpr_target_0.05",
        "model": "word_logreg",
    },
    {
        "setting": "GEDE -> HC3",
        "operating_point": "fpr_target_0.05",
        "model": "word_logreg",
    },
    {
        "setting": "HC3 -> GEDE",
        "operating_point": "fpr_target_0.05",
        "model": "nb",
    },
]

OUTPUT_COLUMNS = [
    "setting",
    "operating_point",
    "model",
    "assumed_prevalence",
    "measured_false_positive_rate",
    "measured_false_negative_rate",
    "projected_flag_rate",
    "positive_predictive_value",
    "false_discovery_rate",
    "negative_predictive_value",
    "false_omission_rate",
    "source",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    rows: list[dict] = []
    for spec in PRIMARY_SPECS:
        metrics = load_filtered_row(root, spec["source"], spec["filter"])
        rows.extend(project_rows(spec, metrics))

    operating_points = pd.read_csv(root / "outputs/paper_artifacts/tables/abstention_operating_points.csv")
    for spec in FPR_CONTROLLED_SPECS:
        selected = operating_points[
            (operating_points["setting"] == spec["setting"])
            & (operating_points["model"] == spec["model"])
            & (operating_points["target_false_positive_rate"].sub(0.05).abs() < 1e-9)
        ]
        if selected.empty:
            raise ValueError(f"No FPR-controlled operating point found for {spec['setting']}")
        metrics = selected.iloc[0].to_dict()
        spec_with_source = {
            **spec,
            "source": "outputs/paper_artifacts/tables/abstention_operating_points.csv",
        }
        rows.extend(project_rows(spec_with_source, metrics))

    table = pd.DataFrame(rows)[OUTPUT_COLUMNS]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_md.write_text(render_markdown(table), encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "summary_csv": args.out_csv,
                "summary_markdown": args.out_md,
                "prevalences": PREVALENCES,
                "formula": {
                    "true_positive_mass": "prevalence * (1 - false_negative_rate)",
                    "false_positive_mass": "(1 - prevalence) * false_positive_rate",
                    "positive_predictive_value": "TP / (TP + FP)",
                    "false_discovery_rate": "FP / (TP + FP)",
                    "negative_predictive_value": "TN / (TN + FN)",
                },
                "notes": [
                    "These are prevalence projections, not new test-set measurements.",
                    "They use measured FPR/FNR from generated metric tables.",
                    "The audit is intended to show why low-prevalence education settings need FPR control and abstention.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(out_csv), "summary_md": str(out_md)}, indent=2))


def load_filtered_row(root: Path, rel_path: str, filter_values: dict[str, object]) -> dict:
    table = pd.read_csv(root / rel_path)
    mask = pd.Series(True, index=table.index)
    for column, value in filter_values.items():
        mask &= table[column] == value
    selected = table[mask]
    if selected.empty:
        raise ValueError(f"No row found in {rel_path} for {filter_values}")
    return selected.iloc[0].to_dict()


def project_rows(spec: dict, metrics: dict) -> list[dict]:
    fpr = float(metrics["false_positive_rate"])
    fnr = float(metrics["false_negative_rate"])
    return [
        {
            "setting": spec["setting"],
            "operating_point": spec["operating_point"],
            "model": spec["model"],
            "assumed_prevalence": prevalence,
            "measured_false_positive_rate": fpr,
            "measured_false_negative_rate": fnr,
            **project_prevalence(prevalence, fpr, fnr),
            "source": spec["source"],
        }
        for prevalence in PREVALENCES
    ]


def project_prevalence(prevalence: float, fpr: float, fnr: float) -> dict:
    tpr = 1.0 - fnr
    tnr = 1.0 - fpr
    tp = prevalence * tpr
    fn = prevalence * fnr
    fp = (1.0 - prevalence) * fpr
    tn = (1.0 - prevalence) * tnr
    positive_mass = tp + fp
    negative_mass = tn + fn
    return {
        "projected_flag_rate": positive_mass,
        "positive_predictive_value": safe_divide(tp, positive_mass),
        "false_discovery_rate": safe_divide(fp, positive_mass),
        "negative_predictive_value": safe_divide(tn, negative_mass),
        "false_omission_rate": safe_divide(fn, negative_mass),
    }


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        return float("nan")
    return float(numerator / denominator)


def render_markdown(table: pd.DataFrame) -> str:
    focus_10 = table[table["assumed_prevalence"].sub(0.10).abs() < 1e-9]
    bawe = focus_10[
        (focus_10["setting"] == "Held-out BAWE")
        & (focus_10["operating_point"] == "default_threshold")
    ].iloc[0]
    bawe_controlled = focus_10[
        (focus_10["setting"] == "Held-out BAWE")
        & (focus_10["operating_point"] == "fpr_target_0.05")
    ].iloc[0]
    lines = [
        "# Base-Rate Sensitivity Audit",
        "",
        "This generated audit projects measured false-positive and false-negative rates under hypothetical AI-use prevalence values.",
        "It is not a new test-set measurement; it converts existing FPR/FNR into positive predictive value and false-discovery rate.",
        "",
        "## 10% AI-Prevalence Projection",
        "",
        "| Setting | Operating point | FPR | FNR | Flag rate | PPV | False-discovery rate | NPV |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in focus_10.iterrows():
        lines.append(
            "| {setting} | {op} | {fpr:.4f} | {fnr:.4f} | {flag:.4f} | {ppv:.4f} | {fdr:.4f} | {npv:.4f} |".format(
                setting=row["setting"],
                op=row["operating_point"],
                fpr=float(row["measured_false_positive_rate"]),
                fnr=float(row["measured_false_negative_rate"]),
                flag=float(row["projected_flag_rate"]),
                ppv=float(row["positive_predictive_value"]),
                fdr=float(row["false_discovery_rate"]),
                npv=float(row["negative_predictive_value"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- At 10% assumed AI prevalence, the held-out BAWE default-threshold model has PPV {ppv:.4f} and false-discovery rate {fdr:.4f} because its measured FPR is {fpr:.4f}.".format(
                ppv=float(bawe["positive_predictive_value"]),
                fdr=float(bawe["false_discovery_rate"]),
                fpr=float(bawe["measured_false_positive_rate"]),
            ),
            "- The held-out BAWE FPR-controlled operating point improves the same 10% prevalence projection to PPV {ppv:.4f} and false-discovery rate {fdr:.4f}, but only after applying abstention/threshold control.".format(
                ppv=float(bawe_controlled["positive_predictive_value"]),
                fdr=float(bawe_controlled["false_discovery_rate"]),
            ),
            "- These projections support treating detector flags as screening signals rather than standalone misconduct evidence.",
            "",
            "Full prevalence grid is in `outputs/paper_artifacts/tables/base_rate_sensitivity.csv`.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project measured detector error rates under hypothetical AI-use base rates."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/base_rate_sensitivity.csv",
    )
    parser.add_argument("--out-md", default="outputs/base_rate_sensitivity.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/base_rate_sensitivity_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
