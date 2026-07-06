#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


DOCS_TO_CHECK = [
    "outputs/manuscript_scaffold.md",
    "outputs/manuscript_draft_ieee.tex",
    "outputs/paper_artifacts/paper_artifacts_summary.md",
    "outputs/current_quality_gate.md",
]

EXTRA_DOCS_TO_LOAD = [
    "outputs/within_seed_stability.md",
    "outputs/negative_control_label_shuffle.md",
    "outputs/confounder_baseline_audit.md",
    "outputs/near_duplicate_split_audit.md",
    "outputs/near_duplicate_metric_sensitivity.md",
    "outputs/mixed_contribution_uncertainty.md",
    "outputs/lexical_shift_summary.md",
    "outputs/base_rate_sensitivity.md",
    "outputs/distilbert_colab_summary.md",
]

MANUSCRIPT_DOCS = [
    "outputs/manuscript_scaffold.md",
    "outputs/manuscript_draft_ieee.tex",
]

MANUSCRIPT_AND_SUMMARY_DOCS = [
    "outputs/manuscript_scaffold.md",
    "outputs/manuscript_draft_ieee.tex",
    "outputs/paper_artifacts/paper_artifacts_summary.md",
]


@dataclass(frozen=True)
class ClaimCheck:
    name: str
    source: str
    value: str
    docs: list[str]
    found_in: list[str]
    passed: bool


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    loaded_docs = DOCS_TO_CHECK + EXTRA_DOCS_TO_LOAD
    docs = read_docs(root, loaded_docs)

    checks: list[ClaimCheck] = []
    checks.extend(check_dataset_composition_claims(root, docs))
    checks.extend(check_domain_label_composition_claims(root, docs))
    checks.extend(check_split_leakage_claims(root, docs))
    checks.extend(check_runtime_claims(root, docs))
    checks.extend(check_seed_stability_claims(root, docs))
    checks.extend(check_main_metrics(root, docs))
    checks.extend(check_domain_shift_word_claims(root, docs))
    checks.extend(check_bawe_model_comparison_claims(root, docs))
    checks.extend(check_calibration_claims(root, docs))
    checks.extend(check_calibration_effect_claims(root, docs))
    checks.extend(check_trivial_baseline_claims(root, docs))
    checks.extend(check_distilbert_claims(root, docs))
    checks.extend(check_negative_control_claims(root, docs))
    checks.extend(check_confounder_baseline_claims(root, docs))
    checks.extend(check_near_duplicate_claims(root, docs))
    checks.extend(check_lexical_shift_claims(root, docs))
    checks.extend(check_base_rate_claims(root, docs))
    checks.extend(check_slice_risk_claims(root, docs))
    checks.extend(check_bootstrap_claims(root, docs))
    checks.extend(check_abstention_claims(root, docs))
    checks.extend(check_operating_point_claims(root, docs))
    checks.extend(check_mixed_claims(root, docs))

    report = {
        "passed": all(check.passed for check in checks),
        "checks_total": len(checks),
        "checks_failed": sum(not check.passed for check in checks),
        "checked_docs": loaded_docs,
        "checks": [check.__dict__ for check in checks],
    }

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps({"report": str(out_path), "passed": report["passed"]}, indent=2))
    if not report["passed"]:
        failed = [check for check in checks if not check.passed]
        names = ", ".join(check.name for check in failed[:8])
        raise SystemExit(f"Reported claim verification failed: {names}")


def check_dataset_composition_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/dataset_composition.csv"
    table = pd.read_csv(root / source)
    checks: list[ClaimCheck] = []
    for dataset in ["GEDE clear", "HC3", "GEDE+HC3 combined"]:
        row = table[table["dataset"] == dataset].iloc[0]
        for metric in ["deduplicated_rows", "human_rows", "generated_rows", "domain_count"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{dataset} composition {metric}",
                    source=source,
                    value=str(int(row[metric])),
                    required_docs=MANUSCRIPT_AND_SUMMARY_DOCS,
                )
            )
    return checks


def check_domain_label_composition_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/domain_label_composition.csv"
    table = pd.read_csv(root / source)
    specs = [
        ("GEDE clear", "BAWE"),
        ("GEDE clear", "argument-annotated-essays"),
        ("GEDE clear", "persuade"),
        ("HC3", "finance"),
        ("HC3", "medicine"),
        ("HC3", "open_qa"),
        ("HC3", "reddit_eli5"),
        ("HC3", "wiki_csai"),
    ]
    checks: list[ClaimCheck] = []
    for dataset, domain in specs:
        row = table[(table["dataset"] == dataset) & (table["domain"] == domain)].iloc[0]
        for metric in ["n", "human_rows", "generated_rows"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{dataset} {domain} domain composition {metric}",
                    source=source,
                    value=str(int(row[metric])),
                    required_docs=MANUSCRIPT_AND_SUMMARY_DOCS,
                )
            )
        checks.append(
            doc_value_check(
                docs,
                name=f"{dataset} {domain} domain composition generated_share",
                source=source,
                value=format_float(row["generated_share"]),
                required_docs=MANUSCRIPT_AND_SUMMARY_DOCS,
            )
        )
    return checks


def check_split_leakage_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/split_leakage_audit.json"
    report = json.loads((root / source).read_text(encoding="utf-8"))
    checks: list[ClaimCheck] = []
    for key in ["runs_checked", "comparisons", "max_overlap_count"]:
        checks.append(
            doc_value_check(
                docs,
                name=f"split leakage {key}",
                source=source,
                value=str(int(report[key])),
                required_docs=MANUSCRIPT_DOCS,
            )
        )
    return checks


def check_runtime_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/runtime_summary.csv"
    table = pd.read_csv(root / source)
    specs = [
        ("Within-GEDE", "word_logreg"),
        ("GEDE -> HC3", "word_logreg"),
        ("HC3 -> GEDE", "nb"),
    ]
    checks: list[ClaimCheck] = []
    for setting, model in specs:
        row = table[(table["setting"] == setting) & (table["model"] == model)].iloc[0]
        for metric in ["train_rows", "test_rows"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} {model} runtime {metric}",
                    source=source,
                    value=str(int(row[metric])),
                    required_docs=MANUSCRIPT_AND_SUMMARY_DOCS,
                )
            )
        for metric in ["train_seconds", "test_inference_seconds"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} {model} runtime {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=MANUSCRIPT_AND_SUMMARY_DOCS,
                )
            )
    return checks


def check_seed_stability_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/within_seed_stability_summary.csv"
    table = pd.read_csv(root / source)
    checks: list[ClaimCheck] = []
    for metric in ["f1", "roc_auc", "false_positive_rate"]:
        row = table[table["metric"] == metric].iloc[0]
        for col in ["min", "max"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"within seed stability {metric} {col}",
                    source=source,
                    value=format_float(row[col]),
                    required_docs=[
                        "outputs/manuscript_scaffold.md",
                        "outputs/manuscript_draft_ieee.tex",
                        "outputs/within_seed_stability.md",
                    ],
                )
            )
    return checks


def check_main_metrics(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    checks: list[ClaimCheck] = []
    within = pd.read_csv(root / "outputs/paper_artifacts/tables/within_dataset_calibrated_metrics.csv")
    domain = pd.read_csv(root / "outputs/paper_artifacts/tables/domain_shift_calibrated_metrics.csv")
    cross = pd.read_csv(root / "outputs/paper_artifacts/tables/cross_dataset_calibrated_metrics.csv")

    checks.extend(
        metric_checks(
            docs,
            "outputs/paper_artifacts/tables/within_dataset_calibrated_metrics.csv",
            within[(within["model"] == "word_logreg")].iloc[0],
            "within word_logreg",
            ["f1", "roc_auc", "false_positive_rate"],
            MANUSCRIPT_DOCS,
        )
    )
    checks.extend(
        metric_checks(
            docs,
            "outputs/paper_artifacts/tables/domain_shift_calibrated_metrics.csv",
            domain[(domain["heldout_domain"] == "BAWE") & (domain["model"] == "word_logreg")].iloc[0],
            "held-out BAWE word_logreg",
            ["f1", "roc_auc", "false_positive_rate"],
            DOCS_TO_CHECK,
        )
    )
    checks.extend(
        metric_checks(
            docs,
            "outputs/paper_artifacts/tables/cross_dataset_calibrated_metrics.csv",
            cross[(cross["transfer_setting"] == "GEDE -> HC3") & (cross["model"] == "word_logreg")].iloc[0],
            "GEDE to HC3 word_logreg",
            ["f1", "roc_auc", "false_positive_rate", "false_negative_rate"],
            DOCS_TO_CHECK,
        )
    )
    checks.extend(
        metric_checks(
            docs,
            "outputs/paper_artifacts/tables/cross_dataset_calibrated_metrics.csv",
            cross[(cross["transfer_setting"] == "HC3 -> GEDE") & (cross["model"] == "nb")].iloc[0],
            "HC3 to GEDE nb",
            ["f1", "roc_auc", "false_positive_rate", "false_negative_rate"],
            MANUSCRIPT_AND_SUMMARY_DOCS,
        )
    )
    return checks


def check_bawe_model_comparison_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/bawe_model_comparison.csv"
    table = pd.read_csv(root / source)
    checks: list[ClaimCheck] = []
    for model in ["word_logreg", "char_logreg", "hybrid_logreg", "nb"]:
        row = table[table["model"] == model].iloc[0]
        for metric in ["f1", "false_positive_rate", "false_negative_rate"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"BAWE {model} comparison {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=MANUSCRIPT_DOCS,
                )
            )
    return checks


def check_domain_shift_word_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/domain_shift_word_logreg_summary.csv"
    table = pd.read_csv(root / source)
    checks: list[ClaimCheck] = []
    for heldout_domain in ["BAWE", "argument-annotated-essays", "persuade"]:
        row = table[table["heldout_domain"] == heldout_domain].iloc[0]
        for metric in ["f1", "roc_auc", "false_positive_rate", "false_negative_rate"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{heldout_domain} word domain-shift {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=MANUSCRIPT_DOCS,
                )
            )
    return checks


def check_bootstrap_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    specs = [
        (
            "outputs/paper_artifacts/tables/within_gede_clear_bootstrap_ci.csv",
            "within word_logreg CI",
            "word_logreg",
            ["f1", "roc_auc", "false_positive_rate"],
        ),
        (
            "outputs/paper_artifacts/tables/domainshift_bawe_bootstrap_ci.csv",
            "held-out BAWE word_logreg CI",
            "word_logreg",
            ["f1", "roc_auc", "false_positive_rate"],
        ),
        (
            "outputs/paper_artifacts/tables/cross_gede_to_hc3_bootstrap_ci.csv",
            "GEDE to HC3 word_logreg CI",
            "word_logreg",
            ["f1", "roc_auc", "false_positive_rate", "false_negative_rate"],
        ),
        (
            "outputs/paper_artifacts/tables/cross_hc3_to_gede_bootstrap_ci.csv",
            "HC3 to GEDE nb CI",
            "nb",
            ["f1", "roc_auc", "false_positive_rate", "false_negative_rate"],
        ),
    ]
    checks: list[ClaimCheck] = []
    for source, label, model, metrics in specs:
        table = pd.read_csv(root / source)
        for metric in metrics:
            row = table[(table["model"] == model) & (table["metric"] == metric)].iloc[0]
            for col in ["point", "ci_low", "ci_high"]:
                checks.append(
                    doc_value_check(
                        docs,
                        name=f"{label} {metric} {col}",
                        source=source,
                        value=format_float(row[col]),
                        required_docs=MANUSCRIPT_DOCS,
                    )
                )
    return checks


def check_calibration_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/calibration_summary.csv"
    table = pd.read_csv(root / source)
    checks: list[ClaimCheck] = []
    for _, row in table.iterrows():
        setting = str(row["setting"])
        model = str(row["model"])
        for metric in ["brier", "ece_10"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} {model} calibration {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=MANUSCRIPT_DOCS,
                )
            )
    return checks


def check_calibration_effect_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/calibration_effect.csv"
    table = pd.read_csv(root / source)
    specs = [
        ("Within-GEDE", "word_logreg"),
        ("Held-out BAWE", "word_logreg"),
        ("GEDE -> HC3", "word_logreg"),
        ("HC3 -> GEDE", "nb"),
    ]
    checks: list[ClaimCheck] = []
    for setting, model in specs:
        row = table[(table["setting"] == setting) & (table["model"] == model)].iloc[0]
        for metric in [
            "raw_ece_10",
            "calibrated_ece_10",
            "raw_false_positive_rate",
            "calibrated_false_positive_rate",
        ]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} {model} calibration effect {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=MANUSCRIPT_DOCS,
                )
            )
    return checks


def check_trivial_baseline_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/trivial_baseline_comparison.csv"
    table = pd.read_csv(root / source)
    specs = [
        ("GEDE -> HC3", "majority_class", ["accuracy", "f1"]),
        ("GEDE -> HC3", "word_logreg", ["accuracy", "f1"]),
    ]
    checks: list[ClaimCheck] = []
    for setting, model, metrics in specs:
        row = table[(table["setting"] == setting) & (table["model"] == model)].iloc[0]
        for metric in metrics:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} {model} trivial baseline {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=MANUSCRIPT_DOCS,
                )
            )
    return checks


def check_distilbert_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/distilbert_colab_summary.csv"
    table = pd.read_csv(root / source)
    checks: list[ClaimCheck] = []
    for setting in ["Within-GEDE", "HC3-sample -> GEDE", "GEDE -> HC3-sample"]:
        row = table[table["setting"] == setting].iloc[0]
        for metric in [
            "train_rows",
            "validation_rows",
            "test_rows",
            "f1",
            "roc_auc",
            "false_positive_rate",
            "false_negative_rate",
        ]:
            value = (
                str(int(row[metric]))
                if metric in {"train_rows", "validation_rows", "test_rows"}
                else format_float(row[metric])
            )
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} DistilBERT {metric}",
                    source=source,
                    value=value,
                    required_docs=[
                        "outputs/manuscript_scaffold.md",
                        "outputs/manuscript_draft_ieee.tex",
                        "outputs/distilbert_colab_summary.md",
                    ],
                )
            )
    return checks


def check_negative_control_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/negative_control_label_shuffle.csv"
    table = pd.read_csv(root / source)
    checks: list[ClaimCheck] = []
    for model in ["word_logreg", "char_logreg", "hybrid_logreg", "nb"]:
        row = table[table["model"] == model].iloc[0]
        for metric in [
            "f1",
            "balanced_accuracy",
            "matthews_corrcoef",
            "roc_auc",
            "false_positive_rate",
            "false_negative_rate",
        ]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"negative control {model} {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=[
                        "outputs/manuscript_scaffold.md",
                        "outputs/manuscript_draft_ieee.tex",
                        "outputs/negative_control_label_shuffle.md",
                    ],
                )
            )
    return checks


def check_confounder_baseline_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/confounder_baseline_comparison.csv"
    table = pd.read_csv(root / source)
    specs = [
        ("Within-GEDE", "style_no_lexical"),
        ("Held-out BAWE", "style_no_lexical"),
        ("GEDE -> HC3", "length_only"),
        ("HC3 -> GEDE", "length_only"),
    ]
    checks: list[ClaimCheck] = []
    for setting, feature_family in specs:
        row = table[
            (table["setting"] == setting) & (table["feature_family"] == feature_family)
        ].iloc[0]
        for metric in [
            "f1",
            "balanced_accuracy",
            "matthews_corrcoef",
            "false_positive_rate",
            "false_negative_rate",
        ]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} {feature_family} confounder {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=[
                        "outputs/manuscript_scaffold.md",
                        "outputs/manuscript_draft_ieee.tex",
                        "outputs/confounder_baseline_audit.md",
                    ],
                )
            )
    return checks


def check_near_duplicate_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    audit_source = "outputs/paper_artifacts/tables/near_duplicate_split_audit.json"
    audit = json.loads((root / audit_source).read_text(encoding="utf-8"))
    checks: list[ClaimCheck] = []
    for key in ["comparisons", "flagged_pairs_ge_0_95", "test_partition_pairs_ge_0_95"]:
        checks.append(
            doc_value_check(
                docs,
                name=f"near duplicate audit {key}",
                source=audit_source,
                value=str(int(audit[key])),
                required_docs=[
                    "outputs/manuscript_scaffold.md",
                    "outputs/manuscript_draft_ieee.tex",
                    "outputs/near_duplicate_split_audit.md",
                ],
            )
        )
    checks.append(
        doc_value_check(
            docs,
            name="near duplicate audit max_jaccard",
            source=audit_source,
            value=format_float(audit["max_jaccard"]),
            required_docs=[
                "outputs/manuscript_scaffold.md",
                "outputs/manuscript_draft_ieee.tex",
                "outputs/near_duplicate_split_audit.md",
            ],
        )
    )

    sensitivity_source = "outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.csv"
    table = pd.read_csv(root / sensitivity_source)
    within = table[
        (table["setting"] == "Within-GEDE")
        & (table["variant"] == "exclude_jaccard_ge_0.95")
    ].iloc[0]
    for metric in ["excluded_test_rows", "f1", "balanced_accuracy", "matthews_corrcoef", "roc_auc", "false_positive_rate", "false_negative_rate"]:
        value = str(int(within[metric])) if metric == "excluded_test_rows" else format_float(within[metric])
        checks.append(
            doc_value_check(
                docs,
                name=f"near duplicate sensitivity within {metric}",
                source=sensitivity_source,
                value=value,
                required_docs=[
                    "outputs/manuscript_scaffold.md",
                    "outputs/manuscript_draft_ieee.tex",
                    "outputs/near_duplicate_metric_sensitivity.md",
                ],
            )
        )
    for setting in ["Held-out BAWE", "GEDE -> HC3", "HC3 -> GEDE"]:
        row = table[
            (table["setting"] == setting)
            & (table["variant"] == "exclude_jaccard_ge_0.95")
        ].iloc[0]
        checks.append(
            doc_value_check(
                docs,
                name=f"near duplicate sensitivity {setting} excluded_test_rows",
                source=sensitivity_source,
                value=str(int(row["excluded_test_rows"])),
                required_docs=[
                    "outputs/manuscript_scaffold.md",
                    "outputs/manuscript_draft_ieee.tex",
                    "outputs/near_duplicate_metric_sensitivity.md",
                ],
            )
        )
    return checks


def check_lexical_shift_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/lexical_shift_summary.csv"
    table = pd.read_csv(root / source)
    checks: list[ClaimCheck] = []
    for setting in ["Within-GEDE", "Held-out BAWE", "GEDE -> HC3", "HC3 -> GEDE"]:
        row = table[table["setting"] == setting].iloc[0]
        for metric in [
            "train_generated_share",
            "test_generated_share",
            "test_oov_token_rate",
            "js_divergence_unigram",
        ]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} lexical shift {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=[
                        "outputs/manuscript_scaffold.md",
                        "outputs/manuscript_draft_ieee.tex",
                        "outputs/lexical_shift_summary.md",
                    ],
                )
            )
    return checks


def check_base_rate_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/base_rate_sensitivity.csv"
    table = pd.read_csv(root / source)
    specs = [
        ("Within-GEDE", "default_threshold"),
        ("Held-out BAWE", "default_threshold"),
        ("GEDE -> HC3", "default_threshold"),
        ("HC3 -> GEDE", "default_threshold"),
        ("Held-out BAWE", "fpr_target_0.05"),
        ("GEDE -> HC3", "fpr_target_0.05"),
        ("HC3 -> GEDE", "fpr_target_0.05"),
    ]
    checks: list[ClaimCheck] = []
    for setting, operating_point in specs:
        row = table[
            (table["setting"] == setting)
            & (table["operating_point"] == operating_point)
            & (table["assumed_prevalence"].sub(0.10).abs() < 1e-9)
        ].iloc[0]
        for metric in [
            "measured_false_positive_rate",
            "measured_false_negative_rate",
            "projected_flag_rate",
            "positive_predictive_value",
            "false_discovery_rate",
        ]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} {operating_point} base-rate {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=[
                        "outputs/manuscript_scaffold.md",
                        "outputs/manuscript_draft_ieee.tex",
                        "outputs/base_rate_sensitivity.md",
                    ],
                )
            )
    return checks


def check_slice_risk_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/slice_risk_summary.csv"
    table = pd.read_csv(root / source)
    specs = [
        ("Held-out BAWE", "highest length-bin FPR"),
        ("GEDE -> HC3", "highest domain FPR"),
        ("GEDE -> HC3", "highest domain FNR"),
        ("HC3 -> GEDE", "highest domain FNR"),
    ]
    checks: list[ClaimCheck] = []
    for setting, risk_slice in specs:
        row = table[(table["setting"] == setting) & (table["risk_slice"] == risk_slice)].iloc[0]
        for metric in ["n", "false_positive_count", "false_negative_count"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} {risk_slice} slice {metric}",
                    source=source,
                    value=str(int(row[metric])),
                    required_docs=MANUSCRIPT_DOCS,
                )
            )
        for metric in ["false_positive_rate", "false_negative_rate"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} {risk_slice} slice {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=MANUSCRIPT_DOCS,
                )
            )
    return checks


def check_abstention_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/bawe_word_logreg_abstention.csv"
    table = pd.read_csv(root / source)
    row = table.loc[table["confidence_cutoff"].sub(0.99).abs().idxmin()]
    checks = [
        doc_value_check(
            docs,
            name="BAWE abstention cutoff",
            source=source,
            value=format_float(row["confidence_cutoff"]),
            required_docs=DOCS_TO_CHECK,
        )
    ]
    for metric in ["coverage", "false_positive_rate", "f1"]:
        checks.append(
            doc_value_check(
                docs,
                name=f"BAWE abstention {metric}",
                source=source,
                value=format_float(row[metric]),
                required_docs=DOCS_TO_CHECK,
            )
        )
    return checks


def check_operating_point_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/abstention_operating_points.csv"
    table = pd.read_csv(root / source)
    specs = [
        ("Held-out BAWE", "word_logreg", 0.05),
        ("GEDE -> HC3", "word_logreg", 0.05),
        ("HC3 -> GEDE", "nb", 0.05),
    ]
    checks: list[ClaimCheck] = []
    for setting, model, target_fpr in specs:
        row = table[
            (table["setting"] == setting)
            & (table["model"] == model)
            & (table["target_false_positive_rate"].sub(target_fpr).abs() < 1e-9)
        ].iloc[0]
        for metric in [
            "target_false_positive_rate",
            "confidence_cutoff",
            "coverage",
            "false_positive_rate",
            "false_negative_rate",
        ]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"{setting} operating point {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=MANUSCRIPT_DOCS,
                )
            )
    return checks


def check_mixed_claims(root: Path, docs: dict[str, str]) -> list[ClaimCheck]:
    source = "outputs/paper_artifacts/tables/mixed_contribution_word_logreg_summary.csv"
    table = pd.read_csv(root / source)
    checks: list[ClaimCheck] = []
    for _, row in table.iterrows():
        level = str(row["contribution_level"])
        checks.append(
            doc_value_check(
                docs,
                name=f"mixed {level} n",
                source=source,
                value=str(int(row["n"])),
                required_docs=MANUSCRIPT_AND_SUMMARY_DOCS,
            )
        )
        for metric in ["mean_prob_ai", "pct_predicted_ai"]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"mixed {level} {metric}",
                    source=source,
                    value=format_float(row[metric]),
                    required_docs=MANUSCRIPT_AND_SUMMARY_DOCS,
                )
            )
    uncertainty_source = "outputs/paper_artifacts/tables/mixed_contribution_uncertainty.csv"
    uncertainty = pd.read_csv(root / uncertainty_source)
    for _, row in uncertainty.iterrows():
        level = str(row["contribution_level"])
        for metric in [
            "mean_prob_ai_ci_low",
            "mean_prob_ai_ci_high",
            "pct_predicted_ai_ci_low",
            "pct_predicted_ai_ci_high",
        ]:
            checks.append(
                doc_value_check(
                    docs,
                    name=f"mixed {level} uncertainty {metric}",
                    source=uncertainty_source,
                    value=format_float(row[metric]),
                    required_docs=[
                        "outputs/manuscript_scaffold.md",
                        "outputs/manuscript_draft_ieee.tex",
                        "outputs/mixed_contribution_uncertainty.md",
                    ],
                )
            )
    return checks


def metric_checks(
    docs: dict[str, str],
    source: str,
    row: pd.Series,
    label: str,
    metrics: Iterable[str],
    required_docs: list[str],
) -> list[ClaimCheck]:
    return [
        doc_value_check(
            docs,
            name=f"{label} {metric}",
            source=source,
            value=format_float(row[metric]),
            required_docs=required_docs,
        )
        for metric in metrics
    ]


def doc_value_check(
    docs: dict[str, str],
    *,
    name: str,
    source: str,
    value: str,
    required_docs: list[str],
) -> ClaimCheck:
    variants = value_variants(value)
    found_in = [
        path
        for path in required_docs
        if any(variant in normalized_text(docs[path]) for variant in variants)
    ]
    return ClaimCheck(
        name=name,
        source=source,
        value=value,
        docs=required_docs,
        found_in=found_in,
        passed=len(found_in) == len(required_docs),
    )


def read_docs(root: Path, paths: list[str]) -> dict[str, str]:
    docs = {}
    for path in paths:
        full_path = root / path
        if not full_path.exists():
            raise FileNotFoundError(full_path)
        docs[path] = full_path.read_text(encoding="utf-8")
    return docs


def format_float(value) -> str:
    return f"{float(value):.4f}"


def normalized_text(text: str) -> str:
    return text.replace(",", "")


def value_variants(value: str) -> set[str]:
    normalized = value.replace(",", "")
    variants = {normalized}
    if "." in normalized:
        stripped = normalized.rstrip("0")
        if stripped.endswith("."):
            stripped = f"{stripped}0"
        variants.add(stripped)
    return {variant for variant in variants if variant}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify that reported manuscript claims match generated metric tables."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="outputs/claim_verification_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    main()
