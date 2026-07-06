#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "work/.matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aigendetect.data import deduplicate_texts, load_text_dataset


MODEL_LABELS = {
    "word_logreg": "Word TF-IDF LR",
    "char_logreg": "Char TF-IDF LR",
    "hybrid_logreg": "Hybrid LR",
    "nb": "Complement NB",
}


def main() -> None:
    args = parse_args()
    results_root = Path(args.results_root)
    outdir = Path(args.outdir)
    tables_dir = outdir / "tables"
    figures_dir = outdir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    within = find_run(results_root, "gede_clear_within_baseline")
    domain_runs = {
        "BAWE": find_run(results_root, "gede_domainshift_test_bawe_extended_abstention"),
        "argument-annotated-essays": find_run(results_root, "gede_domainshift_test_aae"),
        "persuade": find_run(results_root, "gede_domainshift_test_persuade"),
    }
    cross_runs = {
        "GEDE -> HC3": optional_find_run(results_root, "cross_train_gede_test_hc3"),
        "HC3 -> GEDE": optional_find_run(results_root, "cross_train_hc3_test_gede"),
    }
    cross_runs = {name: run for name, run in cross_runs.items() if run is not None}
    mixed = find_run(results_root, "gede_mixed_holdout_scores")

    root = Path(args.root)
    dataset_table = write_dataset_composition_table(root, tables_dir)
    domain_label_table = write_domain_label_composition_table(root, tables_dir)
    within_table = write_within_table(within, tables_dir)
    domain_table = write_domain_shift_table(domain_runs, tables_dir)
    domain_word_table = write_domain_shift_word_table(domain_table, tables_dir)
    cross_table = write_cross_dataset_table(cross_runs, tables_dir) if cross_runs else pd.DataFrame()
    calibration_table = write_calibration_summary(
        within_table, domain_table, cross_table, tables_dir
    )
    calibration_effect_table = write_calibration_effect_table(
        within=within,
        domain_runs=domain_runs,
        cross_runs=cross_runs,
        tables_dir=tables_dir,
    )
    bawe_model_table = write_bawe_model_comparison_table(domain_table, tables_dir)
    abstention_table = write_abstention_table(domain_runs["BAWE"], tables_dir)
    mixed_table = write_mixed_table(mixed, tables_dir)
    runtime_table = write_runtime_summary(within, cross_runs, tables_dir)

    plot_domain_shift(domain_table, figures_dir / "domain_shift_f1_fpr.png")
    if not cross_table.empty:
        plot_cross_dataset_transfer(cross_table, figures_dir / "cross_dataset_transfer_f1_fpr.png")
    plot_abstention_tradeoff(abstention_table, figures_dir / "bawe_abstention_tradeoff.png")
    plot_mixed_holdout(mixed_table, figures_dir / "mixed_contribution_ai_probability.png")
    plot_reliability(
        within / "predictions_word_logreg.csv",
        figures_dir / "reliability_within_word_logreg.png",
        title="Within-Dataset Reliability: Word TF-IDF LR",
    )
    plot_reliability(
        domain_runs["BAWE"] / "predictions_word_logreg.csv",
        figures_dir / "reliability_bawe_shift_word_logreg.png",
        title="Held-Out BAWE Reliability: Word TF-IDF LR",
    )

    write_report(
        outdir / "paper_artifacts_summary.md",
        within=within,
        domain_runs=domain_runs,
        cross_runs=cross_runs,
        mixed=mixed,
        dataset_table=dataset_table,
        domain_label_table=domain_label_table,
        domain_table=domain_table,
        domain_word_table=domain_word_table,
        cross_table=cross_table,
        calibration_effect_table=calibration_effect_table,
        bawe_model_table=bawe_model_table,
        calibration_table=calibration_table,
        abstention_table=abstention_table,
        mixed_table=mixed_table,
        runtime_table=runtime_table,
    )
    print(json.dumps({"outdir": str(outdir)}, indent=2))


def find_run(results_root: Path, suffix: str) -> Path:
    matches = sorted(
        [
            path
            for path in results_root.iterdir()
            if path.is_dir() and path.name.endswith(suffix) and "smoke" not in path.name
        ]
    )
    if not matches:
        raise FileNotFoundError(f"No result run ending with {suffix!r} under {results_root}")
    return matches[-1]


def optional_find_run(results_root: Path, suffix: str) -> Path | None:
    try:
        return find_run(results_root, suffix)
    except FileNotFoundError:
        return None


def read_metrics(run_dir: Path) -> pd.DataFrame:
    metrics = pd.read_csv(run_dir / "metrics.csv")
    metrics["run_dir"] = str(run_dir)
    return metrics


def write_dataset_composition_table(root: Path, tables_dir: Path) -> pd.DataFrame:
    validation_specs = [
        ("GEDE clear", root / "work/results/gede_clear_validation.json"),
        ("HC3", root / "work/results/hc3_validation.json"),
        ("GEDE+HC3 combined", root / "work/results/gede_hc3_combined_validation.json"),
    ]
    rows = []
    for dataset, path in validation_specs:
        if not path.exists():
            raise FileNotFoundError(path)
        report = json.loads(path.read_text(encoding="utf-8"))
        raw = report["raw"]
        dedup = report["after_deduplication"]
        rows.append(
            {
                "dataset": dataset,
                "source_path": report["source_path"],
                "raw_rows": raw["rows"],
                "deduplicated_rows": dedup["rows"],
                "human_rows": dedup["labels"].get("0", 0),
                "generated_rows": dedup["labels"].get("1", 0),
                "domain_count": len(dedup["domains"]),
                "empty_text_rows": dedup["empty_text_rows"],
                "duplicate_text_hashes": dedup["duplicate_text_hashes"],
                "domains": "; ".join(dedup["domains"].keys()),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "dataset_composition.csv", index=False)
    return table


def write_domain_label_composition_table(root: Path, tables_dir: Path) -> pd.DataFrame:
    specs = [
        ("GEDE clear", root / "work/data/processed/gede_clear_human_vs_generated.csv"),
        ("HC3", root / "work/data/processed/hc3_all_flattened.csv"),
        ("GEDE+HC3 combined", root / "work/data/processed/gede_hc3_combined.csv"),
    ]
    rows = []
    for dataset, path in specs:
        df = load_text_dataset(
            path,
            text_col="text",
            label_col="label",
            domain_col="domain",
            dataset_name=dataset,
        )
        clean, _ = deduplicate_texts(df)
        grouped = (
            clean.groupby("domain")["label"]
            .agg(
                n="size",
                human_rows=lambda values: int((values == 0).sum()),
                generated_rows=lambda values: int((values == 1).sum()),
            )
            .reset_index()
        )
        grouped.insert(0, "dataset", dataset)
        grouped["generated_share"] = grouped["generated_rows"] / grouped["n"]
        grouped["human_share"] = grouped["human_rows"] / grouped["n"]
        rows.append(grouped)
    table = pd.concat(rows, ignore_index=True)
    table = table[
        [
            "dataset",
            "domain",
            "n",
            "human_rows",
            "generated_rows",
            "human_share",
            "generated_share",
        ]
    ]
    table.to_csv(tables_dir / "domain_label_composition.csv", index=False)
    return table


def write_within_table(within: Path, tables_dir: Path) -> pd.DataFrame:
    metrics = read_metrics(within)
    table = metrics[metrics["probability"].str.startswith("calibrated")].copy()
    table["model_label"] = table["model"].map(MODEL_LABELS)
    keep = [
        "model",
        "model_label",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "brier",
        "ece_10",
        "false_positive_rate",
        "false_negative_rate",
        "train_seconds",
        "test_inference_seconds",
        "run_dir",
    ]
    table[keep].to_csv(tables_dir / "within_dataset_calibrated_metrics.csv", index=False)
    return table[keep]


def write_domain_shift_table(domain_runs: dict[str, Path], tables_dir: Path) -> pd.DataFrame:
    rows = []
    for heldout_domain, run_dir in domain_runs.items():
        metrics = read_metrics(run_dir)
        table = metrics[metrics["probability"].str.startswith("calibrated")].copy()
        table["heldout_domain"] = heldout_domain
        rows.append(table)
    combined = pd.concat(rows, ignore_index=True)
    combined["model_label"] = combined["model"].map(MODEL_LABELS)
    keep = [
        "heldout_domain",
        "model",
        "model_label",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "brier",
        "ece_10",
        "false_positive_rate",
        "false_negative_rate",
        "run_dir",
    ]
    combined[keep].to_csv(tables_dir / "domain_shift_calibrated_metrics.csv", index=False)
    return combined[keep]


def write_domain_shift_word_table(domain_table: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    table = domain_table[domain_table["model"] == "word_logreg"].copy()
    order = ["BAWE", "argument-annotated-essays", "persuade"]
    table["heldout_domain"] = pd.Categorical(
        table["heldout_domain"], categories=order, ordered=True
    )
    table = table.sort_values("heldout_domain")
    keep = [
        "heldout_domain",
        "model",
        "model_label",
        "f1",
        "roc_auc",
        "false_positive_rate",
        "false_negative_rate",
        "run_dir",
    ]
    table[keep].to_csv(tables_dir / "domain_shift_word_logreg_summary.csv", index=False)
    return table[keep]


def write_cross_dataset_table(cross_runs: dict[str, Path], tables_dir: Path) -> pd.DataFrame:
    rows = []
    for transfer_setting, run_dir in cross_runs.items():
        metrics = read_metrics(run_dir)
        table = metrics[metrics["probability"].str.startswith("calibrated")].copy()
        table["transfer_setting"] = transfer_setting
        rows.append(table)
    combined = pd.concat(rows, ignore_index=True)
    combined["model_label"] = combined["model"].map(MODEL_LABELS)
    keep = [
        "transfer_setting",
        "model",
        "model_label",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "brier",
        "ece_10",
        "false_positive_rate",
        "false_negative_rate",
        "run_dir",
    ]
    combined[keep].to_csv(tables_dir / "cross_dataset_calibrated_metrics.csv", index=False)
    return combined[keep]


def write_calibration_summary(
    within_table: pd.DataFrame,
    domain_table: pd.DataFrame,
    cross_table: pd.DataFrame,
    tables_dir: Path,
) -> pd.DataFrame:
    specs = [
        (
            "Within-GEDE",
            within_table[within_table["model"] == "word_logreg"],
        ),
        (
            "Held-out BAWE",
            domain_table[
                (domain_table["heldout_domain"] == "BAWE")
                & (domain_table["model"] == "word_logreg")
            ],
        ),
    ]
    if not cross_table.empty:
        specs.extend(
            [
                (
                    "GEDE -> HC3",
                    cross_table[
                        (cross_table["transfer_setting"] == "GEDE -> HC3")
                        & (cross_table["model"] == "word_logreg")
                    ],
                ),
                (
                    "HC3 -> GEDE",
                    cross_table[
                        (cross_table["transfer_setting"] == "HC3 -> GEDE")
                        & (cross_table["model"] == "nb")
                    ],
                ),
            ]
        )

    rows = []
    for setting, selected in specs:
        if selected.empty:
            continue
        row = selected.iloc[0]
        rows.append(
            {
                "setting": setting,
                "model": row["model"],
                "model_label": row["model_label"],
                "brier": row["brier"],
                "ece_10": row["ece_10"],
                "roc_auc": row["roc_auc"],
                "false_positive_rate": row["false_positive_rate"],
                "false_negative_rate": row["false_negative_rate"],
                "run_dir": row["run_dir"],
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(tables_dir / "calibration_summary.csv", index=False)
    return summary


def write_calibration_effect_table(
    *,
    within: Path,
    domain_runs: dict[str, Path],
    cross_runs: dict[str, Path],
    tables_dir: Path,
) -> pd.DataFrame:
    specs = [
        ("Within-GEDE", within, "word_logreg", "Word TF-IDF LR"),
        ("Held-out BAWE", domain_runs["BAWE"], "word_logreg", "Word TF-IDF LR"),
    ]
    if "GEDE -> HC3" in cross_runs:
        specs.append(("GEDE -> HC3", cross_runs["GEDE -> HC3"], "word_logreg", "Word TF-IDF LR"))
    if "HC3 -> GEDE" in cross_runs:
        specs.append(("HC3 -> GEDE", cross_runs["HC3 -> GEDE"], "nb", "Complement NB"))

    rows = []
    for setting, run_dir, model, model_label in specs:
        metrics = read_metrics(run_dir)
        raw = metrics[(metrics["model"] == model) & (metrics["probability"] == "raw")].iloc[0]
        calibrated = metrics[
            (metrics["model"] == model)
            & (metrics["probability"].str.startswith("calibrated"))
        ].iloc[0]
        rows.append(
            {
                "setting": setting,
                "model": model,
                "model_label": model_label,
                "raw_brier": float(raw["brier"]),
                "calibrated_brier": float(calibrated["brier"]),
                "delta_brier": float(calibrated["brier"] - raw["brier"]),
                "raw_ece_10": float(raw["ece_10"]),
                "calibrated_ece_10": float(calibrated["ece_10"]),
                "delta_ece_10": float(calibrated["ece_10"] - raw["ece_10"]),
                "raw_false_positive_rate": float(raw["false_positive_rate"]),
                "calibrated_false_positive_rate": float(calibrated["false_positive_rate"]),
                "raw_false_negative_rate": float(raw["false_negative_rate"]),
                "calibrated_false_negative_rate": float(calibrated["false_negative_rate"]),
                "run_dir": str(run_dir),
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "calibration_effect.csv", index=False)
    return table


def write_bawe_model_comparison_table(
    domain_table: pd.DataFrame,
    tables_dir: Path,
) -> pd.DataFrame:
    table = domain_table[domain_table["heldout_domain"] == "BAWE"].copy()
    order = ["word_logreg", "char_logreg", "hybrid_logreg", "nb"]
    table["model"] = pd.Categorical(table["model"], categories=order, ordered=True)
    table = table.sort_values("model")
    keep = [
        "model",
        "model_label",
        "f1",
        "roc_auc",
        "false_positive_rate",
        "false_negative_rate",
        "brier",
        "ece_10",
        "run_dir",
    ]
    table[keep].to_csv(tables_dir / "bawe_model_comparison.csv", index=False)
    return table[keep]


def write_abstention_table(bawe_run: Path, tables_dir: Path) -> pd.DataFrame:
    abstention = pd.read_csv(bawe_run / "abstention.csv")
    table = abstention[
        (abstention["model"] == "word_logreg")
        & (abstention["probability"].str.startswith("calibrated"))
    ].copy()
    table["model_label"] = table["model"].map(MODEL_LABELS)
    keep = [
        "model",
        "model_label",
        "confidence_cutoff",
        "coverage",
        "abstention_rate",
        "accuracy",
        "f1",
        "false_positive_rate",
        "false_negative_rate",
        "tp",
        "fp",
        "tn",
        "fn",
    ]
    table[keep].to_csv(tables_dir / "bawe_word_logreg_abstention.csv", index=False)
    return table[keep]


def write_mixed_table(mixed: Path, tables_dir: Path) -> pd.DataFrame:
    summary = pd.read_csv(mixed / "holdout_summary.csv")
    table = summary[
        (summary["model"] == "word_logreg")
        & (summary["grouping"] == "contribution_level")
    ].copy()
    order = ["Improved-Human", "Rewrite-Human", "Humanize", "Rewrite-LLM"]
    table["contribution_level"] = pd.Categorical(
        table["contribution_level"], categories=order, ordered=True
    )
    table = table.sort_values("contribution_level")
    table.to_csv(tables_dir / "mixed_contribution_word_logreg_summary.csv", index=False)
    return table


def write_runtime_summary(
    within: Path,
    cross_runs: dict[str, Path],
    tables_dir: Path,
) -> pd.DataFrame:
    specs = [
        ("Within-GEDE", within, "word_logreg", "Word TF-IDF LR"),
    ]
    if "GEDE -> HC3" in cross_runs:
        specs.append(("GEDE -> HC3", cross_runs["GEDE -> HC3"], "word_logreg", "Word TF-IDF LR"))
    if "HC3 -> GEDE" in cross_runs:
        specs.append(("HC3 -> GEDE", cross_runs["HC3 -> GEDE"], "nb", "Complement NB"))

    rows = []
    for setting, run_dir, model, model_label in specs:
        metrics = read_metrics(run_dir)
        row = metrics[
            (metrics["model"] == model)
            & (metrics["probability"].str.startswith("calibrated"))
        ].iloc[0]
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        split_report = metadata["split_report"]
        test_rows = int(split_report["test_rows"])
        inference_seconds = float(row["test_inference_seconds"])
        rows.append(
            {
                "setting": setting,
                "model": model,
                "model_label": model_label,
                "train_rows": int(split_report["train_rows"]),
                "validation_rows": int(split_report["validation_rows"]),
                "test_rows": test_rows,
                "train_seconds": float(row["train_seconds"]),
                "test_inference_seconds": inference_seconds,
                "test_rows_per_second": test_rows / inference_seconds if inference_seconds else None,
                "run_dir": str(run_dir),
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "runtime_summary.csv", index=False)
    return table


def plot_domain_shift(domain_table: pd.DataFrame, path: Path) -> None:
    word = domain_table[domain_table["model"] == "word_logreg"].copy()
    x = np.arange(len(word))
    width = 0.35
    fig, ax1 = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    ax1.bar(x - width / 2, word["f1"], width, label="F1", color="#2a6f97")
    ax1.set_ylabel("F1")
    ax1.set_ylim(0.90, 1.01)
    ax1.set_xticks(x)
    ax1.set_xticklabels(word["heldout_domain"], rotation=20, ha="right")

    ax2 = ax1.twinx()
    ax2.bar(
        x + width / 2,
        word["false_positive_rate"],
        width,
        label="False-positive rate",
        color="#c44536",
    )
    ax2.set_ylabel("False-positive rate")
    ax2.set_ylim(0, max(0.35, word["false_positive_rate"].max() * 1.2))

    lines, labels = [], []
    for axis in [ax1, ax2]:
        line, label = axis.get_legend_handles_labels()
        lines.extend(line)
        labels.extend(label)
    ax1.legend(lines, labels, loc="upper right")
    ax1.set_title("Domain Shift: High F1 Can Hide False-Positive Risk")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cross_dataset_transfer(cross_table: pd.DataFrame, path: Path) -> None:
    focus = cross_table[cross_table["model"].isin(["word_logreg", "nb"])].copy()
    focus["label"] = focus["transfer_setting"] + "\n" + focus["model_label"]
    x = np.arange(len(focus))
    width = 0.35
    fig, ax1 = plt.subplots(figsize=(8.2, 4.4), dpi=180)
    ax1.bar(x - width / 2, focus["f1"], width, label="F1", color="#2a6f97")
    ax1.set_ylabel("F1")
    ax1.set_ylim(0, 1.01)
    ax1.set_xticks(x)
    ax1.set_xticklabels(focus["label"], rotation=16, ha="right")

    ax2 = ax1.twinx()
    ax2.bar(
        x + width / 2,
        focus["false_positive_rate"],
        width,
        label="False-positive rate",
        color="#c44536",
    )
    ax2.set_ylabel("False-positive rate")
    ax2.set_ylim(0, max(0.35, focus["false_positive_rate"].max() * 1.2))

    lines, labels = [], []
    for axis in [ax1, ax2]:
        line, label = axis.get_legend_handles_labels()
        lines.extend(line)
        labels.extend(label)
    ax1.legend(lines, labels, loc="upper right")
    ax1.set_title("Cross-Dataset Transfer: Model Behavior Changes by Source Corpus")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_abstention_tradeoff(abstention: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    ax.plot(
        abstention["coverage"],
        abstention["false_positive_rate"],
        marker="o",
        color="#c44536",
        label="False-positive rate",
    )
    for _, row in abstention.iterrows():
        if row["confidence_cutoff"] in {0.5, 0.8, 0.9, 0.95, 0.99}:
            ax.annotate(
                f"{row['confidence_cutoff']:.2f}",
                (row["coverage"], row["false_positive_rate"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )
    ax.set_xlabel("Coverage")
    ax.set_ylabel("False-positive rate")
    ax.set_title("Held-Out BAWE: Abstention Controls Risk by Sacrificing Coverage")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mixed_holdout(mixed: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    labels = mixed["contribution_level"].astype(str)
    ax.bar(labels, mixed["mean_prob_ai"], color="#2a6f97", label="Mean AI probability")
    ax.scatter(labels, mixed["pct_predicted_ai"], color="#c44536", label="Predicted AI share", zorder=3)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score / share")
    ax.set_title("Mixed-Contribution Holdout: Detector Scores Vary by Contribution Level")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_reliability(predictions_path: Path, out_path: Path, *, title: str, n_bins: int = 10) -> None:
    df = pd.read_csv(predictions_path)
    probabilities = df["prob_calibrated"].to_numpy()
    labels = df["label"].to_numpy()
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (probabilities >= lo) & (probabilities <= hi)
        else:
            mask = (probabilities >= lo) & (probabilities < hi)
        if not mask.any():
            continue
        rows.append(
            {
                "bin_mid": (lo + hi) / 2,
                "mean_probability": float(probabilities[mask].mean()),
                "observed_ai_rate": float(labels[mask].mean()),
                "n": int(mask.sum()),
            }
        )
    rel = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(4.8, 4.5), dpi=180)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1)
    sizes = 20 + 160 * (rel["n"] / rel["n"].max())
    ax.scatter(
        rel["mean_probability"],
        rel["observed_ai_rate"],
        s=sizes,
        color="#2a6f97",
        alpha=0.85,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted AI probability")
    ax.set_ylabel("Observed AI fraction")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_report(
    path: Path,
    *,
    within: Path,
    domain_runs: dict[str, Path],
    cross_runs: dict[str, Path],
    mixed: Path,
    dataset_table: pd.DataFrame,
    domain_label_table: pd.DataFrame,
    domain_table: pd.DataFrame,
    domain_word_table: pd.DataFrame,
    cross_table: pd.DataFrame,
    calibration_effect_table: pd.DataFrame,
    bawe_model_table: pd.DataFrame,
    calibration_table: pd.DataFrame,
    abstention_table: pd.DataFrame,
    mixed_table: pd.DataFrame,
    runtime_table: pd.DataFrame,
) -> None:
    word_domain = domain_table[domain_table["model"] == "word_logreg"].copy()
    hardest = word_domain.sort_values("false_positive_rate", ascending=False).iloc[0]
    strict = abstention_table.loc[
        abstention_table["confidence_cutoff"].sub(0.99).abs().idxmin()
    ]

    mixed_markdown = simple_markdown_table(
        mixed_table[["contribution_level", "n", "mean_prob_ai", "pct_predicted_ai"]]
    )
    calibration_markdown = simple_markdown_table(
        calibration_table[["setting", "model_label", "brier", "ece_10"]]
    )
    calibration_effect_markdown = simple_markdown_table(
        calibration_effect_table[
            [
                "setting",
                "model_label",
                "raw_ece_10",
                "calibrated_ece_10",
                "raw_false_positive_rate",
                "calibrated_false_positive_rate",
            ]
        ]
    )
    bawe_model_markdown = simple_markdown_table(
        bawe_model_table[
            [
                "model_label",
                "f1",
                "roc_auc",
                "false_positive_rate",
                "false_negative_rate",
            ]
        ]
    )
    domain_word_markdown = simple_markdown_table(
        domain_word_table[
            [
                "heldout_domain",
                "f1",
                "roc_auc",
                "false_positive_rate",
                "false_negative_rate",
            ]
        ]
    )
    dataset_markdown = simple_markdown_table(
        dataset_table[
            [
                "dataset",
                "raw_rows",
                "deduplicated_rows",
                "human_rows",
                "generated_rows",
                "domain_count",
            ]
        ]
    )
    domain_label_markdown = simple_markdown_table(
        domain_label_table[
            (domain_label_table["dataset"].isin(["GEDE clear", "HC3"]))
        ][
            [
                "dataset",
                "domain",
                "n",
                "human_rows",
                "generated_rows",
                "generated_share",
            ]
        ]
    )
    runtime_markdown = simple_markdown_table(
        runtime_table[
            [
                "setting",
                "model_label",
                "train_rows",
                "test_rows",
                "train_seconds",
                "test_inference_seconds",
            ]
        ]
    )

    cross_source_lines = ""
    cross_evidence = ""
    cross_tables = ""
    cross_figures = ""
    distilbert_evidence = ""
    distilbert_tables = ""
    distilbert_summary_path = path.parent / "tables" / "distilbert_colab_summary.csv"
    if distilbert_summary_path.exists():
        distilbert_table = pd.read_csv(distilbert_summary_path)
        distilbert_markdown = simple_markdown_table(
            distilbert_table[
                [
                    "setting",
                    "train_rows",
                    "validation_rows",
                    "test_rows",
                    "f1",
                    "roc_auc",
                    "false_positive_rate",
                    "false_negative_rate",
                ]
            ]
        )
        distilbert_evidence = (
            "## Imported DistilBERT Colab Evidence\n\n"
            "The real Colab transformer baseline has been imported and validated "
            "against the local dataset manifest. HC3 settings are capped/sampled "
            "Colab runs and should not be described as exact full-corpus replacements.\n\n"
            f"{distilbert_markdown}\n\n"
        )
        distilbert_tables = (
            "\n- `tables/distilbert_colab_metrics.csv`"
            "\n- `tables/distilbert_colab_summary_metadata.json`"
        )
    if cross_runs and not cross_table.empty:
        cross_source_lines = "\n".join(
            [f"- Cross-dataset {name}: `{run}`" for name, run in cross_runs.items()]
        )
        gede_to_hc3 = cross_table[
            (cross_table["transfer_setting"] == "GEDE -> HC3")
            & (cross_table["model"] == "word_logreg")
        ]
        hc3_to_gede_nb = cross_table[
            (cross_table["transfer_setting"] == "HC3 -> GEDE")
            & (cross_table["model"] == "nb")
        ]
        cross_evidence_lines = ["## Cross-Dataset Evidence"]
        if not gede_to_hc3.empty:
            row = gede_to_hc3.iloc[0]
            cross_evidence_lines.extend(
                [
                    "",
                    "GEDE-trained `word_logreg` transfers poorly to HC3:",
                    "",
                    f"- F1: {row['f1']:.4f}",
                    f"- ROC-AUC: {row['roc_auc']:.4f}",
                    f"- False-positive rate: {row['false_positive_rate']:.4f}",
                    f"- False-negative rate: {row['false_negative_rate']:.4f}",
                ]
            )
        if not hc3_to_gede_nb.empty:
            row = hc3_to_gede_nb.iloc[0]
            cross_evidence_lines.extend(
                [
                    "",
                    "HC3-trained `nb` transfers better to GEDE, but still has measurable errors:",
                    "",
                    f"- F1: {row['f1']:.4f}",
                    f"- ROC-AUC: {row['roc_auc']:.4f}",
                    f"- False-positive rate: {row['false_positive_rate']:.4f}",
                    f"- False-negative rate: {row['false_negative_rate']:.4f}",
                ]
            )
        cross_evidence = "\n".join(cross_evidence_lines) + "\n\n"
        cross_tables = "\n- `tables/cross_dataset_calibrated_metrics.csv`"
        cross_figures = "\n- `figures/cross_dataset_transfer_f1_fpr.png`"

    text = f"""# Paper Artifact Summary

This file is generated from saved experiment outputs. It excludes smoke-test data.

## Source Runs

- Within-dataset: `{within}`
- Domain shift BAWE: `{domain_runs['BAWE']}`
- Domain shift argument-annotated-essays: `{domain_runs['argument-annotated-essays']}`
- Domain shift persuade: `{domain_runs['persuade']}`
- HC3 external dataset validation and cross-dataset evidence are included when
  the corresponding saved runs exist.
{cross_source_lines}
- Mixed holdout: `{mixed}`

## Dataset Composition

{dataset_markdown}

Domain-level label composition:

{domain_label_markdown}

## Main Evidence So Far

The strongest current result is not high aggregate accuracy. It is the mismatch
between high domain-shift F1 and false-positive risk.

For `word_logreg`, the hardest held-out domain is `{hardest['heldout_domain']}`:

- F1: {hardest['f1']:.4f}
- ROC-AUC: {hardest['roc_auc']:.4f}
- False-positive rate: {hardest['false_positive_rate']:.4f}

Held-out BAWE model comparison:

{bawe_model_markdown}

Word-logistic-regression leave-one-domain summary:

{domain_word_markdown}

On held-out BAWE, strict abstention at confidence >= 0.99 gives:

- Coverage: {strict['coverage']:.4f}
- False-positive rate: {strict['false_positive_rate']:.4f}
- F1 on covered samples: {strict['f1']:.4f}

Mixed-contribution holdout, `word_logreg`:

{mixed_markdown}

Selected calibration summary:

{calibration_markdown}

Raw vs calibrated effect summary:

{calibration_effect_markdown}

Selected local runtime summary:

{runtime_markdown}

{cross_evidence}{distilbert_evidence}## Generated Tables

- `tables/within_dataset_calibrated_metrics.csv`
- `tables/dataset_composition.csv`
- `tables/domain_label_composition.csv`
- `tables/runtime_summary.csv`
- `tables/bawe_model_comparison.csv`
- `tables/domain_shift_word_logreg_summary.csv`
- `tables/domain_shift_calibrated_metrics.csv`{cross_tables}
- `tables/distilbert_colab_summary.csv`{distilbert_tables}
- `tables/calibration_summary.csv`
- `tables/calibration_effect.csv`
- `tables/bawe_word_logreg_abstention.csv`
- `tables/mixed_contribution_word_logreg_summary.csv`
- `tables/slice_risk_summary.csv` (generated by `scripts/summarize_slice_risks.py`)
- `tables/abstention_operating_points.csv` (generated by `scripts/summarize_operating_points.py`)
- `tables/trivial_baseline_comparison.csv` (generated by `scripts/summarize_trivial_baselines.py`)
- `tables/*_error_slices.csv`

## Generated Figures

- `figures/domain_shift_f1_fpr.png`{cross_figures}
- `figures/bawe_abstention_tradeoff.png`
- `figures/mixed_contribution_ai_probability.png`
- `figures/reliability_within_word_logreg.png`
- `figures/reliability_bawe_shift_word_logreg.png`

## Not Done Yet

- Venue framing is not finalized.
"""
    path.write_text(text, encoding="utf-8")


def simple_markdown_table(df: pd.DataFrame) -> str:
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda value: f"{value:.4f}")
        else:
            display[col] = display[col].astype(str)
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.to_numpy(dtype=str)]
    return "\n".join([header, separator, *rows])


def parse_args():
    parser = argparse.ArgumentParser(description="Generate paper tables and figures from saved runs.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--results-root", default="work/results")
    parser.add_argument("--outdir", default="outputs/paper_artifacts")
    return parser.parse_args()


if __name__ == "__main__":
    main()
