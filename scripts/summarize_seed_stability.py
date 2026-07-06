#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


SEED_RUNS = [
    (42, "gede_clear_within_baseline"),
    (7, "gede_clear_within_seed7_wordlr_stability"),
    (13, "gede_clear_within_seed13_wordlr_stability"),
    (99, "gede_clear_within_seed99_wordlr_stability"),
]

METRICS = [
    "f1",
    "roc_auc",
    "false_positive_rate",
    "false_negative_rate",
    "brier",
    "ece_10",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_csv = root / args.out_csv
    out_summary_csv = root / args.out_summary_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    rows = []
    provenance = []
    for seed, suffix in SEED_RUNS:
        run_dir = find_latest_run(root / args.results_root, suffix)
        metrics = pd.read_csv(run_dir / "metrics.csv")
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        row = metrics[
            (metrics["model"] == "word_logreg")
            & (metrics["probability"].str.startswith("calibrated"))
        ].iloc[0]
        if int(metadata["seed"]) != seed:
            raise ValueError(f"{run_dir} reports seed {metadata['seed']}, expected {seed}")
        rows.append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "test_rows": int(row["n"]),
                "f1": float(row["f1"]),
                "roc_auc": float(row["roc_auc"]),
                "false_positive_rate": float(row["false_positive_rate"]),
                "false_negative_rate": float(row["false_negative_rate"]),
                "brier": float(row["brier"]),
                "ece_10": float(row["ece_10"]),
                "train_seconds": float(row["train_seconds"]),
                "test_inference_seconds": float(row["test_inference_seconds"]),
            }
        )
        provenance.append(
            {
                "seed": seed,
                "suffix": suffix,
                "run_dir": str(run_dir),
                "started_at_utc": metadata["started_at_utc"],
                "split_report": metadata["split_report"],
            }
        )

    table = pd.DataFrame(rows).sort_values("seed")
    summary = summarize(table)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    summary.to_csv(out_summary_csv, index=False)
    out_md.write_text(render_markdown(table, summary), encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "runs": provenance,
                "summary_csv": args.out_summary_csv,
                "per_seed_csv": args.out_csv,
                "notes": [
                    "This summarizes actual saved within-GEDE word-logistic-regression runs.",
                    "It does not rerun experiments or invent metrics.",
                    "The seed 42 row is the primary manuscript run; seeds 7, 13, and 99 are additional stability runs.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "per_seed_csv": str(out_csv),
                "summary_csv": str(out_summary_csv),
                "summary_md": str(out_md),
            },
            indent=2,
        )
    )


def find_latest_run(results_root: Path, suffix: str) -> Path:
    matches = sorted(
        path
        for path in results_root.iterdir()
        if path.is_dir() and path.name.endswith(suffix) and "smoke" not in path.name
    )
    if not matches:
        raise FileNotFoundError(f"No result run ending with {suffix!r} under {results_root}")
    return matches[-1]


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        values = table[metric]
        rows.append(
            {
                "metric": metric,
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
            }
        )
    return pd.DataFrame(rows)


def render_markdown(table: pd.DataFrame, summary: pd.DataFrame) -> str:
    lines = [
        "# Within-GEDE Seed Stability",
        "",
        "This file is generated from saved within-GEDE word-logistic-regression runs.",
        "It checks whether the primary random split is an isolated result.",
        "",
        "## Per-Seed Metrics",
        "",
        "| Seed | F1 | ROC-AUC | FPR | FNR | Brier | ECE |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| {seed} | {f1:.4f} | {roc_auc:.4f} | {fpr:.4f} | {fnr:.4f} | {brier:.4f} | {ece:.4f} |".format(
                seed=int(row["seed"]),
                f1=float(row["f1"]),
                roc_auc=float(row["roc_auc"]),
                fpr=float(row["false_positive_rate"]),
                fnr=float(row["false_negative_rate"]),
                brier=float(row["brier"]),
                ece=float(row["ece_10"]),
            )
        )
    lines.extend(
        [
            "",
            "## Metric Ranges",
            "",
            "| Metric | Min | Max | Mean | Std |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in summary.iterrows():
        lines.append(
            "| {metric} | {min:.4f} | {max:.4f} | {mean:.4f} | {std:.4f} |".format(
                metric=row["metric"],
                min=float(row["min"]),
                max=float(row["max"]),
                mean=float(row["mean"]),
                std=float(row["std"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation: within-GEDE F1 and ROC-AUC are stable across these four",
            "random seeds, while false-positive rate still varies enough to justify",
            "reporting risk metrics rather than only aggregate F1.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize within-GEDE seed stability runs.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--results-root", default="work/results")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/within_seed_stability.csv",
    )
    parser.add_argument(
        "--out-summary-csv",
        default="outputs/paper_artifacts/tables/within_seed_stability_summary.csv",
    )
    parser.add_argument("--out-md", default="outputs/within_seed_stability.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/within_seed_stability_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
