#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from audit_split_leakage import find_latest_run


LEVEL_ORDER = ["Improved-Human", "Rewrite-Human", "Humanize", "Rewrite-LLM"]

OUTPUT_COLUMNS = [
    "contribution_level",
    "n",
    "mean_prob_ai",
    "mean_prob_ai_ci_low",
    "mean_prob_ai_ci_high",
    "pct_predicted_ai",
    "pct_predicted_ai_ci_low",
    "pct_predicted_ai_ci_high",
    "median_prob_ai",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    run_dir = find_latest_run(root / args.results_root, args.run_suffix)
    scores_path = run_dir / f"holdout_scores_{args.model}.csv"
    if not scores_path.exists():
        raise FileNotFoundError(scores_path)

    scores = pd.read_csv(
        scores_path,
        usecols=["contribution_level", "prob_calibrated", "predicted_ai_calibrated"],
    )
    if scores.empty:
        raise ValueError(f"No rows found in {scores_path}")

    rng = np.random.default_rng(args.seed)
    rows = []
    for level in LEVEL_ORDER:
        group = scores[scores["contribution_level"] == level]
        if group.empty:
            raise ValueError(f"Missing contribution level {level!r} in {scores_path}")
        prob = group["prob_calibrated"].to_numpy(dtype=float)
        pred = group["predicted_ai_calibrated"].to_numpy(dtype=float)
        prob_ci = bootstrap_mean_ci(prob, rng, args.bootstrap_samples)
        pred_ci = bootstrap_mean_ci(pred, rng, args.bootstrap_samples)
        rows.append(
            {
                "contribution_level": level,
                "n": int(len(group)),
                "mean_prob_ai": float(prob.mean()),
                "mean_prob_ai_ci_low": prob_ci[0],
                "mean_prob_ai_ci_high": prob_ci[1],
                "pct_predicted_ai": float(pred.mean()),
                "pct_predicted_ai_ci_low": pred_ci[0],
                "pct_predicted_ai_ci_high": pred_ci[1],
                "median_prob_ai": float(np.median(prob)),
            }
        )

    table = pd.DataFrame(rows)[OUTPUT_COLUMNS]
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_md.write_text(render_markdown(table, run_dir, args), encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "run_dir": str(run_dir),
                "scores_path": str(scores_path),
                "model": args.model,
                "bootstrap_samples": args.bootstrap_samples,
                "seed": args.seed,
                "ci": "percentile_95",
                "summary_csv": args.out_csv,
                "summary_markdown": args.out_md,
                "notes": [
                    "Mixed-contribution rows are not treated as binary ground truth.",
                    "Intervals summarize uncertainty in score means and predicted-AI shares for the saved holdout scores.",
                    "No raw text is written to these outputs.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(out_csv), "summary_md": str(out_md)}, indent=2))


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, samples: int) -> tuple[float, float]:
    n = len(values)
    means = np.empty(samples, dtype=float)
    for idx in range(samples):
        sample_idx = rng.integers(0, n, size=n)
        means[idx] = values[sample_idx].mean()
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def render_markdown(table: pd.DataFrame, run_dir: Path, args: argparse.Namespace) -> str:
    lines = [
        "# Mixed-Contribution Uncertainty",
        "",
        "This generated summary adds percentile bootstrap intervals to the mixed-contribution holdout scores.",
        "The mixed rows are ambiguous contribution levels, not ordinary binary ground truth.",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Model: `{args.model}`",
        f"- Bootstrap samples: {args.bootstrap_samples}",
        f"- Seed: {args.seed}",
        "",
        "| Contribution level | n | Mean AI prob. | 95% CI | Predicted AI share | 95% CI |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| {level} | {n} | {mean:.4f} | [{mean_low:.4f}, {mean_high:.4f}] | {share:.4f} | [{share_low:.4f}, {share_high:.4f}] |".format(
                level=row["contribution_level"],
                n=int(row["n"]),
                mean=float(row["mean_prob_ai"]),
                mean_low=float(row["mean_prob_ai_ci_low"]),
                mean_high=float(row["mean_prob_ai_ci_high"]),
                share=float(row["pct_predicted_ai"]),
                share_low=float(row["pct_predicted_ai_ci_low"]),
                share_high=float(row["pct_predicted_ai_ci_high"]),
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- The intervals are tight because each contribution level has about 1.8k scored rows.",
            "- Rewrite-LLM remains near-saturated, while Improved-Human is much closer to the decision boundary.",
            "- These intervals quantify score uncertainty only; they do not turn mixed-contribution rows into misconduct labels.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap uncertainty intervals for mixed-contribution holdout scores."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--results-root", default="work/results")
    parser.add_argument("--run-suffix", default="gede_mixed_holdout_scores")
    parser.add_argument("--model", default="word_logreg")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/mixed_contribution_uncertainty.csv",
    )
    parser.add_argument("--out-md", default="outputs/mixed_contribution_uncertainty.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/mixed_contribution_uncertainty_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
