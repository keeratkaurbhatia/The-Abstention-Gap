#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from aigendetect.data import (
    deduplicate_texts,
    load_text_dataset,
    make_domain_shift_splits,
    make_random_splits,
    stratified_sample,
    text_hash,
)


RUN_SPECS = [
    ("Within-GEDE", "gede_clear_within_baseline"),
    ("Within-GEDE seed 7", "gede_clear_within_seed7_wordlr_stability"),
    ("Within-GEDE seed 13", "gede_clear_within_seed13_wordlr_stability"),
    ("Within-GEDE seed 99", "gede_clear_within_seed99_wordlr_stability"),
    ("Held-out BAWE", "gede_domainshift_test_bawe_extended_abstention"),
    ("Held-out argument-annotated-essays", "gede_domainshift_test_aae"),
    ("Held-out persuade", "gede_domainshift_test_persuade"),
    ("GEDE -> HC3", "cross_train_gede_test_hc3"),
    ("HC3 -> GEDE", "cross_train_hc3_test_gede"),
]

MIXED_SUFFIX = "gede_mixed_holdout_scores"


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    results_root = root / args.results_root
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    rows = []
    checks = []
    for setting, suffix in RUN_SPECS:
        run_dir = find_latest_run(results_root, suffix)
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        splits = reconstruct_standard_splits(root, metadata)
        rows.extend(overlap_rows(setting, run_dir, splits, ["train", "validation", "test"]))
        checks.extend(split_report_checks(setting, metadata, splits))

    mixed_run = find_latest_run(results_root, MIXED_SUFFIX)
    mixed_metadata = json.loads((mixed_run / "metadata.json").read_text(encoding="utf-8"))
    mixed_splits = reconstruct_mixed_splits(root, mixed_metadata)
    rows.extend(
        overlap_rows(
            "Mixed holdout",
            mixed_run,
            mixed_splits,
            ["train", "validation", "test", "holdout"],
        )
    )
    checks.extend(split_report_checks("Mixed holdout", mixed_metadata, mixed_splits))

    table = pd.DataFrame(rows)
    max_overlap = int(table["overlap_count"].max()) if not table.empty else 0
    passed = max_overlap == 0 and all(check["passed"] for check in checks)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "max_overlap_count": max_overlap,
        "comparisons": int(len(table)),
        "runs_checked": len(RUN_SPECS) + 1,
        "csv": args.out_csv,
        "markdown": args.out_md,
        "checks": checks,
        "notes": [
            "This audit reconstructs saved splits from metadata and source files.",
            "Overlap is computed on normalized SHA-256 text hashes, not raw text.",
            "A zero overlap count means no exact normalized text appears in both compared partitions.",
        ],
    }

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_md.write_text(render_markdown(table, summary), encoding="utf-8")
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps({"report_md": str(out_md), "passed": passed}, indent=2))
    if not passed:
        raise SystemExit("Split leakage audit failed")


def reconstruct_standard_splits(root: Path, metadata: dict) -> dict[str, pd.DataFrame]:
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


def reconstruct_mixed_splits(root: Path, metadata: dict) -> dict[str, pd.DataFrame]:
    clear = load_text_dataset(
        root / metadata["train_data"],
        text_col="text",
        label_col="label",
        domain_col="domain",
        dataset_name="GEDE-clear",
    )
    clean, _ = deduplicate_texts(clear)
    bundle = make_random_splits(
        clean,
        test_size=0.20,
        validation_size=0.15,
        seed=metadata["seed"],
    )

    holdout_raw = pd.read_csv(root / metadata["holdout_data"])
    holdout = pd.DataFrame(
        {
            "text": holdout_raw["text"].fillna("").astype(str),
        }
    )
    holdout = holdout[holdout["text"].str.strip().astype(bool)].copy()
    holdout["text_hash"] = holdout["text"].map(text_hash)

    return {
        "train": bundle.train,
        "validation": bundle.validation,
        "test": bundle.test,
        "holdout": holdout,
    }


def overlap_rows(
    setting: str,
    run_dir: Path,
    splits: dict[str, pd.DataFrame],
    names: list[str],
) -> list[dict]:
    rows = []
    for idx, left_name in enumerate(names):
        for right_name in names[idx + 1 :]:
            left_hashes = set(splits[left_name]["text_hash"])
            right_hashes = set(splits[right_name]["text_hash"])
            rows.append(
                {
                    "setting": setting,
                    "run_dir": str(run_dir),
                    "left_partition": left_name,
                    "right_partition": right_name,
                    "left_rows": int(len(splits[left_name])),
                    "right_rows": int(len(splits[right_name])),
                    "overlap_count": int(len(left_hashes.intersection(right_hashes))),
                }
            )
    return rows


def split_report_checks(setting: str, metadata: dict, splits: dict[str, pd.DataFrame]) -> list[dict]:
    split = metadata["split_report"]
    checks = []
    for name in ["train", "validation", "test"]:
        expected = int(split[f"{name}_rows"])
        observed = int(len(splits[name]))
        checks.append(
            {
                "setting": setting,
                "check": f"{name}_row_count",
                "expected": expected,
                "observed": observed,
                "passed": expected == observed,
            }
        )
    if "holdout" in splits:
        expected = int(metadata["holdout_rows"])
        observed = int(len(splits["holdout"]))
        checks.append(
            {
                "setting": setting,
                "check": "holdout_row_count",
                "expected": expected,
                "observed": observed,
                "passed": expected == observed,
            }
        )
    return checks


def find_latest_run(results_root: Path, suffix: str) -> Path:
    matches = sorted(
        path
        for path in results_root.iterdir()
        if path.is_dir() and path.name.endswith(suffix) and "smoke" not in path.name
    )
    if not matches:
        raise FileNotFoundError(f"No result run ending with {suffix!r} under {results_root}")
    return matches[-1]


def render_markdown(table: pd.DataFrame, summary: dict) -> str:
    lines = [
        "# Split Leakage Audit",
        "",
        "This audit reconstructs saved splits from metadata and source CSV files,",
        "then compares normalized SHA-256 text hashes across partitions.",
        "",
        f"- Runs checked: {summary['runs_checked']}",
        f"- Partition comparisons: {summary['comparisons']}",
        f"- Maximum exact-text overlap count: {summary['max_overlap_count']}",
        f"- Passed: {summary['passed']}",
        "",
        "| Setting | Left | Right | Left rows | Right rows | Overlap |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| {setting} | {left} | {right} | {left_rows} | {right_rows} | {overlap} |".format(
                setting=row["setting"],
                left=row["left_partition"],
                right=row["right_partition"],
                left_rows=int(row["left_rows"]),
                right_rows=int(row["right_rows"]),
                overlap=int(row["overlap_count"]),
            )
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit exact-text leakage across saved splits.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--results-root", default="work/results")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/split_leakage_audit.csv",
    )
    parser.add_argument("--out-md", default="outputs/split_leakage_audit.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/split_leakage_audit.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
