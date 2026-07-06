#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


VALIDATION_FILES = {
    "GEDE clear": "work/results/gede_clear_validation.json",
    "HC3": "work/results/hc3_validation.json",
    "GEDE+HC3 combined": "work/results/gede_hc3_combined_validation.json",
}

RUN_SUFFIXES = {
    "Within-GEDE": "gede_clear_within_baseline",
    "Within-GEDE seed 7": "gede_clear_within_seed7_wordlr_stability",
    "Within-GEDE seed 13": "gede_clear_within_seed13_wordlr_stability",
    "Within-GEDE seed 99": "gede_clear_within_seed99_wordlr_stability",
    "Held-out BAWE": "gede_domainshift_test_bawe_extended_abstention",
    "Held-out argument-annotated-essays": "gede_domainshift_test_aae",
    "Held-out persuade": "gede_domainshift_test_persuade",
    "GEDE -> HC3": "cross_train_gede_test_hc3",
    "HC3 -> GEDE": "cross_train_hc3_test_gede",
}

MIXED_SUFFIX = "gede_mixed_holdout_scores"


@dataclass
class Check:
    category: str
    name: str
    status: str
    detail: str


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_md = root / args.out_md
    out_json = root / args.out_json

    checks: list[Check] = []
    dataset_rows = []
    run_rows = []

    for dataset_name, rel_path in VALIDATION_FILES.items():
        rows, new_checks = inspect_validation(root, dataset_name, rel_path)
        dataset_rows.append(rows)
        checks.extend(new_checks)

    for run_name, suffix in RUN_SUFFIXES.items():
        rows, new_checks = inspect_run(root, run_name, suffix)
        run_rows.append(rows)
        checks.extend(new_checks)

    mixed_row, mixed_checks = inspect_mixed_holdout(root)
    run_rows.append(mixed_row)
    checks.extend(mixed_checks)
    checks.extend(inspect_claim_and_audit_reports(root))

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": all(check.status == "pass" for check in checks),
        "failures": sum(check.status == "fail" for check in checks),
        "datasets": dataset_rows,
        "runs": run_rows,
        "checks": [check.__dict__ for check in checks],
        "notes": [
            "This report is generated from validation reports, run metadata, metrics, and prediction files.",
            "It checks traceability and consistency; it does not prove that the topic is novel.",
            "Smoke-test outputs are not included.",
        ],
    }

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(report), encoding="utf-8")
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps({"report_md": str(out_md), "passed": report["passed"]}, indent=2))
    if not report["passed"]:
        failed = [check for check in checks if check.status == "fail"]
        names = ", ".join(f"{check.category}:{check.name}" for check in failed[:8])
        raise SystemExit(f"Experiment integrity report failed: {names}")


def inspect_validation(root: Path, dataset_name: str, rel_path: str) -> tuple[dict, list[Check]]:
    path = root / rel_path
    if not path.exists():
        return (
            {"dataset": dataset_name, "validation_path": rel_path, "status": "missing"},
            [Check("dataset validation", dataset_name, "fail", f"Missing {rel_path}")],
        )

    report = json.loads(path.read_text(encoding="utf-8"))
    raw = report["raw"]
    clean = report["after_deduplication"]
    dedupe = report["deduplication"]
    checks = [
        Check(
            "dataset validation",
            f"{dataset_name} empty text",
            "pass" if clean["empty_text_rows"] == 0 else "fail",
            f"after dedup empty_text_rows={clean['empty_text_rows']}",
        ),
        Check(
            "dataset validation",
            f"{dataset_name} duplicate text",
            "pass" if clean["duplicate_text_hashes"] == 0 else "fail",
            f"after dedup duplicate_text_hashes={clean['duplicate_text_hashes']}",
        ),
        Check(
            "dataset validation",
            f"{dataset_name} conflicting duplicate labels",
            "pass" if dedupe["conflicting_text_hashes_removed"] == 0 else "fail",
            f"conflicting_text_hashes_removed={dedupe['conflicting_text_hashes_removed']}",
        ),
        Check(
            "dataset validation",
            f"{dataset_name} dedupe row accounting",
            "pass" if raw["rows"] - clean["rows"] == dedupe["rows_removed_total"] else "fail",
            f"raw={raw['rows']} clean={clean['rows']} removed={dedupe['rows_removed_total']}",
        ),
    ]
    row = {
        "dataset": dataset_name,
        "source_path": report["source_path"],
        "raw_rows": raw["rows"],
        "deduplicated_rows": clean["rows"],
        "rows_removed": dedupe["rows_removed_total"],
        "empty_text_rows_after_dedup": clean["empty_text_rows"],
        "duplicate_hashes_after_dedup": clean["duplicate_text_hashes"],
        "labels_after_dedup": clean["labels"],
        "domains_after_dedup": clean["domains"],
    }
    return row, checks


def inspect_run(root: Path, run_name: str, suffix: str) -> tuple[dict, list[Check]]:
    run_dir = find_latest_run(root / "work/results", suffix)
    metadata_path = run_dir / "metadata.json"
    metrics_path = run_dir / "metrics.csv"
    checks: list[Check] = []
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    split = metadata["split_report"]
    dedup_rows = metadata["deduplicated_dataset_report"]["rows"]
    split_rows = split["train_rows"] + split["validation_rows"] + split["test_rows"]

    checks.append(
        Check(
            "run metadata",
            f"{run_name} split rows",
            "pass" if split_rows == dedup_rows else "fail",
            f"train+validation+test={split_rows}, deduplicated_rows={dedup_rows}",
        )
    )
    checks.append(
        Check(
            "run metadata",
            f"{run_name} source exists",
            "pass" if (root / metadata["source_path"]).exists() else "fail",
            metadata["source_path"],
        )
    )

    if metadata["task"] == "domain-shift":
        train_domains = set(split["train_domains"].keys())
        test_domains = set(split["test_domains"].keys())
        overlap = sorted(train_domains.intersection(test_domains))
        checks.append(
            Check(
                "run metadata",
                f"{run_name} train/test domain separation",
                "pass" if not overlap else "fail",
                f"overlap={overlap}",
            )
        )

    metrics = pd.read_csv(metrics_path)
    bad_metric_rows = metrics[metrics["n"].astype(int) != int(split["test_rows"])]
    checks.append(
        Check(
            "metrics",
            f"{run_name} metrics n",
            "pass" if bad_metric_rows.empty else "fail",
            f"metric rows={len(metrics)}, expected n={split['test_rows']}",
        )
    )

    for model in metadata["models"]:
        pred_path = run_dir / f"predictions_{model}.csv"
        if not pred_path.exists():
            checks.append(Check("predictions", f"{run_name} {model}", "fail", "missing"))
            continue
        predictions = pd.read_csv(pred_path, usecols=["row_id", "domain", "label"])
        row_count_ok = len(predictions) == int(split["test_rows"])
        unique_ok = predictions["row_id"].nunique() == len(predictions)
        label_ok = set(predictions["label"].unique()).issubset({0, 1})
        checks.append(
            Check(
                "predictions",
                f"{run_name} {model} row count",
                "pass" if row_count_ok else "fail",
                f"prediction_rows={len(predictions)}, test_rows={split['test_rows']}",
            )
        )
        checks.append(
            Check(
                "predictions",
                f"{run_name} {model} unique row ids",
                "pass" if unique_ok else "fail",
                f"unique_row_ids={predictions['row_id'].nunique()}, rows={len(predictions)}",
            )
        )
        checks.append(
            Check(
                "predictions",
                f"{run_name} {model} binary labels",
                "pass" if label_ok else "fail",
                f"labels={sorted(predictions['label'].unique())}",
            )
        )

    row = {
        "setting": run_name,
        "run_dir": str(run_dir),
        "task": metadata["task"],
        "seed": metadata["seed"],
        "calibration": metadata["calibration"],
        "models": metadata["models"],
        "deduplicated_rows": dedup_rows,
        "train_rows": split["train_rows"],
        "validation_rows": split["validation_rows"],
        "test_rows": split["test_rows"],
        "source_path": metadata["source_path"],
    }
    return row, checks


def inspect_mixed_holdout(root: Path) -> tuple[dict, list[Check]]:
    run_dir = find_latest_run(root / "work/results", MIXED_SUFFIX)
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    checks = []
    holdout_path = root / metadata["holdout_data"]
    checks.append(
        Check(
            "mixed holdout",
            "holdout data exists",
            "pass" if holdout_path.exists() else "fail",
            metadata["holdout_data"],
        )
    )
    if holdout_path.exists():
        holdout_rows = len(pd.read_csv(holdout_path, usecols=["text"]))
    else:
        holdout_rows = -1
    checks.append(
        Check(
            "mixed holdout",
            "holdout row count",
            "pass" if holdout_rows == metadata["holdout_rows"] else "fail",
            f"metadata={metadata['holdout_rows']}, csv={holdout_rows}",
        )
    )
    for model in metadata["models"]:
        score_path = run_dir / f"holdout_scores_{model}.csv"
        if not score_path.exists():
            checks.append(Check("mixed holdout", f"{model} scores", "fail", "missing"))
            continue
        scores = pd.read_csv(score_path, usecols=["prob_calibrated", "predicted_ai_calibrated"])
        checks.append(
            Check(
                "mixed holdout",
                f"{model} score rows",
                "pass" if len(scores) == metadata["holdout_rows"] else "fail",
                f"score_rows={len(scores)}, holdout_rows={metadata['holdout_rows']}",
            )
        )
        in_range = scores["prob_calibrated"].between(0, 1).all()
        checks.append(
            Check(
                "mixed holdout",
                f"{model} probability range",
                "pass" if in_range else "fail",
                "prob_calibrated within [0, 1]",
            )
        )
    row = {
        "setting": "Mixed-contribution holdout",
        "run_dir": str(run_dir),
        "task": "scoring-only",
        "seed": metadata["seed"],
        "calibration": metadata["calibration"],
        "models": metadata["models"],
        "train_data": metadata["train_data"],
        "holdout_data": metadata["holdout_data"],
        "holdout_rows": metadata["holdout_rows"],
    }
    return row, checks


def inspect_claim_and_audit_reports(root: Path) -> list[Check]:
    checks = []
    for category, rel_path in [
        ("claim verification", "outputs/claim_verification_report.json"),
        ("submission audit", "outputs/submission_package_audit.json"),
    ]:
        path = root / rel_path
        if not path.exists():
            checks.append(Check(category, rel_path, "fail", "missing"))
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        checks.append(
            Check(
                category,
                rel_path,
                "pass" if report.get("passed") else "fail",
                f"passed={report.get('passed')}",
            )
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


def render_markdown(report: dict) -> str:
    lines = [
        "# Experiment Integrity Report",
        "",
        f"Generated: {report['generated_at_utc']}",
        "",
        f"Status: {'PASS' if report['passed'] else 'FAIL'}",
        "",
        "This report is generated from local validation reports, run metadata,",
        "metrics files, prediction files, and submission audit outputs. It is meant",
        "to make experimental hygiene visible for paper review.",
        "",
        "## Dataset Validation",
        "",
        "| Dataset | Raw rows | Deduplicated rows | Removed | Empty after dedup | Duplicates after dedup |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["datasets"]:
        lines.append(
            "| {dataset} | {raw_rows} | {deduplicated_rows} | {rows_removed} | "
            "{empty_text_rows_after_dedup} | {duplicate_hashes_after_dedup} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Experiment Runs",
            "",
            "| Setting | Task | Train | Validation | Test / Holdout | Calibration | Models |",
            "| --- | --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in report["runs"]:
        test_or_holdout = row.get("test_rows", row.get("holdout_rows", ""))
        lines.append(
            "| {setting} | {task} | {train_rows} | {validation_rows} | {test_or_holdout} | "
            "{calibration} | {models} |".format(
                setting=row["setting"],
                task=row["task"],
                train_rows=row.get("train_rows", ""),
                validation_rows=row.get("validation_rows", ""),
                test_or_holdout=test_or_holdout,
                calibration=row.get("calibration", ""),
                models=", ".join(row.get("models", [])),
            )
        )

    failures = [check for check in report["checks"] if check["status"] == "fail"]
    lines.extend(["", "## Checks", ""])
    if failures:
        lines.append("Failures:")
        lines.append("")
        for check in failures:
            lines.append(f"- {check['category']} / {check['name']}: {check['detail']}")
    else:
        lines.append(f"All {len(report['checks'])} checks passed.")

    lines.extend(
        [
            "",
            "## Integrity Boundaries",
            "",
            "- Transformer metrics are included only after a real Colab output zip is imported and validated.",
            "- It checks row-count consistency, duplicate cleanup, prediction file consistency, and passing claim/audit reports.",
            "- It does not claim deployment readiness or novelty beyond the measured evidence.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a reviewer-facing experiment integrity report.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out-md", default="outputs/experiment_integrity_report.md")
    parser.add_argument("--out-json", default="outputs/experiment_integrity_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    main()
