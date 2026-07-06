#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_DATASETS = [
    "work/data/processed/gede_clear_human_vs_generated.csv",
    "work/data/processed/gede_mixed_contribution_holdout.csv",
    "work/data/processed/hc3_all_flattened.csv",
    "work/data/processed/gede_hc3_combined.csv",
]

DEFAULT_RESULT_SUFFIXES = [
    "gede_clear_within_baseline",
    "gede_clear_within_seed7_wordlr_stability",
    "gede_clear_within_seed13_wordlr_stability",
    "gede_clear_within_seed99_wordlr_stability",
    "gede_domainshift_test_bawe_extended_abstention",
    "gede_domainshift_test_aae",
    "gede_domainshift_test_persuade",
    "gede_mixed_holdout_scores",
    "cross_train_gede_test_hc3",
    "cross_train_hc3_test_gede",
]

DEFAULT_OUTPUT_GLOBS = [
    "outputs/paper_artifacts/paper_artifacts_summary.md",
    "outputs/paper_artifacts/tables/*.csv",
    "outputs/paper_artifacts/tables/*.json",
    "outputs/paper_artifacts/figures/*.png",
    "outputs/claim_verification_report.json",
    "outputs/manuscript_preflight_report.json",
    "outputs/data_provenance_report.json",
    "outputs/experiment_integrity_report.json",
    "outputs/quality_gate_run_report.json",
    "outputs/release_package_audit.json",
    "outputs/submission_package_audit.json",
    "outputs/software_environment_report.json",
    "outputs/*.md",
    "outputs/*.tex",
    "outputs/*.bib",
    "outputs/submission_package.zip",
    "outputs/submission_package/package_manifest.json",
    "outputs/colab_distilbert_baseline.ipynb",
    "outputs/colab_dataset_manifest.json",
    "outputs/colab_package.zip",
    "outputs/colab_package/package_manifest.json",
    "outputs/colab_distilbert_baseline.py",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_path = root / args.out
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root.resolve()),
        "notes": [
            "Hashes are SHA-256 over local files.",
            "Smoke-test paths are excluded.",
            "CSV row counts exclude the header row.",
            "This manifest proves artifact traceability, not scientific correctness by itself.",
        ],
        "datasets": collect_paths(root, [Path(path) for path in DEFAULT_DATASETS]),
        "result_runs": collect_result_runs(root / args.results_root),
        "outputs": collect_output_files(root, DEFAULT_OUTPUT_GLOBS),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"manifest": str(out_path)}, indent=2))


def collect_paths(root: Path, paths: list[Path]) -> list[dict]:
    return [file_record(root / path, root) for path in paths if (root / path).exists()]


def collect_result_runs(results_root: Path) -> list[dict]:
    runs = []
    for suffix in DEFAULT_RESULT_SUFFIXES:
        matches = sorted(
            path
            for path in results_root.iterdir()
            if path.is_dir() and path.name.endswith(suffix) and "smoke" not in path.name
        )
        if not matches:
            continue
        run = matches[-1]
        files = []
        for pattern in [
            "metadata.json",
            "metrics.csv",
            "abstention.csv",
            "holdout_summary.csv",
            "predictions_*.csv",
            "holdout_scores_*.csv",
        ]:
            files.extend(sorted(run.glob(pattern)))
        runs.append(
            {
                "suffix": suffix,
                "run_dir": str(run),
                "files": [file_record(path, results_root.parent.parent) for path in files],
            }
        )
    return runs


def collect_output_files(root: Path, patterns: list[str]) -> list[dict]:
    files = []
    seen = set()
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file() and "smoke" not in str(path):
                resolved = path.resolve()
                if resolved not in seen:
                    files.append(file_record(path, root))
                    seen.add(resolved)
    return files


def file_record(path: Path, root: Path) -> dict:
    stat = path.stat()
    record = {
        "path": str(path.relative_to(root)),
        "bytes": int(stat.st_size),
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": sha256_file(path),
    }
    if path.suffix.lower() == ".csv":
        record["csv_rows"] = count_csv_rows(path)
    return record


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a local evidence manifest for paper artifacts and saved runs."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--results-root", default="work/results")
    parser.add_argument("--out", default="outputs/evidence_manifest.json")
    return parser.parse_args()


if __name__ == "__main__":
    main()
