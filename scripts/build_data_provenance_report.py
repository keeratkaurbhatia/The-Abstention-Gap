#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


DATASET_VALIDATIONS = [
    ("GEDE clear", "work/results/gede_clear_validation.json"),
    ("HC3", "work/results/hc3_validation.json"),
    ("GEDE+HC3 combined", "work/results/gede_hc3_combined_validation.json"),
]

PROCESSED_DATASETS = [
    ("GEDE clear", "work/data/processed/gede_clear_human_vs_generated.csv"),
    ("GEDE mixed holdout", "work/data/processed/gede_mixed_contribution_holdout.csv"),
    ("HC3 flattened", "work/data/processed/hc3_all_flattened.csv"),
    ("GEDE+HC3 combined", "work/data/processed/gede_hc3_combined.csv"),
]

SOURCE_DOCS = [
    {
        "name": "GEDE",
        "path": "work/external/gede/README.md",
        "required_phrases": [
            "CC BY-NC-SA 4.0",
            "NonCommercial",
            "Generative Essay Detection in Education",
        ],
        "source_url": "https://github.com/mireshghallah/gede",
        "license_note": "README states CC BY-NC-SA 4.0 / Attribution-NonCommercial-ShareAlike.",
    },
    {
        "name": "HC3",
        "path": "work/external/hc3/README.md",
        "required_phrases": [
            "CC-BY-SA",
            "If the source datasets used in this corpus has a specific license which is stricter",
            "HC3-English",
        ],
        "source_url": "https://github.com/Hello-SimpleAI/chatgpt-comparison-detection",
        "license_note": "README states CC-BY-SA unless a stricter source dataset license applies.",
    },
]


@dataclass
class Check:
    name: str
    status: str
    detail: str


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_md = root / args.out_md
    out_json = root / args.out_json

    checks: list[Check] = []
    source_rows = []
    for source in SOURCE_DOCS:
        row, source_checks = inspect_source_doc(root, source)
        source_rows.append(row)
        checks.extend(source_checks)

    validation_rows = []
    for dataset_name, rel_path in DATASET_VALIDATIONS:
        row, validation_checks = inspect_validation(root, dataset_name, rel_path)
        validation_rows.append(row)
        checks.extend(validation_checks)

    file_rows = []
    for dataset_name, rel_path in PROCESSED_DATASETS:
        row, file_checks = inspect_processed_file(root, dataset_name, rel_path)
        file_rows.append(row)
        checks.extend(file_checks)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": all(check.status == "pass" for check in checks),
        "failures": sum(check.status == "fail" for check in checks),
        "source_docs": source_rows,
        "validations": validation_rows,
        "processed_files": file_rows,
        "checks": [check.__dict__ for check in checks],
        "redistribution_policy": [
            "Raw GEDE, HC3, and combined processed text CSV files are not included in the submission package.",
            "Evidence tables and figures are derived metrics only.",
            "HC3 raw data is not redistributed because source licenses vary across splits.",
            "GEDE is treated as non-commercial/share-alike data according to the local source README.",
            "The Colab package excludes the combined CSV; the user uploads it separately when running the notebook.",
        ],
    }

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(report), encoding="utf-8")
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"report_md": str(out_md), "passed": report["passed"]}, indent=2))
    if not report["passed"]:
        failed = [check for check in checks if check.status == "fail"]
        names = ", ".join(check.name for check in failed[:8])
        raise SystemExit(f"Data provenance report failed: {names}")


def inspect_source_doc(root: Path, source: dict) -> tuple[dict, list[Check]]:
    path = root / source["path"]
    checks = []
    if not path.exists():
        return (
            {
                "name": source["name"],
                "path": source["path"],
                "source_url": source["source_url"],
                "status": "missing",
                "license_note": source["license_note"],
            },
            [Check(f"{source['name']} source doc", "fail", f"Missing {source['path']}")],
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    for phrase in source["required_phrases"]:
        checks.append(
            Check(
                f"{source['name']} source phrase",
                "pass" if phrase in text else "fail",
                phrase,
            )
        )
    return (
        {
            "name": source["name"],
            "path": source["path"],
            "source_url": source["source_url"],
            "status": "present",
            "license_note": source["license_note"],
        },
        checks,
    )


def inspect_validation(root: Path, dataset_name: str, rel_path: str) -> tuple[dict, list[Check]]:
    path = root / rel_path
    if not path.exists():
        return (
            {"dataset": dataset_name, "path": rel_path, "status": "missing"},
            [Check(f"{dataset_name} validation", "fail", f"Missing {rel_path}")],
        )
    report = json.loads(path.read_text(encoding="utf-8"))
    raw = report["raw"]
    clean = report["after_deduplication"]
    checks = [
        Check(
            f"{dataset_name} empty rows after dedup",
            "pass" if clean["empty_text_rows"] == 0 else "fail",
            str(clean["empty_text_rows"]),
        ),
        Check(
            f"{dataset_name} duplicate hashes after dedup",
            "pass" if clean["duplicate_text_hashes"] == 0 else "fail",
            str(clean["duplicate_text_hashes"]),
        ),
    ]
    return (
        {
            "dataset": dataset_name,
            "path": rel_path,
            "source_path": report["source_path"],
            "raw_rows": raw["rows"],
            "deduplicated_rows": clean["rows"],
            "labels_after_dedup": clean["labels"],
            "domains_after_dedup": clean["domains"],
        },
        checks,
    )


def inspect_processed_file(root: Path, dataset_name: str, rel_path: str) -> tuple[dict, list[Check]]:
    path = root / rel_path
    if not path.exists():
        return (
            {"dataset": dataset_name, "path": rel_path, "status": "missing"},
            [Check(f"{dataset_name} processed file", "fail", f"Missing {rel_path}")],
        )
    return (
        {
            "dataset": dataset_name,
            "path": rel_path,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "csv_rows": count_csv_rows(path),
        },
        [Check(f"{dataset_name} processed file", "pass", rel_path)],
    )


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


def render_markdown(report: dict) -> str:
    lines = [
        "# Data Provenance and Redistribution Report",
        "",
        f"Generated: {report['generated_at_utc']}",
        "",
        f"Status: {'PASS' if report['passed'] else 'FAIL'}",
        "",
        "## Source Documents",
        "",
        "| Source | Local source doc | License / use note |",
        "| --- | --- | --- |",
    ]
    for row in report["source_docs"]:
        lines.append(f"| {row['name']} | `{row['path']}` | {row['license_note']} |")

    lines.extend(
        [
            "",
            "## Validation Summary",
            "",
            "| Dataset | Raw rows | Deduplicated rows | Source path |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for row in report["validations"]:
        lines.append(
            f"| {row['dataset']} | {row['raw_rows']} | {row['deduplicated_rows']} | `{row['source_path']}` |"
        )

    lines.extend(
        [
            "",
            "## Processed File Hashes",
            "",
            "| Dataset file | Rows | Bytes | SHA-256 |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for row in report["processed_files"]:
        lines.append(f"| `{row['path']}` | {row['csv_rows']} | {row['bytes']} | `{row['sha256']}` |")

    lines.extend(["", "## Redistribution Policy", ""])
    for item in report["redistribution_policy"]:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## Checks",
            "",
            f"{len(report['checks']) - report['failures']} checks passed; {report['failures']} failed.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build data provenance and redistribution report.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out-md", default="outputs/data_provenance_report.md")
    parser.add_argument("--out-json", default="outputs/data_provenance_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    main()
