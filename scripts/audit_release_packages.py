#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


PACKAGE_SPECS = [
    {
        "name": "submission_package",
        "zip_path": "outputs/submission_package.zip",
        "allow_csv": True,
        "allowed_csv_prefix": "evidence/tables/",
    },
    {
        "name": "colab_package",
        "zip_path": "outputs/colab_package.zip",
        "allow_csv": False,
        "allowed_csv_prefix": "",
    },
]

DISALLOWED_PATH_PARTS = [
    "work/data/",
    "work/external/",
    "database.db",
    "gede_hc3_combined.csv",
    "gede_clear_human_vs_generated.csv",
    "gede_mixed_contribution_holdout.csv",
    "hc3_all_flattened.csv",
    "holdout_scores_",
    "predictions_no_text.csv",
    "distilbert_outputs",
]

DISALLOWED_EXTENSIONS = {".db", ".sqlite", ".parquet", ".pq"}

RAW_TEXT_HEADERS = {
    "text",
    "prompt",
    "answer",
    "question",
    "human_answer",
    "chatgpt_answer",
    "response",
    "raw_text",
}


@dataclass
class AuditItem:
    package: str
    name: str
    status: str
    detail: str


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_path = root / args.out

    items: list[AuditItem] = []
    package_rows = []
    for spec in PACKAGE_SPECS:
        rows, spec_items = audit_package(root, spec)
        package_rows.append(rows)
        items.extend(spec_items)

    failures = [item for item in items if item.status == "fail"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not failures,
        "failures": len(failures),
        "packages": package_rows,
        "items": [item.__dict__ for item in items],
        "notes": [
            "Submission package may contain derived CSV evidence tables only.",
            "Derived CSV evidence tables must not contain raw text-like columns.",
            "Colab package must not include the combined dataset CSV; upload it separately.",
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"report": str(out_path), "passed": report["passed"]}, indent=2))
    if failures:
        names = ", ".join(f"{item.package}:{item.name}" for item in failures[:8])
        raise SystemExit(f"Release package audit failed: {names}")


def audit_package(root: Path, spec: dict) -> tuple[dict, list[AuditItem]]:
    path = root / spec["zip_path"]
    items = []
    if not path.exists():
        return (
            {"name": spec["name"], "zip_path": spec["zip_path"], "status": "missing"},
            [AuditItem(spec["name"], "zip exists", "fail", f"Missing {spec['zip_path']}")],
        )

    with zipfile.ZipFile(path) as archive:
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
        csv_names = [name for name in names if name.lower().endswith(".csv")]

        for name in names:
            lower = name.lower()
            disallowed_parts = [part for part in DISALLOWED_PATH_PARTS if part in lower]
            if disallowed_parts:
                items.append(
                    AuditItem(
                        spec["name"],
                        "disallowed path",
                        "fail",
                        f"{name} matched {disallowed_parts}",
                    )
                )
            suffix = Path(name).suffix.lower()
            if suffix in DISALLOWED_EXTENSIONS:
                items.append(
                    AuditItem(spec["name"], "disallowed extension", "fail", name)
                )

        if not spec["allow_csv"] and csv_names:
            items.append(
                AuditItem(spec["name"], "csv exclusion", "fail", f"CSV files found: {csv_names}")
            )
        elif spec["allow_csv"]:
            bad_csv_paths = [
                name for name in csv_names if not name.startswith(spec["allowed_csv_prefix"])
            ]
            if bad_csv_paths:
                items.append(
                    AuditItem(
                        spec["name"],
                        "csv location",
                        "fail",
                        f"CSV files outside allowed evidence table path: {bad_csv_paths}",
                    )
                )
            for name in csv_names:
                header = read_csv_header(archive, name)
                raw_columns = sorted(set(header).intersection(RAW_TEXT_HEADERS))
                if raw_columns:
                    items.append(
                        AuditItem(
                            spec["name"],
                            "raw text header",
                            "fail",
                            f"{name} contains {raw_columns}",
                        )
                    )

    if not any(item.package == spec["name"] and item.status == "fail" for item in items):
        items.append(AuditItem(spec["name"], "raw data exclusion", "pass", "No raw data files or raw text columns found"))

    return (
        {
            "name": spec["name"],
            "zip_path": spec["zip_path"],
            "files": len(names),
            "csv_files": len(csv_names),
            "bytes": path.stat().st_size,
        },
        items,
    )


def read_csv_header(archive: zipfile.ZipFile, name: str) -> list[str]:
    with archive.open(name) as handle:
        sample = handle.read(4096).decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(sample))
    try:
        return [column.strip() for column in next(reader)]
    except StopIteration:
        return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit release zips for accidental raw-data leakage.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="outputs/release_package_audit.json")
    return parser.parse_args()


if __name__ == "__main__":
    main()
