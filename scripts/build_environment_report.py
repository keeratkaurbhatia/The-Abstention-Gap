#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


CORE_PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "seaborn",
    "pyyaml",
    "joblib",
    "requests",
]

CLI_TOOLS = [
    ("python", [sys.executable, "--version"]),
    ("pdflatex", ["pdflatex", "--version"]),
    ("git", ["git", "--version"]),
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_md = root / args.out_md
    out_json = root / args.out_json
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    report = build_report(root)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"report_md": str(out_md), "report_json": str(out_json)}, indent=2))


def build_report(root: Path) -> dict:
    requirements_path = root / "requirements.txt"
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "executable_name": Path(sys.executable).name,
            "version": sys.version.split()[0],
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "packages": package_versions(CORE_PACKAGES),
        "cli_tools": cli_tool_versions(CLI_TOOLS),
        "requirements": file_record(requirements_path, root),
        "notes": [
            "This report records the local software environment used for the classical baseline pipeline.",
            "Transformer baselines run separately in Colab and write their own Colab run manifest.",
            "Missing pdflatex is expected locally; final PDF rendering is done in Overleaf or a TeX Live environment.",
        ],
    }


def package_versions(names: list[str]) -> list[dict]:
    rows = []
    for name in names:
        try:
            rows.append({"name": name, "version": metadata.version(name), "status": "installed"})
        except metadata.PackageNotFoundError:
            rows.append({"name": name, "version": None, "status": "missing"})
    return rows


def cli_tool_versions(specs: list[tuple[str, list[str]]]) -> list[dict]:
    rows = []
    for name, command in specs:
        executable = shutil.which(command[0]) if command[0] != sys.executable else sys.executable
        if not executable:
            rows.append({"name": name, "available": False, "version": None})
            continue
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            output = (completed.stdout or completed.stderr).strip().splitlines()
            rows.append(
                {
                    "name": name,
                    "available": completed.returncode == 0,
                    "version": output[0] if output else None,
                }
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            rows.append({"name": name, "available": False, "version": None, "error": str(exc)})
    return rows


def file_record(path: Path, root: Path) -> dict:
    if not path.exists():
        return {"path": str(path.relative_to(root)), "status": "missing"}
    return {
        "path": str(path.relative_to(root)),
        "status": "present",
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_markdown(report: dict) -> str:
    lines = [
        "# Software Environment Report",
        "",
        f"Generated: {report['generated_at_utc']}",
        "",
        "## Python",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Version | {report['python']['version']} |",
        f"| Implementation | {report['python']['implementation']} |",
        f"| Executable name | {report['python']['executable_name']} |",
        "",
        "## Platform",
        "",
        "| Field | Value |",
        "| --- | --- |",
    ]
    for key, value in report["platform"].items():
        lines.append(f"| {key} | {value or 'unknown'} |")

    lines.extend(
        [
            "",
            "## Core Python Packages",
            "",
            "| Package | Version | Status |",
            "| --- | --- | --- |",
        ]
    )
    for row in report["packages"]:
        lines.append(f"| {row['name']} | {row['version'] or 'n/a'} | {row['status']} |")

    lines.extend(
        [
            "",
            "## CLI Tools",
            "",
            "| Tool | Available | Version summary |",
            "| --- | --- | --- |",
        ]
    )
    for row in report["cli_tools"]:
        lines.append(
            f"| {row['name']} | {str(row['available']).lower()} | {row.get('version') or 'n/a'} |"
        )

    req = report["requirements"]
    lines.extend(
        [
            "",
            "## Requirements File",
            "",
            f"- Path: `{req['path']}`",
            f"- Status: {req['status']}",
        ]
    )
    if req["status"] == "present":
        lines.extend(
            [
                f"- Bytes: {req['bytes']}",
                f"- SHA-256: `{req['sha256']}`",
            ]
        )

    lines.extend(["", "## Notes", ""])
    for note in report["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a local software environment report.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out-md", default="outputs/software_environment_report.md")
    parser.add_argument("--out-json", default="outputs/software_environment_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    main()
