#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class StepResult:
    name: str
    command: list[str]
    returncode: int | None
    status: str


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    report_path = root / args.out
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if args.distilbert_zip:
        zip_path = (root / args.distilbert_zip).resolve()
        if not zip_path.exists():
            raise FileNotFoundError(zip_path)
    else:
        zip_path = None

    commands = build_commands(args, zip_path)
    results: list[StepResult] = []
    started_at = datetime.now(timezone.utc).isoformat()

    for name, command in commands:
        print(f"\n==> {name}", flush=True)
        print(" ".join(command), flush=True)
        if args.dry_run:
            results.append(StepResult(name, command, None, "dry-run"))
            continue

        completed = subprocess.run(command, cwd=root, env=quality_env(root))
        status = "pass" if completed.returncode == 0 else "fail"
        results.append(StepResult(name, command, completed.returncode, status))
        write_report(report_path, started_at, results, args, zip_path)
        if completed.returncode != 0:
            raise SystemExit(f"Quality gate failed at step: {name}")

    write_report(report_path, started_at, results, args, zip_path)
    print(
        json.dumps(
            {
                "passed": all(result.status in {"pass", "dry-run"} for result in results),
                "report": str(report_path),
                "steps": len(results),
            },
            indent=2,
        )
    )


def build_commands(args: argparse.Namespace, zip_path: Path | None) -> list[tuple[str, list[str]]]:
    py = args.python
    commands: list[tuple[str, list[str]]] = [
        ("compile Python sources", [py, "-m", "compileall", "-q", "src", "scripts"]),
        ("build software environment report", [py, "scripts/build_environment_report.py"]),
    ]

    if zip_path is not None:
        import_command = [
            py,
            "scripts/import_transformer_results.py",
            "--zip",
            str(zip_path),
            "--outdir",
            "outputs/paper_artifacts",
        ]
        if args.force_import:
            import_command.append("--force")
        commands.append(("import DistilBERT Colab results", import_command))
        commands.append(("summarize DistilBERT Colab results", [py, "scripts/summarize_distilbert_colab.py"]))

    commands.extend(
        [
            ("regenerate paper tables and figures", [py, "scripts/make_paper_artifacts.py"]),
            ("summarize slice-level risks", [py, "scripts/summarize_slice_risks.py"]),
            ("summarize abstention operating points", [py, "scripts/summarize_operating_points.py"]),
            ("summarize trivial baselines", [py, "scripts/summarize_trivial_baselines.py"]),
            ("summarize base-rate sensitivity", [py, "scripts/summarize_base_rate_sensitivity.py"]),
            ("summarize confounder baselines", [py, "scripts/summarize_confounder_baselines.py"]),
            ("summarize mixed-contribution uncertainty", [py, "scripts/summarize_mixed_uncertainty.py"]),
            ("summarize seed stability", [py, "scripts/summarize_seed_stability.py"]),
            ("run shuffled-label negative control", [py, "scripts/summarize_negative_control.py"]),
            ("audit split leakage", [py, "scripts/audit_split_leakage.py"]),
            ("audit near-duplicate split leakage", [py, "scripts/audit_near_duplicate_leakage.py"]),
            (
                "summarize near-duplicate metric sensitivity",
                [py, "scripts/summarize_near_duplicate_sensitivity.py"],
            ),
            ("summarize lexical shift", [py, "scripts/summarize_lexical_shift.py"]),
            ("refresh Colab package", [py, "scripts/build_colab_package.py"]),
            ("verify reported claims", [py, "scripts/verify_reported_claims.py"]),
            ("audit manuscript preflight", [py, "scripts/audit_manuscript_preflight.py"]),
            ("refresh evidence manifest before audit", [py, "scripts/build_evidence_manifest.py"]),
            ("build data provenance report", [py, "scripts/build_data_provenance_report.py"]),
            ("audit submission package", [py, "scripts/audit_submission_package.py"]),
            ("build experiment integrity report", [py, "scripts/build_experiment_integrity_report.py"]),
            ("build Overleaf submission package", [py, "scripts/build_submission_package.py"]),
            ("audit release packages", [py, "scripts/audit_release_packages.py"]),
            ("refresh final evidence manifest", [py, "scripts/build_evidence_manifest.py"]),
        ]
    )
    return commands


def quality_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    local_src = str(root / "src")
    env["PYTHONPATH"] = local_src if not existing else f"{local_src}{os.pathsep}{existing}"
    env.setdefault("MPLCONFIGDIR", str(root / "work/.matplotlib"))
    return env


def write_report(
    path: Path,
    started_at: str,
    results: list[StepResult],
    args: argparse.Namespace,
    zip_path: Path | None,
) -> None:
    finished_at = datetime.now(timezone.utc).isoformat()
    report = {
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "passed": bool(results) and all(result.status in {"pass", "dry-run"} for result in results),
        "dry_run": args.dry_run,
        "distilbert_zip": str(zip_path) if zip_path else None,
        "distilbert_import_forced": bool(args.force_import),
        "steps": [result.__dict__ for result in results],
        "notes": [
            "This runner orchestrates reproducibility checks; it does not create or guess experiment metrics.",
            "Transformer metrics are imported only when --distilbert-zip is supplied.",
            "The manuscript still needs author/affiliation replacement and a venue-specific final PDF pass.",
        ],
    }
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the local paper quality gate in a reproducible order."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--distilbert-zip",
        help="Optional path to a real distilbert_outputs.zip returned from Colab.",
    )
    parser.add_argument(
        "--force-import",
        action="store_true",
        help="Allow the DistilBERT importer to replace a previous extracted output directory.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", default="outputs/quality_gate_run_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    main()
