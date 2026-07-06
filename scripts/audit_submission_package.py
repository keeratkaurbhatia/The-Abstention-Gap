#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_OUTPUTS = [
    "outputs/manuscript_draft_ieee.tex",
    "outputs/references.bib",
    "outputs/claim_verification_report.json",
    "outputs/manuscript_preflight_report.md",
    "outputs/manuscript_preflight_report.json",
    "outputs/evidence_manifest.json",
    "outputs/software_environment_report.md",
    "outputs/software_environment_report.json",
    "outputs/data_provenance_report.md",
    "outputs/data_provenance_report.json",
    "outputs/paper_artifacts/paper_artifacts_summary.md",
    "outputs/paper_artifacts/tables/dataset_composition.csv",
    "outputs/paper_artifacts/tables/domain_label_composition.csv",
    "outputs/paper_artifacts/tables/runtime_summary.csv",
    "outputs/paper_artifacts/tables/bawe_model_comparison.csv",
    "outputs/paper_artifacts/tables/domain_shift_word_logreg_summary.csv",
    "outputs/paper_artifacts/tables/within_dataset_calibrated_metrics.csv",
    "outputs/paper_artifacts/tables/domain_shift_calibrated_metrics.csv",
    "outputs/paper_artifacts/tables/cross_dataset_calibrated_metrics.csv",
    "outputs/paper_artifacts/tables/calibration_summary.csv",
    "outputs/paper_artifacts/tables/calibration_effect.csv",
    "outputs/paper_artifacts/tables/bawe_word_logreg_abstention.csv",
    "outputs/paper_artifacts/tables/mixed_contribution_word_logreg_summary.csv",
    "outputs/paper_artifacts/tables/mixed_contribution_uncertainty.csv",
    "outputs/paper_artifacts/tables/mixed_contribution_uncertainty_metadata.json",
    "outputs/paper_artifacts/tables/slice_risk_summary.csv",
    "outputs/paper_artifacts/tables/abstention_operating_points.csv",
    "outputs/paper_artifacts/tables/trivial_baseline_comparison.csv",
    "outputs/paper_artifacts/tables/base_rate_sensitivity.csv",
    "outputs/paper_artifacts/tables/base_rate_sensitivity_metadata.json",
    "outputs/paper_artifacts/tables/distilbert_colab_metrics.csv",
    "outputs/paper_artifacts/tables/distilbert_colab_summary.csv",
    "outputs/paper_artifacts/tables/distilbert_colab_summary_metadata.json",
    "outputs/paper_artifacts/distilbert_import_manifest.json",
    "outputs/paper_artifacts/tables/confounder_baseline_comparison.csv",
    "outputs/paper_artifacts/tables/confounder_baseline_comparison_metadata.json",
    "outputs/paper_artifacts/tables/within_seed_stability.csv",
    "outputs/paper_artifacts/tables/within_seed_stability_summary.csv",
    "outputs/slice_risk_summary.md",
    "outputs/abstention_operating_points.md",
    "outputs/trivial_baseline_comparison.md",
    "outputs/base_rate_sensitivity.md",
    "outputs/distilbert_colab_summary.md",
    "outputs/confounder_baseline_audit.md",
    "outputs/faculty_reviewer_handoff_brief.md",
    "outputs/within_seed_stability.md",
    "outputs/negative_control_label_shuffle.md",
    "outputs/mixed_contribution_uncertainty.md",
    "outputs/paper_artifacts/tables/negative_control_label_shuffle.csv",
    "outputs/paper_artifacts/tables/negative_control_label_shuffle_metadata.json",
    "outputs/split_leakage_audit.md",
    "outputs/paper_artifacts/tables/split_leakage_audit.csv",
    "outputs/paper_artifacts/tables/split_leakage_audit.json",
    "outputs/near_duplicate_split_audit.md",
    "outputs/near_duplicate_metric_sensitivity.md",
    "outputs/lexical_shift_summary.md",
    "outputs/paper_artifacts/tables/near_duplicate_split_audit.csv",
    "outputs/paper_artifacts/tables/near_duplicate_split_audit.json",
    "outputs/paper_artifacts/tables/near_duplicate_split_top_pairs.csv",
    "outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.csv",
    "outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.json",
    "outputs/paper_artifacts/tables/lexical_shift_summary.csv",
    "outputs/paper_artifacts/tables/lexical_shift_summary_metadata.json",
    "outputs/paper_artifacts/figures/domain_shift_f1_fpr.png",
    "outputs/paper_artifacts/figures/cross_dataset_transfer_f1_fpr.png",
    "outputs/paper_artifacts/figures/bawe_abstention_tradeoff.png",
    "outputs/paper_artifacts/figures/mixed_contribution_ai_probability.png",
]

PLACEHOLDER_PATTERNS = [
    "Author One",
    "Author Two",
    "Faculty Author",
    "University Name",
    "author@example.com",
]

OVERCLAIM_PATTERNS = [
    r"\bstate[- ]of[- ]the[- ]art\b",
    r"\bbest detector\b",
    r"\bdeployment[- ]ready\b",
    r"\bready for deployment\b",
    r"\bguarantee(?:s|d)?\b",
]


@dataclass
class AuditItem:
    name: str
    status: str
    detail: str


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_path = root / args.out

    items: list[AuditItem] = []
    items.extend(check_required_outputs(root))
    tex_path = root / "outputs/manuscript_draft_ieee.tex"
    bib_path = root / "outputs/references.bib"
    if tex_path.exists() and bib_path.exists():
        tex = tex_path.read_text(encoding="utf-8")
        bib = bib_path.read_text(encoding="utf-8")
        items.extend(check_graphics(root, tex))
        items.extend(check_citations(tex, bib))
        items.extend(check_refs_and_labels(tex))
        items.extend(check_placeholders(tex))
        items.extend(check_overclaims(tex))
        items.extend(check_limitations_and_ethics(tex))
        items.extend(check_pending_transformer_claims(root, tex))
    items.extend(check_claim_report(root))
    items.extend(check_manifest(root))
    items.extend(check_latex_compiler())

    failed = [item for item in items if item.status == "fail"]
    warnings = [item for item in items if item.status == "warn"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not failed,
        "failures": len(failed),
        "warnings": len(warnings),
        "items": [item.__dict__ for item in items],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"report": str(out_path), "passed": report["passed"]}, indent=2))
    if failed:
        names = ", ".join(item.name for item in failed[:8])
        raise SystemExit(f"Submission package audit failed: {names}")


def check_required_outputs(root: Path) -> list[AuditItem]:
    items = []
    for rel_path in REQUIRED_OUTPUTS:
        path = root / rel_path
        if not path.exists():
            items.append(AuditItem("required output", "fail", f"Missing {rel_path}"))
        elif path.is_file() and path.stat().st_size == 0:
            items.append(AuditItem("required output", "fail", f"Empty {rel_path}"))
        else:
            items.append(AuditItem("required output", "pass", f"Found {rel_path}"))
    return items


def check_graphics(root: Path, tex: str) -> list[AuditItem]:
    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    if not graphics:
        return [AuditItem("figure references", "fail", "No includegraphics commands found")]

    items = []
    for graphic in graphics:
        path = root / "outputs" / graphic
        if path.exists() and path.stat().st_size > 0:
            items.append(AuditItem("figure references", "pass", f"Found {graphic}"))
        else:
            items.append(AuditItem("figure references", "fail", f"Missing or empty {graphic}"))
    return items


def check_citations(tex: str, bib: str) -> list[AuditItem]:
    citation_keys = set()
    for raw in re.findall(r"\\cite\w*\{([^}]+)\}", tex):
        citation_keys.update(key.strip() for key in raw.split(",") if key.strip())
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)", bib))

    items = []
    missing = sorted(citation_keys - bib_keys)
    unused = sorted(bib_keys - citation_keys)
    if missing:
        items.append(AuditItem("citation keys", "fail", f"Missing BibTeX keys: {missing}"))
    else:
        items.append(AuditItem("citation keys", "pass", f"All {len(citation_keys)} cited keys exist"))
    if unused:
        items.append(AuditItem("unused bibliography", "warn", f"Uncited BibTeX keys: {unused}"))
    else:
        items.append(AuditItem("unused bibliography", "pass", "No uncited BibTeX entries"))
    return items


def check_refs_and_labels(tex: str) -> list[AuditItem]:
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    missing = sorted(refs - labels)
    if missing:
        return [AuditItem("latex refs", "fail", f"Missing labels for refs: {missing}")]
    return [AuditItem("latex refs", "pass", f"All {len(refs)} refs have labels")]


def check_placeholders(tex: str) -> list[AuditItem]:
    found = [pattern for pattern in PLACEHOLDER_PATTERNS if pattern in tex]
    if found:
        return [
            AuditItem(
                "author placeholders",
                "warn",
                "Replace before submission: " + ", ".join(found),
            )
        ]
    return [AuditItem("author placeholders", "pass", "No author placeholders found")]


def check_overclaims(tex: str) -> list[AuditItem]:
    items = []
    for pattern in OVERCLAIM_PATTERNS:
        matches = re.findall(pattern, tex, flags=re.IGNORECASE)
        if matches:
            items.append(
                AuditItem("overclaim scan", "warn", f"Review phrase matching {pattern!r}")
            )
    if not items:
        items.append(AuditItem("overclaim scan", "pass", "No obvious overclaim phrases found"))
    return items


def check_limitations_and_ethics(tex: str) -> list[AuditItem]:
    lower = re.sub(r"\s+", " ", tex.lower())
    required_phrases = {
        "limitations section": "\\section{limitations and ethics}",
        "no deployment readiness claim": "does not claim deployment readiness",
        "not Indian institutional data": "not submissions collected from an indian institution",
        "raw data redistribution limit": "raw data should not be redistributed",
        "not proof of misconduct": "standalone proof of misconduct",
        "student due process": "student due process",
    }
    missing = [
        label
        for label, pattern in required_phrases.items()
        if pattern not in lower
    ]
    if missing:
        return [
            AuditItem(
                "limitations and ethics",
                "fail",
                "Missing cautionary element(s): " + ", ".join(missing),
            )
        ]
    return [
        AuditItem(
            "limitations and ethics",
            "pass",
            "Found required deployment, data-use, misconduct, and due-process cautions",
        )
    ]


def check_pending_transformer_claims(root: Path, tex: str) -> list[AuditItem]:
    lower = tex.lower()
    distilbert_summary = root / "outputs/paper_artifacts/tables/distilbert_colab_summary.csv"
    if (
        "distilbert" in lower
        and re.search(r"distilbert[^.\n]*(?:f1|roc|accuracy|auc)", lower)
        and not distilbert_summary.exists()
    ):
        return [
            AuditItem(
                "transformer claims",
                "fail",
                "Draft appears to report DistilBERT metrics before imported evidence exists",
            )
        ]
    if (
        "distilbert" in lower
        and re.search(r"distilbert[^.\n]*(?:f1|roc|accuracy|auc)", lower)
        and distilbert_summary.exists()
    ):
        return [
            AuditItem(
                "transformer claims",
                "pass",
                "DistilBERT metrics are backed by imported Colab summary evidence",
            )
        ]
    if "roberta" in lower and re.search(r"roberta[^.\n]*(?:f1|roc|accuracy|auc)", lower):
        return [
            AuditItem(
                "transformer claims",
                "fail",
                "Draft appears to report RoBERTa metrics before imported evidence exists",
            )
        ]
    return [AuditItem("transformer claims", "pass", "No unsupported transformer metrics found")]


def check_claim_report(root: Path) -> list[AuditItem]:
    path = root / "outputs/claim_verification_report.json"
    if not path.exists():
        return [AuditItem("claim verification", "fail", "Missing claim verification report")]
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("passed"):
        return [AuditItem("claim verification", "fail", "Claim verification report is not passing")]
    checked = set(report.get("checked_docs", []))
    if "outputs/manuscript_draft_ieee.tex" not in checked:
        return [
            AuditItem(
                "claim verification",
                "fail",
                "Claim verifier did not check outputs/manuscript_draft_ieee.tex",
            )
        ]
    return [AuditItem("claim verification", "pass", "Claim verification passed for draft")]


def check_manifest(root: Path) -> list[AuditItem]:
    path = root / "outputs/evidence_manifest.json"
    if not path.exists():
        return [AuditItem("evidence manifest", "fail", "Missing evidence manifest")]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    output_paths = {record.get("path") for record in manifest.get("outputs", [])}
    required = {
        "outputs/manuscript_draft_ieee.tex",
        "outputs/references.bib",
        "outputs/claim_verification_report.json",
        "outputs/manuscript_preflight_report.md",
        "outputs/manuscript_preflight_report.json",
    }
    missing = sorted(required - output_paths)
    if missing:
        return [AuditItem("evidence manifest", "fail", f"Manifest missing outputs: {missing}")]
    return [AuditItem("evidence manifest", "pass", "Manifest includes draft, references, and claim report")]


def check_latex_compiler() -> list[AuditItem]:
    if shutil.which("pdflatex"):
        return [AuditItem("latex compiler", "pass", "pdflatex is available")]
    return [
        AuditItem(
            "latex compiler",
            "warn",
            "pdflatex is not available locally; render the PDF in Overleaf/TeX Live",
        )
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit paper submission package consistency.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="outputs/submission_package_audit.json")
    return parser.parse_args()


if __name__ == "__main__":
    main()
