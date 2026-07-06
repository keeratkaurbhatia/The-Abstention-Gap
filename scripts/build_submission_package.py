#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


MANUSCRIPT_FILES = {
    "outputs/manuscript_draft_ieee.tex": "main.tex",
    "outputs/references.bib": "references.bib",
}

FIGURES = [
    "outputs/paper_artifacts/figures/domain_shift_f1_fpr.png",
    "outputs/paper_artifacts/figures/bawe_abstention_tradeoff.png",
    "outputs/paper_artifacts/figures/cross_dataset_transfer_f1_fpr.png",
]

SUPPORTING_FILES = {
    "outputs/claim_verification_report.json": "evidence/claim_verification_report.json",
    "outputs/manuscript_preflight_report.md": "evidence/manuscript_preflight_report.md",
    "outputs/manuscript_preflight_report.json": "evidence/manuscript_preflight_report.json",
    "outputs/submission_package_audit.json": "evidence/submission_package_audit.json",
    "outputs/evidence_manifest.json": "evidence/evidence_manifest.json",
    "outputs/software_environment_report.md": "evidence/software_environment_report.md",
    "outputs/software_environment_report.json": "evidence/software_environment_report.json",
    "outputs/current_quality_gate.md": "evidence/current_quality_gate.md",
    "outputs/colab_run_instructions.md": "evidence/colab_run_instructions.md",
    "outputs/reproducibility_appendix.md": "evidence/reproducibility_appendix.md",
    "outputs/authorship_and_submission_checklist.md": "evidence/authorship_and_submission_checklist.md",
    "outputs/slice_risk_summary.md": "evidence/slice_risk_summary.md",
    "outputs/abstention_operating_points.md": "evidence/abstention_operating_points.md",
    "outputs/trivial_baseline_comparison.md": "evidence/trivial_baseline_comparison.md",
    "outputs/base_rate_sensitivity.md": "evidence/base_rate_sensitivity.md",
    "outputs/distilbert_colab_summary.md": "evidence/distilbert_colab_summary.md",
    "outputs/confounder_baseline_audit.md": "evidence/confounder_baseline_audit.md",
    "outputs/faculty_reviewer_handoff_brief.md": "evidence/faculty_reviewer_handoff_brief.md",
    "outputs/mixed_contribution_uncertainty.md": "evidence/mixed_contribution_uncertainty.md",
    "outputs/within_seed_stability.md": "evidence/within_seed_stability.md",
    "outputs/negative_control_label_shuffle.md": "evidence/negative_control_label_shuffle.md",
    "outputs/split_leakage_audit.md": "evidence/split_leakage_audit.md",
    "outputs/paper_artifacts/tables/split_leakage_audit.json": "evidence/split_leakage_audit.json",
    "outputs/near_duplicate_split_audit.md": "evidence/near_duplicate_split_audit.md",
    "outputs/near_duplicate_metric_sensitivity.md": "evidence/near_duplicate_metric_sensitivity.md",
    "outputs/lexical_shift_summary.md": "evidence/lexical_shift_summary.md",
    "outputs/experiment_integrity_report.md": "evidence/experiment_integrity_report.md",
    "outputs/experiment_integrity_report.json": "evidence/experiment_integrity_report.json",
    "outputs/data_provenance_report.md": "evidence/data_provenance_report.md",
    "outputs/data_provenance_report.json": "evidence/data_provenance_report.json",
    "outputs/paper_artifacts/distilbert_import_manifest.json": "evidence/distilbert_import_manifest.json",
    "outputs/paper_artifacts/paper_artifacts_summary.md": "evidence/paper_artifacts_summary.md",
    "outputs/submission_readiness_plan.md": "evidence/submission_readiness_plan.md",
    "outputs/venue_targeting_matrix.md": "evidence/venue_targeting_matrix.md",
    "outputs/venue_due_diligence_request.md": "evidence/venue_due_diligence_request.md",
}

TABLES = [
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
    "outputs/paper_artifacts/tables/confounder_baseline_comparison.csv",
    "outputs/paper_artifacts/tables/confounder_baseline_comparison_metadata.json",
    "outputs/paper_artifacts/tables/within_seed_stability.csv",
    "outputs/paper_artifacts/tables/within_seed_stability_summary.csv",
    "outputs/paper_artifacts/tables/negative_control_label_shuffle.csv",
    "outputs/paper_artifacts/tables/negative_control_label_shuffle_metadata.json",
    "outputs/paper_artifacts/tables/split_leakage_audit.csv",
    "outputs/paper_artifacts/tables/near_duplicate_split_audit.csv",
    "outputs/paper_artifacts/tables/near_duplicate_split_audit.json",
    "outputs/paper_artifacts/tables/near_duplicate_split_top_pairs.csv",
    "outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.csv",
    "outputs/paper_artifacts/tables/near_duplicate_metric_sensitivity.json",
    "outputs/paper_artifacts/tables/lexical_shift_summary.csv",
    "outputs/paper_artifacts/tables/lexical_shift_summary_metadata.json",
    "outputs/paper_artifacts/tables/within_gede_clear_bootstrap_ci.csv",
    "outputs/paper_artifacts/tables/domainshift_bawe_bootstrap_ci.csv",
    "outputs/paper_artifacts/tables/cross_gede_to_hc3_bootstrap_ci.csv",
    "outputs/paper_artifacts/tables/cross_hc3_to_gede_bootstrap_ci.csv",
    "outputs/paper_artifacts/tables/domainshift_bawe_error_slices.csv",
    "outputs/paper_artifacts/tables/cross_gede_to_hc3_error_slices.csv",
    "outputs/paper_artifacts/tables/cross_hc3_to_gede_error_slices.csv",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    outdir = root / args.outdir
    zip_base = root / args.zip_base

    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    copied: list[dict] = []
    copied.extend(copy_map(root, outdir, MANUSCRIPT_FILES))
    copied.extend(copy_figures(root, outdir))
    copied.extend(copy_map(root, outdir, SUPPORTING_FILES))
    copied.extend(copy_tables(root, outdir))

    readme_path = outdir / "README.md"
    readme_path.write_text(package_readme(), encoding="utf-8")
    copied.append({"source": None, "destination": str(readme_path.relative_to(outdir))})

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_dir": str(outdir),
        "zip_path": f"{zip_base}.zip",
        "raw_data_included": False,
        "notes": [
            "This package is for Overleaf/LaTeX drafting, not final submission until authors and venue are finalized.",
            "Transformer metrics are included only from the imported and verified Colab output.",
            "Raw GEDE/HC3 data files are not included.",
        ],
        "files": copied,
    }
    (outdir / "package_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    archive = shutil.make_archive(str(zip_base), "zip", root_dir=outdir)
    print(json.dumps({"package_dir": str(outdir), "zip": archive}, indent=2))


def copy_map(root: Path, outdir: Path, mapping: dict[str, str]) -> list[dict]:
    copied = []
    for source_rel, dest_rel in mapping.items():
        source = root / source_rel
        if not source.exists():
            raise FileNotFoundError(source)
        dest = outdir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        copied.append({"source": source_rel, "destination": dest_rel})
    return copied


def copy_figures(root: Path, outdir: Path) -> list[dict]:
    copied = []
    for source_rel in FIGURES:
        # Preserve the manuscript's includegraphics path.
        dest_rel = source_rel.removeprefix("outputs/")
        source = root / source_rel
        if not source.exists():
            raise FileNotFoundError(source)
        dest = outdir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        copied.append({"source": source_rel, "destination": dest_rel})
    return copied


def copy_tables(root: Path, outdir: Path) -> list[dict]:
    copied = []
    for source_rel in TABLES:
        source = root / source_rel
        if not source.exists():
            raise FileNotFoundError(source)
        dest_rel = f"evidence/tables/{source.name}"
        dest = outdir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        copied.append({"source": source_rel, "destination": dest_rel})
    return copied


def package_readme() -> str:
    return """# Overleaf / Submission Draft Package

Open `main.tex` in Overleaf or a local TeX installation. The figure paths are
already arranged to match the manuscript.

Important:

- Replace author, affiliation, and email placeholders before submission.
- Transformer results in this package come from the imported and verified Colab
  output; do not manually edit those values.
- The `evidence/` folder is for auditability; it is not necessarily part of the
  final conference upload.
- Raw GEDE and HC3 data are intentionally not included.

Expected entrypoint:

```text
main.tex
```

Bibliography:

```text
references.bib
```
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an Overleaf-ready submission draft package.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--outdir", default="outputs/submission_package")
    parser.add_argument("--zip-base", default="outputs/submission_package")
    return parser.parse_args()


if __name__ == "__main__":
    main()
