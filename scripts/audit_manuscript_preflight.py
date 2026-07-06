#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_SECTIONS = [
    "Introduction",
    "Related Work",
    "Data",
    "Method",
    "Results",
    "Discussion",
    "Limitations and Ethics",
    "Conclusion",
]

REQUIRED_MANUSCRIPT_PHRASES = {
    "deployment caution": "does not claim deployment readiness",
    "Indian data caution": "not submissions collected from an Indian institution",
    "raw data caution": "Raw data should not be redistributed",
    "misconduct caution": "standalone proof of misconduct",
    "student due process": "student due process",
    "DistilBERT sampling caveat": "sampled Colab",
    "base-rate caveat": "not claims about any particular institutional prevalence",
}

AUTHOR_PLACEHOLDERS = [
    "Author One",
    "Author Two",
    "Faculty Author",
    "University Name",
    "author@example.com",
]

STALE_OR_DRAFT_PATTERNS = [
    r"\bTODO\b",
    r"\bTBD\b",
    r"\bto be added\b",
    r"\bpending\b",
    r"\bfake metrics\b",
    r"\bnot strong enough yet\b",
    r"\bno transformer\b",
]

OVERCLAIM_PATTERNS = [
    r"\bstate[- ]of[- ]the[- ]art\b",
    r"\bbest detector\b",
    r"\bdeployment[- ]ready\b",
    r"\bready for deployment\b",
    r"\bguarantee(?:s|d)?\b",
    r"\buniversal detector\b",
]


@dataclass(frozen=True)
class AuditItem:
    name: str
    status: str
    detail: str


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    tex_path = root / args.tex
    bib_path = root / args.bib
    json_path = root / args.out_json
    md_path = root / args.out_md

    items: list[AuditItem] = []
    if not tex_path.exists():
        items.append(AuditItem("manuscript exists", "fail", f"Missing {args.tex}"))
        tex = ""
    else:
        tex = tex_path.read_text(encoding="utf-8")
        items.append(AuditItem("manuscript exists", "pass", f"Found {args.tex}"))

    if not bib_path.exists():
        items.append(AuditItem("bibliography exists", "fail", f"Missing {args.bib}"))
        bib = ""
    else:
        bib = bib_path.read_text(encoding="utf-8")
        items.append(AuditItem("bibliography exists", "pass", f"Found {args.bib}"))

    if tex:
        items.extend(check_sections(tex))
        items.extend(check_abstract(tex))
        items.extend(check_figures(root, tex))
        items.extend(check_tables_and_figures(tex))
        items.extend(check_labels(tex))
        items.extend(check_required_phrases(tex))
        items.extend(check_author_placeholders(tex))
        items.extend(check_stale_or_draft_text(tex))
        items.extend(check_overclaims(tex))
        items.extend(check_transformer_evidence(root, tex))

    if tex and bib:
        items.extend(check_citations(tex, bib))

    items.extend(check_claim_report(root))
    items.extend(check_latex_compiler())

    failures = [item for item in items if item.status == "fail"]
    warnings = [item for item in items if item.status == "warn"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not failures,
        "failures": len(failures),
        "warnings": len(warnings),
        "items": [item.__dict__ for item in items],
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "json_report": str(json_path),
                "markdown_report": str(md_path),
                "passed": report["passed"],
                "warnings": report["warnings"],
            },
            indent=2,
        )
    )
    if failures:
        names = ", ".join(item.name for item in failures[:8])
        raise SystemExit(f"Manuscript preflight failed: {names}")


def check_sections(tex: str) -> list[AuditItem]:
    present = set(re.findall(r"\\section\{([^}]+)\}", tex))
    missing = [section for section in REQUIRED_SECTIONS if section not in present]
    if missing:
        return [AuditItem("required sections", "fail", "Missing: " + ", ".join(missing))]
    return [AuditItem("required sections", "pass", f"Found {len(REQUIRED_SECTIONS)} required sections")]


def check_abstract(tex: str) -> list[AuditItem]:
    match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
    if not match:
        return [AuditItem("abstract", "fail", "Missing abstract environment")]
    abstract = strip_latex(match.group(1))
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", abstract)
    count = len(words)
    if 120 <= count <= 250:
        return [AuditItem("abstract", "pass", f"Abstract length is {count} words")]
    return [AuditItem("abstract", "warn", f"Abstract length is {count} words; target roughly 120-250")]


def check_figures(root: Path, tex: str) -> list[AuditItem]:
    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    if not graphics:
        return [AuditItem("figures exist", "fail", "No includegraphics commands found")]
    items = []
    for graphic in graphics:
        path = root / "outputs" / graphic
        if path.exists() and path.stat().st_size > 0:
            items.append(AuditItem("figures exist", "pass", f"Found {graphic}"))
        else:
            items.append(AuditItem("figures exist", "fail", f"Missing or empty {graphic}"))
    return items


def check_tables_and_figures(tex: str) -> list[AuditItem]:
    table_count = len(re.findall(r"\\begin\{table\}", tex))
    figure_count = len(re.findall(r"\\begin\{figure\}", tex))
    items = [
        AuditItem("table count", "pass" if table_count >= 8 else "warn", f"{table_count} tables found"),
        AuditItem("figure count", "pass" if figure_count >= 3 else "warn", f"{figure_count} figures found"),
    ]
    if table_count > 14:
        items.append(AuditItem("table volume", "warn", f"{table_count} tables may be dense for short IEEE limits"))
    else:
        items.append(AuditItem("table volume", "pass", f"{table_count} tables is manageable if page limit permits"))
    return items


def check_labels(tex: str) -> list[AuditItem]:
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
    missing = sorted(refs - labels)
    duplicate_labels = sorted(find_duplicates(re.findall(r"\\label\{([^}]+)\}", tex)))
    items = []
    if missing:
        items.append(AuditItem("latex references", "fail", f"Missing labels: {missing}"))
    else:
        items.append(AuditItem("latex references", "pass", f"All {len(refs)} refs have labels"))
    if duplicate_labels:
        items.append(AuditItem("latex labels", "fail", f"Duplicate labels: {duplicate_labels}"))
    else:
        items.append(AuditItem("latex labels", "pass", f"{len(labels)} unique labels found"))
    return items


def check_required_phrases(tex: str) -> list[AuditItem]:
    lower = re.sub(r"\s+", " ", tex.lower())
    missing = [
        label
        for label, phrase in REQUIRED_MANUSCRIPT_PHRASES.items()
        if re.sub(r"\s+", " ", phrase.lower()) not in lower
    ]
    if missing:
        return [AuditItem("required cautions", "fail", "Missing: " + ", ".join(missing))]
    return [AuditItem("required cautions", "pass", "Found deployment, data, base-rate, and ethics cautions")]


def check_author_placeholders(tex: str) -> list[AuditItem]:
    found = [placeholder for placeholder in AUTHOR_PLACEHOLDERS if placeholder in tex]
    if found:
        return [
            AuditItem(
                "author placeholders",
                "warn",
                "Replace before submission: " + ", ".join(found),
            )
        ]
    return [AuditItem("author placeholders", "pass", "No author placeholders found")]


def check_stale_or_draft_text(tex: str) -> list[AuditItem]:
    matches = []
    for pattern in STALE_OR_DRAFT_PATTERNS:
        if re.search(pattern, tex, flags=re.IGNORECASE):
            matches.append(pattern)
    if matches:
        return [AuditItem("stale draft text", "fail", "Matched: " + ", ".join(matches))]
    return [AuditItem("stale draft text", "pass", "No obvious TODO/pending/stale phrases in manuscript")]


def check_overclaims(tex: str) -> list[AuditItem]:
    lower = tex.lower()
    matches = []
    for pattern in OVERCLAIM_PATTERNS:
        if re.search(pattern, lower, flags=re.IGNORECASE):
            matches.append(pattern)
    if matches:
        return [AuditItem("overclaim scan", "warn", "Review phrases matching: " + ", ".join(matches))]
    return [AuditItem("overclaim scan", "pass", "No obvious overclaim phrases found")]


def check_transformer_evidence(root: Path, tex: str) -> list[AuditItem]:
    if "distilbert" not in tex.lower():
        return [AuditItem("transformer evidence", "fail", "DistilBERT baseline is not mentioned")]
    required = [
        "outputs/distilbert_colab_summary.md",
        "outputs/paper_artifacts/tables/distilbert_colab_summary.csv",
        "outputs/paper_artifacts/tables/distilbert_colab_metrics.csv",
        "outputs/paper_artifacts/distilbert_import_manifest.json",
    ]
    missing = [path for path in required if not (root / path).exists()]
    if missing:
        return [AuditItem("transformer evidence", "fail", "Missing: " + ", ".join(missing))]
    return [AuditItem("transformer evidence", "pass", "DistilBERT claims have imported Colab evidence files")]


def check_citations(tex: str, bib: str) -> list[AuditItem]:
    citation_keys = set()
    for raw in re.findall(r"\\cite\w*\{([^}]+)\}", tex):
        citation_keys.update(key.strip() for key in raw.split(",") if key.strip())
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)", bib))
    missing = sorted(citation_keys - bib_keys)
    unused = sorted(bib_keys - citation_keys)
    items = []
    if len(citation_keys) < 8:
        items.append(AuditItem("citation coverage", "warn", f"Only {len(citation_keys)} cited works found"))
    else:
        items.append(AuditItem("citation coverage", "pass", f"{len(citation_keys)} cited works found"))
    if missing:
        items.append(AuditItem("citation keys", "fail", "Missing BibTeX keys: " + ", ".join(missing)))
    else:
        items.append(AuditItem("citation keys", "pass", "All cited keys exist in references.bib"))
    if unused:
        items.append(AuditItem("unused bibliography", "warn", "Uncited BibTeX keys: " + ", ".join(unused)))
    else:
        items.append(AuditItem("unused bibliography", "pass", "No uncited BibTeX entries"))
    return items


def check_claim_report(root: Path) -> list[AuditItem]:
    path = root / "outputs/claim_verification_report.json"
    if not path.exists():
        return [AuditItem("claim verification", "fail", "Missing outputs/claim_verification_report.json")]
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("passed"):
        return [AuditItem("claim verification", "fail", "Claim verification report is not passing")]
    checks_total = int(report.get("checks_total", 0))
    checked_docs = set(report.get("checked_docs", []))
    if "outputs/manuscript_draft_ieee.tex" not in checked_docs:
        return [AuditItem("claim verification", "fail", "Claim verifier did not check the IEEE draft")]
    return [AuditItem("claim verification", "pass", f"Claim verification passed ({checks_total} checks)")]


def check_latex_compiler() -> list[AuditItem]:
    if shutil.which("pdflatex"):
        return [AuditItem("local pdf render", "pass", "pdflatex is available")]
    return [
        AuditItem(
            "local pdf render",
            "warn",
            "pdflatex is not available locally; render final PDF in Overleaf/TeX Live",
        )
    ]


def render_markdown(report: dict) -> str:
    lines = [
        "# Manuscript Preflight Report",
        "",
        f"Generated UTC: {report['generated_at_utc']}",
        "",
        f"Passed: {report['passed']}",
        f"Failures: {report['failures']}",
        f"Warnings: {report['warnings']}",
        "",
        "## Items",
        "",
    ]
    for item in report["items"]:
        lines.append(f"- {item['status'].upper()} - {item['name']}: {item['detail']}")
    lines.append("")
    return "\n".join(lines)


def strip_latex(text: str) -> str:
    text = re.sub(r"\\cite\w*\{[^}]+\}", "", text)
    text = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{([^}]*)\})?", r"\1", text)
    text = re.sub(r"[{}$]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_duplicates(values: list[str]) -> set[str]:
    seen = set()
    duplicates = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return duplicates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run manuscript-specific preflight checks.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--tex", default="outputs/manuscript_draft_ieee.tex")
    parser.add_argument("--bib", default="outputs/references.bib")
    parser.add_argument("--out-json", default="outputs/manuscript_preflight_report.json")
    parser.add_argument("--out-md", default="outputs/manuscript_preflight_report.md")
    return parser.parse_args()


if __name__ == "__main__":
    main()
