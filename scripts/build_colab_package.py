#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


NOTEBOOK_SCRIPT = Path("outputs/colab_distilbert_baseline.py")
NOTEBOOK_IPYNB = Path("outputs/colab_distilbert_baseline.ipynb")
INSTRUCTIONS = Path("outputs/colab_run_instructions.md")
DATASET = Path("work/data/processed/gede_hc3_combined.csv")
PACKAGE_DIR = Path("outputs/colab_package")
ZIP_BASE = Path("outputs/colab_package")


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    script_path = root / NOTEBOOK_SCRIPT
    ipynb_path = root / NOTEBOOK_IPYNB
    instructions_path = root / INSTRUCTIONS
    dataset_path = root / DATASET
    package_dir = root / args.outdir
    zip_base = root / args.zip_base

    if not script_path.exists():
        raise FileNotFoundError(script_path)
    if not instructions_path.exists():
        raise FileNotFoundError(instructions_path)
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)

    script_text = script_path.read_text(encoding="utf-8")
    dataset_manifest = dataset_summary(dataset_path)
    validate_notebook_dataset_constants(script_text, dataset_manifest)
    notebook = script_to_notebook(script_text)
    ipynb_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")

    dataset_manifest_path = root / "outputs/colab_dataset_manifest.json"
    dataset_manifest_path.write_text(
        json.dumps(dataset_manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)

    copied = []
    copied.extend(
        copy_files(
            root,
            package_dir,
            {
                str(NOTEBOOK_IPYNB): "colab_distilbert_baseline.ipynb",
                str(NOTEBOOK_SCRIPT): "colab_distilbert_baseline.py",
                str(INSTRUCTIONS): "colab_run_instructions.md",
                "outputs/colab_dataset_manifest.json": "colab_dataset_manifest.json",
            },
        )
    )
    readme_path = package_dir / "README.md"
    readme_path.write_text(package_readme(), encoding="utf-8")
    copied.append({"source": None, "destination": "README.md"})

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_dir": str(package_dir),
        "zip_path": f"{zip_base}.zip",
        "raw_data_included": False,
        "dataset_to_upload_separately": str(DATASET),
        "dataset_sha256": dataset_manifest["sha256"],
        "dataset_rows": dataset_manifest["rows"],
        "dataset_group_counts": dataset_manifest["dataset_counts"],
        "label_counts": dataset_manifest["label_counts"],
        "files": copied,
        "notes": [
            "Upload gede_hc3_combined.csv separately in Colab.",
            "The notebook verifies the uploaded CSV hash, row count, dataset groups, and labels against this package's dataset manifest.",
            "Do not report transformer metrics until distilbert_outputs.zip is imported locally.",
        ],
    }
    (package_dir / "package_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    archive = shutil.make_archive(str(zip_base), "zip", root_dir=package_dir)
    print(
        json.dumps(
            {
                "ipynb": str(ipynb_path),
                "dataset_manifest": str(dataset_manifest_path),
                "package_dir": str(package_dir),
                "zip": archive,
            },
            indent=2,
        )
    )


def script_to_notebook(script: str) -> dict:
    cells = []
    current_kind = "code"
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        if not current_lines:
            return
        if current_kind == "markdown":
            source = [strip_markdown_prefix(line) for line in current_lines]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": source})
        else:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": current_lines,
                }
            )
        current_lines = []

    for raw_line in script.splitlines(keepends=True):
        marker = raw_line.strip()
        if marker.startswith("# %%"):
            flush()
            current_kind = "markdown" if "[markdown]" in marker else "code"
            continue
        current_lines.append(raw_line)
    flush()

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def strip_markdown_prefix(line: str) -> str:
    if line.startswith("# "):
        return line[2:]
    if line.strip() == "#":
        return "\n"
    return line


def dataset_summary(path: Path) -> dict:
    df = pd.read_csv(path, usecols=lambda col: col in {"label", "domain", "dataset"})
    return {
        "path": str(DATASET),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "dataset_counts": {str(k): int(v) for k, v in df["dataset"].value_counts().items()},
        "domain_counts_top10": {
            str(k): int(v) for k, v in df["domain"].value_counts().head(10).items()
        },
    }


def validate_notebook_dataset_constants(script: str, manifest: dict) -> None:
    expected = {
        "EXPECTED_DATASET_SHA256": manifest["sha256"],
        "EXPECTED_DATASET_ROWS": manifest["rows"],
        "EXPECTED_DATASET_GROUP_COUNTS": manifest["dataset_counts"],
        "EXPECTED_LABEL_COUNTS": manifest["label_counts"],
    }
    mismatches = []
    for name, expected_value in expected.items():
        observed_value = extract_notebook_constant(script, name)
        if normalize_constant(observed_value) != normalize_constant(expected_value):
            mismatches.append(
                {
                    "constant": name,
                    "observed": observed_value,
                    "expected": expected_value,
                }
            )
    if mismatches:
        raise ValueError(f"Colab notebook dataset constants are out of sync: {mismatches}")


def extract_notebook_constant(script: str, name: str):
    match = re.search(rf"^{re.escape(name)}\s*=\s*(.+)$", script, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"Missing required Colab notebook constant: {name}")
    return ast.literal_eval(match.group(1))


def normalize_constant(value):
    if isinstance(value, dict):
        return {str(key): int(val) for key, val in value.items()}
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_files(root: Path, package_dir: Path, mapping: dict[str, str]) -> list[dict]:
    copied = []
    for source_rel, dest_rel in mapping.items():
        source = root / source_rel
        if not source.exists():
            raise FileNotFoundError(source)
        dest = package_dir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        copied.append({"source": source_rel, "destination": dest_rel})
    return copied


def package_readme() -> str:
    return """# DistilBERT Colab Package

Open `colab_distilbert_baseline.ipynb` in Google Colab and enable a T4 GPU.

Upload this local dataset separately when the notebook prompts:

```text
work/data/processed/gede_hc3_combined.csv
```

This package intentionally does not include the CSV. The dataset hash, row
counts, dataset-group counts, and label counts are recorded in
`colab_dataset_manifest.json`. The notebook checks the uploaded CSV against
that manifest before training; the local importer repeats the check before
accepting the returned zip.

Keep the Colab tab awake until `distilbert_outputs.zip` downloads. If Colab
disconnects before the final zip is produced, rerun the notebook from the start
and do not combine partial folders from interrupted runs.

After Colab finishes, download `distilbert_outputs.zip`, place it in the
workspace root, and rerun the full local gate:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_quality_gate.py \\
  --distilbert-zip distilbert_outputs.zip \\
  --force-import
```

If only the import step is needed, use:

```bash
PYTHONPATH=src .venv/bin/python scripts/import_transformer_results.py \\
  --zip distilbert_outputs.zip \\
  --outdir outputs/paper_artifacts \\
  --force
```

Do not type transformer metrics into the paper manually. The metrics should
enter the paper only after the importer and quality gate accept the zip.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Colab-ready DistilBERT baseline package.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--outdir", default=str(PACKAGE_DIR))
    parser.add_argument("--zip-base", default=str(ZIP_BASE))
    return parser.parse_args()


if __name__ == "__main__":
    main()
