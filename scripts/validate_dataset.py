#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from aigendetect.data import (
    dataset_report,
    deduplicate_texts,
    load_text_dataset,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an AI-text detection dataset.")
    parser.add_argument("--data", required=True, help="CSV or Parquet dataset path.")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--domain-col", default=None)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    df = load_text_dataset(
        args.data,
        text_col=args.text_col,
        label_col=args.label_col,
        domain_col=args.domain_col,
        dataset_name=args.dataset_name,
    )
    clean, dedupe_report = deduplicate_texts(df)
    report = {
        "source_path": str(Path(args.data)),
        "raw": dataset_report(df),
        "after_deduplication": dataset_report(clean),
        "deduplication": dedupe_report,
    }

    if args.out:
        write_json(report, args.out)
    else:
        import json

        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

