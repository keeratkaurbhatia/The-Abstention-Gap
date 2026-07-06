#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gede = pd.read_csv(args.gede)
    hc3 = pd.read_csv(args.hc3)

    gede_out = pd.DataFrame(
        {
            "text": gede["text"],
            "label": gede["label"].astype(int),
            "domain": "GEDE_" + gede["domain"].astype(str),
            "dataset": "GEDE",
            "source_domain": gede["domain"].astype(str),
        }
    )
    hc3_out = pd.DataFrame(
        {
            "text": hc3["text"],
            "label": hc3["label"].astype(int),
            "domain": "HC3_" + hc3["domain"].astype(str),
            "dataset": "HC3",
            "source_domain": hc3["domain"].astype(str),
        }
    )

    combined = pd.concat([gede_out, hc3_out], ignore_index=True)
    combined = combined[combined["text"].fillna("").astype(str).str.strip().astype(bool)]
    output_csv = outdir / "gede_hc3_combined.csv"
    summary_json = outdir / "gede_hc3_combined_summary.json"
    combined.to_csv(output_csv, index=False)

    summary = {
        "output_csv": str(output_csv),
        "rows": int(len(combined)),
        "label_counts": {
            str(k): int(v) for k, v in combined["label"].value_counts().sort_index().items()
        },
        "dataset_counts": {
            str(k): int(v) for k, v in combined["dataset"].value_counts().items()
        },
        "domain_counts": {
            str(k): int(v) for k, v in combined["domain"].value_counts().items()
        },
        "train_domains_gede": sorted(gede_out["domain"].unique().tolist()),
        "train_domains_hc3": sorted(hc3_out["domain"].unique().tolist()),
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


def parse_args():
    parser = argparse.ArgumentParser(description="Combine GEDE and HC3 into one domain-shift CSV.")
    parser.add_argument("--gede", default="work/data/processed/gede_clear_human_vs_generated.csv")
    parser.add_argument("--hc3", default="work/data/processed/hc3_all_flattened.csv")
    parser.add_argument("--outdir", default="work/data/processed")
    return parser.parse_args()


if __name__ == "__main__":
    main()

