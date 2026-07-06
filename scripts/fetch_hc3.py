#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests
import urllib3


ROWS_API = "https://datasets-server.huggingface.co/rows"


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.insecure:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    records = []
    offset = args.start_offset
    while True:
        payload = fetch_page(args, offset)
        rows = payload.get("rows", [])
        if not rows:
            break
        for item in rows:
            row = item["row"]
            records.extend(flatten_row(row, row_idx=item.get("row_idx")))
        offset += len(rows)
        print(f"Fetched {offset} source rows; flattened records so far: {len(records)}")
        if args.checkpoint_every and offset % args.checkpoint_every == 0:
            pd.DataFrame(records).to_csv(outdir / f"{args.output_stem}.partial.csv", index=False)
        if args.max_source_rows and offset >= args.max_source_rows:
            break
        time.sleep(args.sleep)

    df = pd.DataFrame(records)
    df = df[df["text"].fillna("").astype(str).str.strip().astype(bool)].reset_index(drop=True)
    csv_path = outdir / f"{args.output_stem}.csv"
    summary_path = outdir / f"{args.output_stem}_summary.json"
    df.to_csv(csv_path, index=False)

    summary = {
        "source": "Hello-SimpleAI/HC3",
        "dataset_url": "https://huggingface.co/datasets/Hello-SimpleAI/HC3",
        "api_url": ROWS_API,
        "config": args.config,
        "split": args.split,
        "license_note": (
            "Hugging Face card lists cc-by-sa-4.0. Original repo notes some "
            "source splits may follow stricter source licenses."
        ),
        "ssl_verification_disabled": bool(args.insecure),
        "start_offset": int(args.start_offset),
        "last_offset": int(offset),
        "source_rows_fetched": int(offset - args.start_offset),
        "flattened_rows": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "domain_counts": {str(k): int(v) for k, v in df["domain"].value_counts().items()},
        "output_csv": str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


def fetch_page(args, offset: int) -> dict:
    params = {
        "dataset": args.dataset,
        "config": args.config,
        "split": args.split,
        "offset": offset,
        "length": args.page_size,
    }
    for attempt in range(args.retries + 1):
        response = requests.get(
            ROWS_API,
            params=params,
            timeout=args.timeout,
            verify=not args.insecure,
        )
        if response.status_code != 429:
            response.raise_for_status()
            return response.json()
        wait_seconds = args.retry_sleep * (attempt + 1)
        print(
            f"Rate limited at offset {offset}; waiting {wait_seconds:.1f}s "
            f"before retry {attempt + 1}/{args.retries}."
        )
        time.sleep(wait_seconds)
    response.raise_for_status()
    return response.json()


def flatten_row(row: dict, row_idx=None) -> list[dict]:
    records = []
    source = row.get("source", "unknown")
    question_id = row.get("id", row_idx)
    question = row.get("question", "")

    for answer_idx, answer in enumerate(row.get("human_answers") or []):
        records.append(
            {
                "text": answer,
                "label": 0,
                "domain": source,
                "dataset": "HC3",
                "question_id": question_id,
                "question": question,
                "answer_index": answer_idx,
                "answer_source": "human",
            }
        )

    for answer_idx, answer in enumerate(row.get("chatgpt_answers") or []):
        records.append(
            {
                "text": answer,
                "label": 1,
                "domain": source,
                "dataset": "HC3",
                "question_id": question_id,
                "question": question,
                "answer_index": answer_idx,
                "answer_source": "chatgpt",
            }
        )
    return records


def parse_args():
    parser = argparse.ArgumentParser(description="Fetch and flatten HC3 from Hugging Face rows API.")
    parser.add_argument("--dataset", default="Hello-SimpleAI/HC3")
    parser.add_argument("--config", default="all")
    parser.add_argument("--split", default="train")
    parser.add_argument("--outdir", default="work/data/processed")
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--max-source-rows", type=int, default=None)
    parser.add_argument("--start-offset", type=int, default=0)
    parser.add_argument("--output-stem", default="hc3_all_flattened")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--sleep", type=float, default=0.05)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--retry-sleep", type=float, default=10.0)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable SSL verification only if the local Python certificate store fails.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
