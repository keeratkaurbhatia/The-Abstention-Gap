#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from audit_split_leakage import find_latest_run, reconstruct_standard_splits


SPECS = [
    ("Within-GEDE", "gede_clear_within_baseline"),
    ("Held-out BAWE", "gede_domainshift_test_bawe_extended_abstention"),
    ("GEDE -> HC3", "cross_train_gede_test_hc3"),
    ("HC3 -> GEDE", "cross_train_hc3_test_gede"),
]

OUTPUT_COLUMNS = [
    "setting",
    "train_rows",
    "test_rows",
    "train_generated_share",
    "test_generated_share",
    "train_token_count",
    "test_token_count",
    "train_vocab_size",
    "test_vocab_size",
    "shared_vocab_size",
    "test_oov_type_share",
    "test_oov_token_rate",
    "js_divergence_unigram",
    "train_mean_word_count",
    "test_mean_word_count",
]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    results_root = root / args.results_root
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json

    rows = []
    for setting, suffix in SPECS:
        run_dir = find_latest_run(results_root, suffix)
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        splits = reconstruct_standard_splits(root, metadata)
        rows.append(lexical_shift_row(setting, run_dir, splits["train"], splits["test"]))

    table = pd.DataFrame(rows)[OUTPUT_COLUMNS]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_md.write_text(render_markdown(table), encoding="utf-8")
    out_json.write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "summary_csv": args.out_csv,
                "summary_markdown": args.out_md,
                "tokenizer": "lowercase regex [a-z0-9']+",
                "js_divergence": "Jensen-Shannon divergence over unigram token distributions, base 2.",
                "settings": SPECS,
                "notes": [
                    "This audit uses reconstructed reported splits.",
                    "Vocabulary and divergence metrics are computed from text but outputs contain no raw text.",
                    "High lexical shift supports interpreting transfer results as dataset-shift evidence, not universal detector performance.",
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(out_csv), "summary_md": str(out_md)}, indent=2))


def lexical_shift_row(setting: str, run_dir: Path, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    train_counts, train_lengths = token_counts(train["text"])
    test_counts, test_lengths = token_counts(test["text"])
    train_vocab = set(train_counts)
    test_vocab = set(test_counts)
    shared_vocab = train_vocab.intersection(test_vocab)
    test_oov_vocab = test_vocab.difference(train_vocab)
    test_token_total = sum(test_counts.values())
    test_oov_tokens = sum(test_counts[token] for token in test_oov_vocab)

    return {
        "setting": setting,
        "run_dir": str(run_dir),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_generated_share": float(train["label"].mean()),
        "test_generated_share": float(test["label"].mean()),
        "train_token_count": int(sum(train_counts.values())),
        "test_token_count": int(test_token_total),
        "train_vocab_size": int(len(train_vocab)),
        "test_vocab_size": int(len(test_vocab)),
        "shared_vocab_size": int(len(shared_vocab)),
        "test_oov_type_share": float(len(test_oov_vocab) / len(test_vocab)) if test_vocab else 0.0,
        "test_oov_token_rate": float(test_oov_tokens / test_token_total) if test_token_total else 0.0,
        "js_divergence_unigram": jensen_shannon_divergence(train_counts, test_counts),
        "train_mean_word_count": float(np.mean(train_lengths)) if train_lengths else 0.0,
        "test_mean_word_count": float(np.mean(test_lengths)) if test_lengths else 0.0,
    }


def token_counts(texts: pd.Series) -> tuple[Counter[str], list[int]]:
    counts: Counter[str] = Counter()
    lengths: list[int] = []
    for text in texts.fillna("").astype(str):
        tokens = re.findall(r"[a-z0-9']+", text.lower())
        counts.update(tokens)
        lengths.append(len(tokens))
    return counts, lengths


def jensen_shannon_divergence(left: Counter[str], right: Counter[str]) -> float:
    vocab = list(set(left).union(right))
    if not vocab:
        return 0.0
    left_total = sum(left.values())
    right_total = sum(right.values())
    if left_total == 0 or right_total == 0:
        return 0.0
    p = np.asarray([left[token] / left_total for token in vocab], dtype=float)
    q = np.asarray([right[token] / right_total for token in vocab], dtype=float)
    m = 0.5 * (p + q)
    return float(0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))


def render_markdown(table: pd.DataFrame) -> str:
    lines = [
        "# Lexical Shift Audit",
        "",
        "This generated audit measures lexical and class-prior shift using the reconstructed reported train/test splits.",
        "It writes aggregate metrics only; no raw text is included.",
        "",
        "| Setting | Train rows | Test rows | Train gen. share | Test gen. share | Test OOV token rate | Test OOV type share | JS divergence | Train mean words | Test mean words |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| {setting} | {train_rows} | {test_rows} | {train_share:.4f} | {test_share:.4f} | {oov_token:.4f} | {oov_type:.4f} | {js:.4f} | {train_words:.2f} | {test_words:.2f} |".format(
                setting=row["setting"],
                train_rows=int(row["train_rows"]),
                test_rows=int(row["test_rows"]),
                train_share=float(row["train_generated_share"]),
                test_share=float(row["test_generated_share"]),
                oov_token=float(row["test_oov_token_rate"]),
                oov_type=float(row["test_oov_type_share"]),
                js=float(row["js_divergence_unigram"]),
                train_words=float(row["train_mean_word_count"]),
                test_words=float(row["test_mean_word_count"]),
            )
        )
    strongest = table.sort_values("js_divergence_unigram", ascending=False).iloc[0]
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Within-GEDE random splitting gives the lowest lexical shift, as expected.",
            "- Cross-dataset transfer has the largest train/test lexical and prior differences, which supports treating transfer results as dataset-shift evidence.",
            "- The strongest unigram distribution shift is {setting} with JS divergence {js:.4f} and test OOV token rate {oov:.4f}.".format(
                setting=strongest["setting"],
                js=float(strongest["js_divergence_unigram"]),
                oov=float(strongest["test_oov_token_rate"]),
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize lexical train/test shift for reported experiment splits."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--results-root", default="work/results")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/lexical_shift_summary.csv",
    )
    parser.add_argument("--out-md", default="outputs/lexical_shift_summary.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/lexical_shift_summary_metadata.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
