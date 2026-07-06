#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from audit_split_leakage import (
    find_latest_run,
    reconstruct_mixed_splits,
    reconstruct_standard_splits,
)


STANDARD_SPECS = [
    ("Within-GEDE", "gede_clear_within_baseline"),
    ("Held-out BAWE", "gede_domainshift_test_bawe_extended_abstention"),
    ("GEDE -> HC3", "cross_train_gede_test_hc3"),
    ("HC3 -> GEDE", "cross_train_hc3_test_gede"),
]

MIXED_SUFFIX = "gede_mixed_holdout_scores"

THRESHOLDS = [0.80, 0.90, 0.95]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    results_root = root / args.results_root
    out_csv = root / args.out_csv
    out_md = root / args.out_md
    out_json = root / args.out_json
    out_top = root / args.out_top

    rows = []
    top_pairs = []
    for setting, suffix in STANDARD_SPECS:
        run_dir = find_latest_run(results_root, suffix)
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        splits = reconstruct_standard_splits(root, metadata)
        rows_for_setting, top_for_setting = compare_named_partitions(
            setting,
            run_dir,
            splits,
            [("train", "validation"), ("train", "test"), ("validation", "test")],
            args,
        )
        rows.extend(rows_for_setting)
        top_pairs.extend(top_for_setting)

    mixed_run = find_latest_run(results_root, MIXED_SUFFIX)
    mixed_metadata = json.loads((mixed_run / "metadata.json").read_text(encoding="utf-8"))
    mixed_splits = reconstruct_mixed_splits(root, mixed_metadata)
    mixed_rows, mixed_top = compare_named_partitions(
        "Mixed holdout",
        mixed_run,
        mixed_splits,
        [("train", "holdout"), ("validation", "holdout"), ("test", "holdout")],
        args,
    )
    rows.extend(mixed_rows)
    top_pairs.extend(mixed_top)

    table = pd.DataFrame(rows)
    top_table = pd.DataFrame(top_pairs).sort_values(
        ["jaccard", "setting"], ascending=[False, True]
    )
    if len(top_table) > args.top_pairs:
        top_table = top_table.head(args.top_pairs)

    max_jaccard = float(table["max_jaccard"].max()) if not table.empty else 0.0
    flagged_count = int(table["pairs_ge_0_95"].sum()) if not table.empty else 0
    test_flagged_count = count_test_flagged_pairs(table)
    strict_passed = max_jaccard < args.fail_threshold
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed": True,
        "strict_passed": strict_passed,
        "max_jaccard": max_jaccard,
        "fail_threshold": args.fail_threshold,
        "comparisons": int(len(table)),
        "flagged_pairs_ge_0_95": flagged_count,
        "test_partition_pairs_ge_0_95": test_flagged_count,
        "shingle_size": args.shingle_size,
        "min_shingles": args.min_shingles,
        "max_postings_per_shingle": args.max_postings,
        "csv": args.out_csv,
        "markdown": args.out_md,
        "top_pairs_csv": args.out_top,
        "notes": [
            "Near-duplicate similarity uses exact Jaccard over hashed normalized word shingles.",
            "Candidate generation ignores overly common shingles to keep the audit tractable.",
            "No raw text is written; top-pair rows include row IDs, labels, domains, and hashes only.",
            "This audit complements exact SHA-256 split leakage checks; it does not prove semantic independence.",
        ],
    }

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    top_table.to_csv(out_top, index=False)
    out_md.write_text(render_markdown(table, top_table, summary), encoding="utf-8")
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps({"report_md": str(out_md), "strict_passed": strict_passed}, indent=2))
    if args.strict and not strict_passed:
        raise SystemExit(
            f"Near-duplicate leakage audit exceeded threshold: max_jaccard={max_jaccard:.4f}"
        )


def compare_named_partitions(
    setting: str,
    run_dir: Path,
    splits: dict[str, pd.DataFrame],
    partition_pairs: list[tuple[str, str]],
    args: argparse.Namespace,
) -> tuple[list[dict], list[dict]]:
    rows = []
    top_pairs = []
    shingle_cache: dict[str, list[set[int]]] = {}
    for left_name, right_name in partition_pairs:
        left = splits[left_name].reset_index(drop=True)
        right = splits[right_name].reset_index(drop=True)
        if left_name not in shingle_cache:
            shingle_cache[left_name] = build_shingle_sets(left["text"], args)
        if right_name not in shingle_cache:
            shingle_cache[right_name] = build_shingle_sets(right["text"], args)

        result, tops = compare_partitions(
            left,
            right,
            shingle_cache[left_name],
            shingle_cache[right_name],
            args,
        )
        rows.append(
            {
                "setting": setting,
                "run_dir": str(run_dir),
                "left_partition": left_name,
                "right_partition": right_name,
                "left_rows": int(len(left)),
                "right_rows": int(len(right)),
                **result,
            }
        )
        for top in tops:
            top_pairs.append(
                {
                    "setting": setting,
                    "run_dir": str(run_dir),
                    "left_partition": left_name,
                    "right_partition": right_name,
                    **top,
                }
            )
    return rows, top_pairs


def compare_partitions(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_sets: list[set[int]],
    right_sets: list[set[int]],
    args: argparse.Namespace,
) -> tuple[dict, list[dict]]:
    swapped = False
    indexed_df, query_df = left, right
    indexed_sets, query_sets = left_sets, right_sets
    indexed_side, query_side = "left", "right"
    if len(left) > len(right):
        swapped = True
        indexed_df, query_df = right, left
        indexed_sets, query_sets = right_sets, left_sets
        indexed_side, query_side = "right", "left"

    postings = build_postings(indexed_sets, args.max_postings)
    counts_by_threshold = {threshold: 0 for threshold in THRESHOLDS}
    max_jaccard = 0.0
    candidate_pairs = 0
    top_pairs: list[dict] = []

    for query_idx, query_shingles in enumerate(query_sets):
        if len(query_shingles) < args.min_shingles:
            continue
        candidate_counts: Counter[int] = Counter()
        for shingle in query_shingles:
            for indexed_idx in postings.get(shingle, []):
                candidate_counts[indexed_idx] += 1

        for indexed_idx, approximate_overlap in candidate_counts.items():
            indexed_shingles = indexed_sets[indexed_idx]
            min_possible_union = len(query_shingles) + len(indexed_shingles) - approximate_overlap
            if min_possible_union <= 0:
                continue
            if approximate_overlap / min_possible_union < args.candidate_floor:
                continue

            intersection = len(query_shingles.intersection(indexed_shingles))
            union = len(query_shingles) + len(indexed_shingles) - intersection
            if union <= 0:
                continue
            jaccard = intersection / union
            candidate_pairs += 1
            max_jaccard = max(max_jaccard, jaccard)
            for threshold in THRESHOLDS:
                if jaccard >= threshold:
                    counts_by_threshold[threshold] += 1
            if jaccard >= args.top_threshold:
                top_pairs.append(
                    pair_record(
                        indexed_df.iloc[indexed_idx],
                        query_df.iloc[query_idx],
                        indexed_side,
                        query_side,
                        jaccard,
                        intersection,
                        union,
                        swapped,
                    )
                )

    top_pairs.sort(key=lambda row: row["jaccard"], reverse=True)
    top_pairs = top_pairs[: args.top_pairs_per_comparison]
    result = {
        "candidate_pairs_scored": int(candidate_pairs),
        "max_jaccard": float(max_jaccard),
        "pairs_ge_0_80": int(counts_by_threshold[0.80]),
        "pairs_ge_0_90": int(counts_by_threshold[0.90]),
        "pairs_ge_0_95": int(counts_by_threshold[0.95]),
        "passed": bool(max_jaccard < args.fail_threshold),
    }
    return result, top_pairs


def build_shingle_sets(texts: pd.Series, args: argparse.Namespace) -> list[set[int]]:
    return [word_shingles(text, args.shingle_size) for text in texts.fillna("").astype(str)]


def word_shingles(text: str, shingle_size: int) -> set[int]:
    normalized = re.sub(r"\s+", " ", str(text).strip().lower())
    tokens = re.findall(r"[a-z0-9']+", normalized)
    if len(tokens) >= shingle_size:
        return {
            stable_hash(" ".join(tokens[idx : idx + shingle_size]))
            for idx in range(len(tokens) - shingle_size + 1)
        }
    compact = re.sub(r"\s+", " ", normalized)
    if len(compact) >= 13:
        return {stable_hash(compact[idx : idx + 13]) for idx in range(len(compact) - 12)}
    return {stable_hash(compact)} if compact else set()


def stable_hash(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "big")


def build_postings(shingle_sets: list[set[int]], max_postings: int) -> dict[int, list[int]]:
    postings: dict[int, list[int]] = defaultdict(list)
    for idx, shingles in enumerate(shingle_sets):
        for shingle in shingles:
            postings[shingle].append(idx)
    return {
        shingle: indices
        for shingle, indices in postings.items()
        if len(indices) <= max_postings
    }


def pair_record(
    indexed_row: pd.Series,
    query_row: pd.Series,
    indexed_side: str,
    query_side: str,
    jaccard: float,
    intersection: int,
    union: int,
    swapped: bool,
) -> dict:
    left_row = indexed_row if indexed_side == "left" else query_row
    right_row = query_row if query_side == "right" else indexed_row
    if swapped:
        left_row = query_row if query_side == "left" else indexed_row
        right_row = indexed_row if indexed_side == "right" else query_row
    return {
        "jaccard": float(jaccard),
        "intersection_shingles": int(intersection),
        "union_shingles": int(union),
        "left_row_id": safe_value(left_row.get("row_id")),
        "right_row_id": safe_value(right_row.get("row_id")),
        "left_text_hash": safe_value(left_row.get("text_hash")),
        "right_text_hash": safe_value(right_row.get("text_hash")),
        "left_label": safe_value(left_row.get("label")),
        "right_label": safe_value(right_row.get("label")),
        "left_domain": safe_value(left_row.get("domain")),
        "right_domain": safe_value(right_row.get("domain")),
    }


def count_test_flagged_pairs(table: pd.DataFrame) -> int:
    if table.empty:
        return 0
    test_rows = table[
        (table["left_partition"] == "test") | (table["right_partition"] == "test")
    ]
    return int(test_rows["pairs_ge_0_95"].sum())


def safe_value(value) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def render_markdown(table: pd.DataFrame, top_table: pd.DataFrame, summary: dict) -> str:
    lines = [
        "# Near-Duplicate Split Audit",
        "",
        "This audit complements exact-text split leakage checks by comparing hashed",
        "normalized word-shingle sets across reconstructed partitions. It reports",
        "counts and identifiers only; no raw essay text is written.",
        "",
        f"- Comparisons checked: {summary['comparisons']}",
        f"- Maximum Jaccard similarity: {summary['max_jaccard']:.4f}",
        f"- Pairs with Jaccard >= 0.95: {summary['flagged_pairs_ge_0_95']}",
        f"- Test-partition pairs with Jaccard >= 0.95: {summary['test_partition_pairs_ge_0_95']}",
        f"- Fail threshold: {summary['fail_threshold']:.4f}",
        f"- Strict threshold clear: {summary['strict_passed']}",
        "",
        "| Setting | Left | Right | Left rows | Right rows | Max Jaccard | >=0.80 | >=0.90 | >=0.95 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| {setting} | {left} | {right} | {left_rows} | {right_rows} | {max_j:.4f} | {n80} | {n90} | {n95} |".format(
                setting=row["setting"],
                left=row["left_partition"],
                right=row["right_partition"],
                left_rows=int(row["left_rows"]),
                right_rows=int(row["right_rows"]),
                max_j=float(row["max_jaccard"]),
                n80=int(row["pairs_ge_0_80"]),
                n90=int(row["pairs_ge_0_90"]),
                n95=int(row["pairs_ge_0_95"]),
            )
        )
    lines.extend(["", "Top high-similarity pairs are written to the companion CSV without raw text."])
    if not top_table.empty:
        lines.extend(
            [
                "",
                "| Setting | Left | Right | Jaccard | Left domain | Right domain |",
                "| --- | --- | --- | ---: | --- | --- |",
            ]
        )
        for _, row in top_table.head(8).iterrows():
            lines.append(
                "| {setting} | {left_part} | {right_part} | {jaccard:.4f} | {left_domain} | {right_domain} |".format(
                    setting=row["setting"],
                    left_part=row["left_partition"],
                    right_part=row["right_partition"],
                    jaccard=float(row["jaccard"]),
                    left_domain=row["left_domain"],
                    right_domain=row["right_domain"],
                )
            )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- This is a high-similarity audit, not a semantic paraphrase detector.",
            "- High-similarity pairs above the threshold should be interpreted alongside the affected partition; train-validation pairs affect calibration, while train-test pairs affect reported test metrics.",
            "- If future datasets introduce many pairs above the threshold, the paper should report that limitation or remove the affected items before claiming split independence.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit high-similarity near-duplicate leakage across reconstructed splits."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--results-root", default="work/results")
    parser.add_argument("--shingle-size", type=int, default=5)
    parser.add_argument("--min-shingles", type=int, default=4)
    parser.add_argument("--max-postings", type=int, default=200)
    parser.add_argument("--candidate-floor", type=float, default=0.35)
    parser.add_argument("--top-threshold", type=float, default=0.80)
    parser.add_argument("--top-pairs", type=int, default=40)
    parser.add_argument("--top-pairs-per-comparison", type=int, default=5)
    parser.add_argument("--fail-threshold", type=float, default=0.95)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--out-csv",
        default="outputs/paper_artifacts/tables/near_duplicate_split_audit.csv",
    )
    parser.add_argument("--out-md", default="outputs/near_duplicate_split_audit.md")
    parser.add_argument(
        "--out-json",
        default="outputs/paper_artifacts/tables/near_duplicate_split_audit.json",
    )
    parser.add_argument(
        "--out-top",
        default="outputs/paper_artifacts/tables/near_duplicate_split_top_pairs.csv",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
