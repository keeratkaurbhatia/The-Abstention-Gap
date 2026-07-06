from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split


POSITIVE_LABELS = {
    "1",
    "ai",
    "generated",
    "machine",
    "machine-generated",
    "chatgpt",
    "llm",
    "synthetic",
}

NEGATIVE_LABELS = {
    "0",
    "human",
    "student",
    "real",
    "organic",
    "authentic",
}


@dataclass(frozen=True)
class SplitBundle:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    split_report: dict


def normalize_text_for_key(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text_for_key(text).encode("utf-8")).hexdigest()


def normalize_label(value) -> int:
    if pd.isna(value):
        raise ValueError("Missing label encountered.")
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in {0, 1}:
        return int(value)

    normalized = str(value).strip().lower()
    if normalized in POSITIVE_LABELS:
        return 1
    if normalized in NEGATIVE_LABELS:
        return 0
    raise ValueError(
        f"Unsupported label {value!r}. Use 0/human for human text and 1/ai for generated text."
    )


def load_text_dataset(
    path: str | Path,
    *,
    text_col: str = "text",
    label_col: str = "label",
    domain_col: str | None = None,
    dataset_name: str | None = None,
) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() in {".parquet", ".pq"}:
        raw = pd.read_parquet(path)
    else:
        raw = pd.read_csv(path)

    missing = [col for col in [text_col, label_col] if col not in raw.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")

    df = pd.DataFrame(
        {
            "text": raw[text_col].astype(str),
            "label": raw[label_col].map(normalize_label),
        }
    )

    if domain_col and domain_col in raw.columns:
        df["domain"] = raw[domain_col].fillna("unknown").astype(str)
    else:
        df["domain"] = "unknown"

    df["dataset"] = dataset_name or path.stem
    df["row_id"] = [f"{df['dataset'].iloc[0]}:{idx}" for idx in raw.index]
    df = df[df["text"].str.strip().astype(bool)].reset_index(drop=True)
    df["text_hash"] = df["text"].map(text_hash)
    return df


def deduplicate_texts(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    before = len(df)
    grouped = df.groupby("text_hash")["label"].nunique()
    conflict_hashes = set(grouped[grouped > 1].index)

    without_conflicts = df[~df["text_hash"].isin(conflict_hashes)].copy()
    duplicate_count = int(without_conflicts.duplicated("text_hash").sum())
    clean = without_conflicts.drop_duplicates("text_hash", keep="first").reset_index(drop=True)

    report = {
        "rows_before": int(before),
        "rows_after": int(len(clean)),
        "exact_duplicate_rows_removed": duplicate_count,
        "conflicting_text_hashes_removed": int(len(conflict_hashes)),
        "rows_removed_total": int(before - len(clean)),
    }
    return clean, report


def dataset_report(df: pd.DataFrame) -> dict:
    label_counts = {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
    domain_counts = {
        str(k): int(v) for k, v in df["domain"].value_counts().sort_values(ascending=False).items()
    }
    text = df["text"].fillna("").astype(str)
    token_lengths = text.str.split().map(len)
    return {
        "rows": int(len(df)),
        "labels": label_counts,
        "domains": domain_counts,
        "empty_text_rows": int((text.str.strip() == "").sum()),
        "duplicate_text_hashes": int(df.duplicated("text_hash").sum()),
        "median_word_count": float(token_lengths.median()) if len(df) else 0.0,
        "mean_word_count": float(token_lengths.mean()) if len(df) else 0.0,
    }


def write_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def stratified_sample(df: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    if max_rows is None or len(df) <= max_rows:
        return df.reset_index(drop=True)
    _, sample = train_test_split(
        df,
        test_size=max_rows,
        random_state=seed,
        stratify=_stratify_or_none(df["label"]),
    )
    return sample.reset_index(drop=True)


def make_random_splits(
    df: pd.DataFrame,
    *,
    test_size: float,
    validation_size: float,
    seed: int,
) -> SplitBundle:
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=_stratify_or_none(df["label"]),
    )
    relative_validation_size = validation_size / (1.0 - test_size)
    train, validation = train_test_split(
        train_val,
        test_size=relative_validation_size,
        random_state=seed,
        stratify=_stratify_or_none(train_val["label"]),
    )
    return _bundle(train, validation, test, task="within-dataset")


def make_domain_shift_splits(
    df: pd.DataFrame,
    *,
    train_domains: Iterable[str],
    test_domains: Iterable[str],
    validation_size: float,
    seed: int,
) -> SplitBundle:
    train_domains = set(train_domains)
    test_domains = set(test_domains)
    overlap = train_domains.intersection(test_domains)
    if overlap:
        raise ValueError(f"Train/test domains overlap: {sorted(overlap)}")

    train_pool = df[df["domain"].isin(train_domains)].copy()
    test = df[df["domain"].isin(test_domains)].copy()
    if train_pool.empty or test.empty:
        raise ValueError(
            "Domain split produced an empty train or test split. "
            f"Available domains: {sorted(df['domain'].unique())}"
        )

    train, validation = train_test_split(
        train_pool,
        test_size=validation_size,
        random_state=seed,
        stratify=_stratify_or_none(train_pool["label"]),
    )
    return _bundle(
        train,
        validation,
        test,
        task="domain-shift",
        train_domains=sorted(train_domains),
        test_domains=sorted(test_domains),
    )


def _stratify_or_none(labels: pd.Series):
    counts = labels.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        return None
    return labels


def _bundle(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame, **extra) -> SplitBundle:
    split_report = {
        **extra,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "train_label_counts": _counts(train["label"]),
        "validation_label_counts": _counts(validation["label"]),
        "test_label_counts": _counts(test["label"]),
        "train_domains": _counts(train["domain"]),
        "validation_domains": _counts(validation["domain"]),
        "test_domains": _counts(test["domain"]),
    }
    return SplitBundle(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
        split_report=split_report,
    )


def _counts(series: pd.Series) -> dict:
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}
