#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

import pandas as pd


CLEAR_GENERATED_LEVELS = {"Task", "Summary", "Task+Summary", "Task+Resource"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GEDE SQLite data into paper-ready CSVs.")
    parser.add_argument(
        "--db",
        default="work/external/gede/database/database.db",
        help="Path to GEDE SQLite database.",
    )
    parser.add_argument(
        "--outdir",
        default="work/data/processed",
        help="Output directory for processed CSV files.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = load_gede(args.db)

    df.to_csv(outdir / "gede_all.csv", index=False)

    clear = df[df["contribution_level"].isin({"Human", *CLEAR_GENERATED_LEVELS})].copy()
    clear["label"] = clear["contribution_level"].map(lambda level: 0 if level == "Human" else 1)
    clear["domain"] = clear["dataset"]
    clear[
        [
            "text",
            "label",
            "domain",
            "dataset",
            "contribution_level",
            "text_author",
            "answer_id",
            "question_id",
            "discipline",
            "discipline_group",
            "course",
            "task_type",
            "word_count",
        ]
    ].to_csv(outdir / "gede_clear_human_vs_generated.csv", index=False)

    mixed = df[~df["contribution_level"].isin({"Human", *CLEAR_GENERATED_LEVELS})].copy()
    mixed["domain"] = mixed["dataset"]
    mixed[
        [
            "text",
            "domain",
            "dataset",
            "contribution_level",
            "text_author",
            "answer_id",
            "question_id",
            "discipline",
            "discipline_group",
            "course",
            "task_type",
            "word_count",
        ]
    ].to_csv(outdir / "gede_mixed_contribution_holdout.csv", index=False)

    summary = {
        "all_rows": int(len(df)),
        "clear_rows": int(len(clear)),
        "mixed_holdout_rows": int(len(mixed)),
        "all_contribution_levels": df["contribution_level"].value_counts().to_dict(),
        "clear_label_counts": clear["label"].value_counts().sort_index().to_dict(),
        "clear_domain_counts": clear["domain"].value_counts().to_dict(),
        "mixed_level_counts": mixed["contribution_level"].value_counts().to_dict(),
    }
    pd.Series(summary, dtype="object").to_json(outdir / "gede_export_summary.json", indent=2)
    print(summary)


def load_gede(db_path: str | Path) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    query = """
    SELECT
        answers.id AS answer_id,
        answers.answer AS text,
        answers.is_human AS is_human,
        answers.rewrite_of AS rewrite_of,
        questions.id AS question_id,
        questions.question AS question,
        questions.discipline AS discipline,
        questions.discipline_group AS discipline_group,
        questions.course AS course,
        questions.task_type AS task_type,
        datasets.name AS dataset,
        COALESCE(jobs.prompt_mode, 'human') AS prompt_mode,
        COALESCE(jobs.model, 'human') AS text_author
    FROM answers
    JOIN questions ON questions.id = answers.question_id
    JOIN datasets ON datasets.id = questions.dataset_id
    LEFT JOIN jobs ON answers.job_id = jobs.id
    """
    df = pd.read_sql_query(query, conn)
    conn.close()

    df["contribution_level"] = df["prompt_mode"].map(normalize_contribution_level)
    df["text"] = df["text"].fillna("").astype(str)
    df["word_count"] = df["text"].str.split().map(len)
    return df


def normalize_contribution_level(prompt_mode: str) -> str:
    prompt_mode = str(prompt_mode)
    replacements = {
        "human": "Human",
        "improve-human": "Improved-Human",
        "rewrite-human": "Rewrite-Human",
        "task": "Task",
        "summary": "Summary",
        "task+summary": "Task+Summary",
        "task+resource": "Task+Resource",
    }
    if prompt_mode in replacements:
        return replacements[prompt_mode]
    if re.match(r"^rewrite-\d+$", prompt_mode):
        return "Rewrite-LLM"
    if re.match(r"^dipper-\d+$", prompt_mode):
        return "Humanize"
    return prompt_mode


if __name__ == "__main__":
    main()
