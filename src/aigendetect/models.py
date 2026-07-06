from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from aigendetect.features import StylometricFeatures


def build_model(name: str, *, seed: int):
    name = name.strip().lower()

    if name == "word_logreg":
        return Pipeline(
            [
                (
                    "features",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.95,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", _logreg(seed)),
            ]
        )

    if name == "char_logreg":
        return Pipeline(
            [
                (
                    "features",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        max_df=0.95,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", _logreg(seed)),
            ]
        )

    if name == "hybrid_logreg":
        return Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            (
                                "word",
                                TfidfVectorizer(
                                    analyzer="word",
                                    ngram_range=(1, 2),
                                    min_df=2,
                                    max_df=0.95,
                                    sublinear_tf=True,
                                ),
                            ),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(3, 5),
                                    min_df=2,
                                    max_df=0.95,
                                    sublinear_tf=True,
                                ),
                            ),
                            (
                                "style",
                                Pipeline(
                                    [
                                        ("style", StylometricFeatures()),
                                        ("scale", StandardScaler()),
                                    ]
                                ),
                            ),
                        ]
                    ),
                ),
                ("clf", _logreg(seed)),
            ]
        )

    if name == "nb":
        return Pipeline(
            [
                (
                    "features",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.95,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", ComplementNB()),
            ]
        )

    raise ValueError(
        f"Unknown model {name!r}. Choose from: word_logreg, char_logreg, hybrid_logreg, nb."
    )


def _logreg(seed: int) -> LogisticRegression:
    return LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
        random_state=seed,
    )

