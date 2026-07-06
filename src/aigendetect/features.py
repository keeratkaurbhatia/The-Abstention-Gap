from __future__ import annotations

import re
import string

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class StylometricFeatures(BaseEstimator, TransformerMixin):
    """Small transparent feature set for student-writing detector baselines."""

    feature_names = [
        "char_count",
        "word_count",
        "sentence_count",
        "avg_word_length",
        "avg_sentence_length",
        "type_token_ratio",
        "punctuation_ratio",
        "digit_ratio",
        "uppercase_ratio",
        "comma_count",
        "semicolon_count",
        "question_count",
        "exclamation_count",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = [self._features(str(text)) for text in X]
        return np.asarray(rows, dtype=np.float64)

    @classmethod
    def _features(cls, text: str) -> list[float]:
        chars = max(len(text), 1)
        words = re.findall(r"\b[\w'-]+\b", text.lower())
        word_count = len(words)
        unique_words = len(set(words))
        sentences = max(len(re.findall(r"[.!?]+", text)), 1)

        punctuation_count = sum(ch in string.punctuation for ch in text)
        digit_count = sum(ch.isdigit() for ch in text)
        uppercase_count = sum(ch.isupper() for ch in text)
        alpha_count = max(sum(ch.isalpha() for ch in text), 1)

        avg_word_length = (
            sum(len(word) for word in words) / word_count if word_count else 0.0
        )
        avg_sentence_length = word_count / sentences if sentences else 0.0
        type_token_ratio = unique_words / word_count if word_count else 0.0

        return [
            float(len(text)),
            float(word_count),
            float(sentences),
            float(avg_word_length),
            float(avg_sentence_length),
            float(type_token_ratio),
            float(punctuation_count / chars),
            float(digit_count / chars),
            float(uppercase_count / alpha_count),
            float(text.count(",")),
            float(text.count(";")),
            float(text.count("?")),
            float(text.count("!")),
        ]

