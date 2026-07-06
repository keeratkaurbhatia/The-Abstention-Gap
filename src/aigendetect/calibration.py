from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    """Validation-set post-hoc calibrator for positive-class probabilities."""

    def __init__(self, method: str = "sigmoid"):
        method = method.lower()
        if method not in {"none", "sigmoid", "isotonic"}:
            raise ValueError("method must be one of: none, sigmoid, isotonic")
        self.method = method
        self.model = None

    def fit(self, probabilities, y_true):
        probabilities = _clip_probs(probabilities)
        y_true = np.asarray(y_true, dtype=int)
        if self.method == "none":
            return self
        if len(np.unique(y_true)) < 2:
            raise ValueError("Calibration requires both classes in validation data.")

        if self.method == "sigmoid":
            logits = _logit(probabilities).reshape(-1, 1)
            self.model = LogisticRegression(solver="lbfgs")
            self.model.fit(logits, y_true)
            return self

        self.model = IsotonicRegression(out_of_bounds="clip")
        self.model.fit(probabilities, y_true)
        return self

    def transform(self, probabilities):
        probabilities = _clip_probs(probabilities)
        if self.method == "none":
            return probabilities
        if self.model is None:
            raise RuntimeError("Calibrator has not been fitted.")
        if self.method == "sigmoid":
            return self.model.predict_proba(_logit(probabilities).reshape(-1, 1))[:, 1]
        return np.asarray(self.model.predict(probabilities), dtype=float)

    def fit_transform(self, probabilities, y_true):
        return self.fit(probabilities, y_true).transform(probabilities)


def _clip_probs(probabilities):
    return np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)


def _logit(probabilities):
    probabilities = _clip_probs(probabilities)
    return np.log(probabilities / (1.0 - probabilities))

