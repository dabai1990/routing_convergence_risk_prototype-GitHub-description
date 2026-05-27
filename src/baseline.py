"""Baseline rule for slow routing convergence prediction."""
from __future__ import annotations
import numpy as np
import pandas as pd

class RuleBasedBaseline:
    """Transparent baseline using failure severity, utilization, locality, and redundancy."""
    def __init__(self, quantile: float = 0.75):
        self.quantile = quantile
        self.threshold_: float | None = None

    @staticmethod
    def _score(X: pd.DataFrame) -> np.ndarray:
        return 0.50 * X['failure_severity'].to_numpy() + 0.25 * X['avg_link_utilization'].to_numpy() + 0.15 * X['failure_locality'].to_numpy() - 0.10 * X['redundancy_score'].to_numpy()

    def fit(self, X: pd.DataFrame, y=None) -> 'RuleBasedBaseline':
        """Learn the score threshold from training data."""
        self.threshold_ = float(np.quantile(self._score(X), self.quantile))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary slow-convergence labels."""
        if self.threshold_ is None:
            raise RuntimeError('Baseline must be fitted before prediction.')
        return (self._score(X) >= self.threshold_).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return pseudo-probabilities for evaluation compatibility."""
        if self.threshold_ is None:
            raise RuntimeError('Baseline must be fitted before prediction.')
        scaled = 1.0 / (1.0 + np.exp(-8 * (self._score(X) - self.threshold_)))
        return np.vstack([1 - scaled, scaled]).T
