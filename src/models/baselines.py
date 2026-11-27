"""Simple reference model. Every real model must beat it to be useful."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class PersistenceBaseline(BaseEstimator, RegressorMixin):
    """'Tomorrow will be like today': forecast for t+h = PM2.5 measured at t."""

    def __init__(self, source_column: str = "pm25"):
        self.source_column = source_column

    def fit(self, X: pd.DataFrame, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(X[self.source_column], dtype=float)
