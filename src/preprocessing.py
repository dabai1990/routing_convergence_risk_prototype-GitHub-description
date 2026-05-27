"""Preprocessing utilities for routing convergence risk modeling."""
from __future__ import annotations
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    'n_switches', 'n_links', 'topology_density', 'failed_links', 'failed_switches',
    'avg_link_utilization', 'route_update_volume', 'redundancy_score',
    'failure_locality', 'failure_severity'
]
TARGET_COLUMN = 'slow_convergence'

def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a scenario dataframe into model features and target label."""
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].copy()

def make_train_test_split(df: pd.DataFrame, test_size: float = 0.25, random_seed: int = 42):
    """Create a stratified train/test split."""
    X, y = split_features_target(df)
    return train_test_split(X, y, test_size=test_size, random_state=random_seed, stratify=y)

def scale_for_linear_methods(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Return standardized train/test matrices for optional linear models."""
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler
