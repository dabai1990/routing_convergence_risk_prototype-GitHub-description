"""Improved machine-learning model for convergence-risk prediction."""
from __future__ import annotations
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def build_improved_model(random_seed: int = 42) -> Pipeline:
    """Build a lightweight random forest model for tabular scenario data."""
    return Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', RandomForestClassifier(
            n_estimators=80, max_depth=6, min_samples_leaf=8,
            class_weight='balanced', random_state=random_seed, n_jobs=1
        )),
    ])
