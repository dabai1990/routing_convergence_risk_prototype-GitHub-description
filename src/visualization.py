"""Visualization utilities for experiment outputs."""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_confusion_matrix(matrix, title: str, output_path: str | Path) -> None:
    """Save a confusion-matrix plot."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(matrix)
    ax.set_title(title); ax.set_xlabel('Predicted label'); ax.set_ylabel('True label')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['normal', 'slow']); ax.set_yticklabels(['normal', 'slow'])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i][j]), ha='center', va='center')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(output_path, dpi=150); plt.close(fig)

def plot_feature_importance(importances, output_path: str | Path) -> None:
    """Save a bar chart of feature importances."""
    df = pd.DataFrame(importances).sort_values('importance', ascending=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(df['feature'], df['importance'])
    ax.set_title('Improved model feature importance'); ax.set_xlabel('Importance')
    fig.tight_layout(); fig.savefig(output_path, dpi=150); plt.close(fig)

def plot_risk_score_distribution(model, X_test, y_test, output_path: str | Path) -> None:
    """Save predicted-risk distributions for normal and slow scenarios."""
    scores = model.predict_proba(X_test)[:, 1]
    y_arr = np.asarray(y_test)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores[y_arr == 0], bins=20, alpha=0.65, label='normal convergence')
    ax.hist(scores[y_arr == 1], bins=20, alpha=0.65, label='slow convergence')
    ax.set_title('Predicted slow-convergence risk scores')
    ax.set_xlabel('Predicted probability'); ax.set_ylabel('Scenario count'); ax.legend()
    fig.tight_layout(); fig.savefig(output_path, dpi=150); plt.close(fig)
