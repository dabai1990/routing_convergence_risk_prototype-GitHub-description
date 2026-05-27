"""Evaluation helpers for routing convergence risk models."""
from __future__ import annotations
from typing import Dict, Any
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def evaluate_classifier(model, X_test, y_test) -> Dict[str, Any]:
    """Compute standard classification metrics."""
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
    return {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, y_score)),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
    }

def extract_feature_importance(model, feature_names):
    """Extract feature importances from the improved model pipeline."""
    classifier = model.named_steps.get('classifier')
    values = classifier.feature_importances_
    pairs = sorted(zip(feature_names, values), key=lambda item: item[1], reverse=True)
    return [{'feature': name, 'importance': float(value)} for name, value in pairs]

def metrics_to_pretty_text(title: str, metrics: Dict[str, Any]) -> str:
    """Format metrics for console output."""
    lines = [f'{title}:']
    for key in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
        lines.append(f'  {key}: {metrics[key]:.3f}')
    lines.append(f"  confusion_matrix: {metrics['confusion_matrix']}")
    return '\n'.join(lines)
