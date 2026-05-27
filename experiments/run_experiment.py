"""Run the full routing convergence risk experiment."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.data_generator import GeneratorConfig, generate_synthetic_scenarios
from src.preprocessing import make_train_test_split, FEATURE_COLUMNS
from src.baseline import RuleBasedBaseline
from src.model import build_improved_model
from src.evaluation import evaluate_classifier, extract_feature_importance, metrics_to_pretty_text
from src.visualization import plot_confusion_matrix, plot_feature_importance, plot_risk_score_distribution

def parse_args():
    parser = argparse.ArgumentParser(description='Routing convergence risk experiment')
    parser.add_argument('--n-samples', type=int, default=1000)
    parser.add_argument('--random-seed', type=int, default=42)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    data_dir = PROJECT_ROOT / 'data'; output_dir = PROJECT_ROOT / 'outputs'
    data_dir.mkdir(exist_ok=True); output_dir.mkdir(exist_ok=True)
    df = generate_synthetic_scenarios(GeneratorConfig(args.n_samples, args.random_seed))
    data_path = data_dir / 'synthetic_routing_scenarios.csv'
    df.to_csv(data_path, index=False)
    X_train, X_test, y_train, y_test = make_train_test_split(df, test_size=0.25, random_seed=args.random_seed)
    baseline = RuleBasedBaseline(quantile=0.75).fit(X_train, y_train)
    improved = build_improved_model(random_seed=args.random_seed)
    improved.fit(X_train, y_train)
    baseline_metrics = evaluate_classifier(baseline, X_test, y_test)
    improved_metrics = evaluate_classifier(improved, X_test, y_test)
    importances = extract_feature_importance(improved, FEATURE_COLUMNS)
    results = {
        'dataset': {'n_samples': int(args.n_samples), 'random_seed': int(args.random_seed), 'slow_convergence_rate': float(df['slow_convergence'].mean()), 'convergence_threshold_ms': float(df['convergence_time_ms'].quantile(0.75))},
        'baseline': baseline_metrics,
        'improved_model': improved_metrics,
        'feature_importance': importances,
    }
    metrics_path = output_dir / 'metrics.json'
    with metrics_path.open('w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    plot_confusion_matrix(improved_metrics['confusion_matrix'], 'Improved model confusion matrix', output_dir / 'confusion_matrix.png')
    plot_feature_importance(importances, output_dir / 'feature_importance.png')
    plot_risk_score_distribution(improved, X_test, y_test, output_dir / 'risk_score_distribution.png')
    print(metrics_to_pretty_text('Baseline', baseline_metrics)); print()
    print(metrics_to_pretty_text('Improved model', improved_metrics)); print()
    print(f'Saved dataset to: {data_path}')
    print(f'Saved metrics to: {metrics_path}')
    print(f'Saved plots to: {output_dir}')

if __name__ == '__main__':
    main()
