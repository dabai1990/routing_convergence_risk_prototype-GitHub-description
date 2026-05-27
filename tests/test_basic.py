"""Basic tests for the routing convergence risk prototype."""
from src.data_generator import GeneratorConfig, generate_synthetic_scenarios
from src.preprocessing import make_train_test_split, FEATURE_COLUMNS
from src.baseline import RuleBasedBaseline
from src.model import build_improved_model
from src.evaluation import evaluate_classifier

def test_data_generator_shape_and_columns():
    df = generate_synthetic_scenarios(GeneratorConfig(n_samples=100, random_seed=7))
    assert len(df) == 100
    assert 'slow_convergence' in df.columns
    for col in FEATURE_COLUMNS:
        assert col in df.columns

def test_baseline_runs():
    df = generate_synthetic_scenarios(GeneratorConfig(n_samples=120, random_seed=7))
    X_train, X_test, y_train, y_test = make_train_test_split(df, random_seed=7)
    model = RuleBasedBaseline().fit(X_train, y_train)
    preds = model.predict(X_test)
    assert len(preds) == len(y_test)

def test_improved_model_metrics_have_expected_keys():
    df = generate_synthetic_scenarios(GeneratorConfig(n_samples=160, random_seed=7))
    X_train, X_test, y_train, y_test = make_train_test_split(df, random_seed=7)
    model = build_improved_model(random_seed=7)
    model.fit(X_train, y_train)
    metrics = evaluate_classifier(model, X_test, y_test)
    for key in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'confusion_matrix']:
        assert key in metrics
