# Routing Convergence Risk Prototype

A small, reproducible research prototype for predicting whether a simulated data-center routing failure scenario is likely to experience slow routing convergence.

## Project overview

Modern data-center networks must recover quickly after link, switch, or rack-level failures. This repository studies one narrow question: given lightweight features from a simulated network-fabric failure scenario, can we estimate whether routing convergence will be slow?

The project uses synthetic network-fabric scenarios, simple feature engineering, a transparent baseline classifier, and a lightweight improved machine-learning classifier. It is designed to run on a normal laptop within a few minutes.

## Research problem

**Task:** Predict whether a simulated large-scale data-center routing failure scenario will exceed a convergence-time threshold.

The binary label is:

```text
slow_convergence = 1 if simulated convergence time is above the 75th percentile
slow_convergence = 0 otherwise
```

The model uses scenario-level features such as number of switches, number of links, topology density, failed links, failed switches, average link utilization, route update volume, redundancy score, and failure locality score.

## Why the topic matters

Routing convergence is a practical reliability concern in large-scale cloud and data-center systems. Slow convergence can temporarily reduce service availability or create unstable traffic paths. A lightweight risk predictor can help researchers compare failure scenarios, stress-test routing policies, and identify which characteristics are associated with delayed recovery.

This repository does not claim to reproduce any specific production network. It is a research prototype using synthetic data for transparent experimentation.

## Repository structure

```text
routing_convergence_risk_prototype/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
  data/
    .gitkeep
  outputs/
    .gitkeep
```

## Installation

```bash
git clone <your-repo-url>
cd routing_convergence_risk_prototype
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Optional arguments:

```bash
python experiments/run_experiment.py --n-samples 1200 --random-seed 42
```

Run tests:

```bash
pytest
```

## Methodology summary

1. Generate synthetic network-fabric failure scenarios.
2. Simulate convergence time using transparent assumptions about topology size, failure severity, utilization, and redundancy.
3. Convert convergence time into a binary slow-convergence label.
4. Train and evaluate a baseline threshold rule and an improved random forest classifier.
5. Report accuracy, precision, recall, F1 score, ROC-AUC, confusion matrix, and feature importance.
6. Save outputs to `outputs/`.

See `docs/methodology.md` for details.

## Example output

After running the experiment, the console prints results similar to:

```text
Baseline:
  accuracy: 0.76
  precision: 0.55
  recall: 0.62
  f1: 0.58
  roc_auc: 0.74

Improved model:
  accuracy: 0.86
  precision: 0.74
  recall: 0.69
  f1: 0.71
  roc_auc: 0.90
```

Generated files include:

```text
outputs/metrics.json
outputs/confusion_matrix.png
outputs/feature_importance.png
outputs/risk_score_distribution.png
data/synthetic_routing_scenarios.csv
```

## Limitations

- The dataset is synthetic and does not represent a real operator network.
- The convergence-time equation is a simplified simulation, not a packet-level or control-plane emulator.
- The model is intended for research demonstration, not operational deployment.
- Feature distributions are intentionally interpretable rather than exhaustive.

See `docs/limitations.md` for a fuller discussion.

## Future work

- Validate features against public network-emulation traces if available.
- Add more topology families such as Clos, fat-tree, and spine-leaf variants.
- Compare additional lightweight models such as gradient boosting and calibrated logistic regression.
- Evaluate robustness under distribution shift.
- Add a small dashboard for interactive scenario inspection.

## Disclaimer

This repository is a research prototype. It is intended to demonstrate a focused, reproducible technical implementation for studying routing convergence risk under simulated data-center failure scenarios. It should not be used as an operational network-management tool.
