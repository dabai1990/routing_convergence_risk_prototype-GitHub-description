# Methodology

## Research objective

This prototype evaluates a focused prediction task: identifying simulated data-center routing failure scenarios that are likely to experience slow convergence.

The unit of analysis is a single failure scenario. Each scenario contains topology-scale features, failure-severity features, traffic-load features, and a synthetic convergence-time outcome.

## Synthetic data design

The data generator creates scenario-level observations with these assumptions:

1. Larger fabrics tend to generate more route updates.
2. Higher average link utilization reduces recovery flexibility.
3. More failed links and switches increase convergence difficulty.
4. Localized failures may be severe when they affect a dense portion of the topology.
5. Higher redundancy reduces expected convergence delay.

The convergence-time equation is intentionally transparent and stored in `src/data_generator.py`.

## Prediction target

The continuous simulated outcome is `convergence_time_ms`. The binary target is `slow_convergence`, defined as the top quartile of simulated convergence time.

## Baseline method

The baseline is a threshold rule using failure severity, average link utilization, failure locality, and redundancy score. The baseline learns its decision threshold from the training split only.

## Improved method

The improved method is a random forest classifier using all scenario-level features. It is selected because it runs quickly on small tabular data, captures nonlinear feature interactions, requires no heavy deep-learning framework, and provides feature importance for interpretation.

## Evaluation

The experiment reports accuracy, precision, recall, F1 score, ROC-AUC, confusion matrix, and feature importance. The comparison demonstrates a reproducible way to compare a transparent baseline against a lightweight improved method.

## Reproducibility

Run:

```bash
python experiments/run_experiment.py --n-samples 1000 --random-seed 42
```

The script generates the dataset, trains both methods, evaluates results, and writes all outputs to `data/` and `outputs/`.
