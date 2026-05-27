"""Synthetic data generation for routing convergence risk experiments."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic scenario generation."""
    n_samples: int = 1000
    random_seed: int = 42

def generate_synthetic_scenarios(config: GeneratorConfig) -> pd.DataFrame:
    """Generate synthetic routing-failure scenarios."""
    rng = np.random.default_rng(config.random_seed)
    n = config.n_samples
    n_switches = rng.integers(64, 513, size=n)
    topology_density = rng.uniform(0.12, 0.42, size=n)
    n_links = (n_switches * rng.uniform(3.0, 6.5, size=n) * topology_density).astype(int)
    n_links = np.maximum(n_links, n_switches)
    avg_link_utilization = rng.beta(4, 3, size=n)
    redundancy_score = rng.uniform(0.35, 0.95, size=n)
    failed_links = rng.poisson(lam=np.maximum(1.0, n_links * rng.uniform(0.005, 0.035, size=n)))
    failed_links = np.minimum(failed_links, np.maximum(1, (n_links * 0.18).astype(int)))
    failed_switches = rng.poisson(lam=np.maximum(0.2, n_switches * rng.uniform(0.002, 0.018, size=n)))
    failed_switches = np.minimum(failed_switches, np.maximum(1, (n_switches * 0.12).astype(int)))
    failure_locality = rng.beta(2.2, 4.0, size=n)
    route_update_volume = failed_links * rng.uniform(30, 90, size=n) + failed_switches * rng.uniform(180, 420, size=n) + n_switches * avg_link_utilization * rng.uniform(0.8, 2.2, size=n)
    failure_severity = failed_links / np.maximum(n_links, 1) + 1.8 * failed_switches / np.maximum(n_switches, 1) + 0.8 * failure_locality
    noise = rng.normal(0, 12, size=n)
    convergence_time_ms = 35 + 0.06 * n_switches + 0.025 * route_update_volume + 210 * failure_severity + 80 * avg_link_utilization - 65 * redundancy_score + 55 * avg_link_utilization * failure_locality + noise
    convergence_time_ms = np.clip(convergence_time_ms, 10, None)
    df = pd.DataFrame({
        'n_switches': n_switches,
        'n_links': n_links,
        'topology_density': topology_density,
        'failed_links': failed_links,
        'failed_switches': failed_switches,
        'avg_link_utilization': avg_link_utilization,
        'route_update_volume': route_update_volume,
        'redundancy_score': redundancy_score,
        'failure_locality': failure_locality,
        'failure_severity': failure_severity,
        'convergence_time_ms': convergence_time_ms,
    })
    threshold = df['convergence_time_ms'].quantile(0.75)
    df['slow_convergence'] = (df['convergence_time_ms'] >= threshold).astype(int)
    return df

if __name__ == '__main__':
    print(generate_synthetic_scenarios(GeneratorConfig()).head())
