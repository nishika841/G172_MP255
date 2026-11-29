
"""Unit tests for Stage 4 monitoring, retraining, and holdout artifacts."""

import numpy as np
from src.mp255.monitoring import compute_psi

def test_psi_computation_detects_drift():
    """Verify that compute_psi detects significant distribution drift."""

    np.random.seed(42)

    expected = np.random.normal(loc=10.0, scale=2.0, size=500)

    same_dist = np.random.normal(loc=10.0, scale=2.0, size=500)
    psi_low = compute_psi(expected, same_dist)

    assert psi_low < 0.1, f"Expected low PSI, got {psi_low}"

    drifted = np.random.normal(loc=30.0, scale=2.0, size=500)
    psi_high = compute_psi(expected, drifted)

    assert psi_high > 0.25, f"Expected high PSI, got {psi_high}"
