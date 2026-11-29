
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
from pathlib import Path
import pandas as pd

def test_holdout_predictions_exist_and_are_valid():
    """Verify that holdout predictions are generated correctly."""

    predictions_path = Path("predictions/holdout_predictions.csv")

    assert predictions_path.exists(), "Holdout predictions file is missing"

    predictions = pd.read_csv(predictions_path)

    assert not predictions.empty, "Holdout predictions are empty"
    assert len(predictions.columns) > 0, "Prediction columns are missing"
import yaml

def test_findings_yaml_is_valid():
    """Verify that findings YAML exists and contains valid data."""

    findings_path = Path("findings.yaml")

    assert findings_path.exists(), "Findings YAML file is missing"

    with findings_path.open("r", encoding="utf-8") as file:
        findings = yaml.safe_load(file)

    assert isinstance(findings, dict), "Findings must be a YAML mapping"
    assert findings, "Findings YAML must not be empty"
