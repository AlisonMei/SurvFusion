"""
predict.py
==========
All prediction logic lives here:
  - the DeepSurv network architecture (shared with train/train_deepsurv.py)
  - loading the three fitted models + the fitted preprocessing objects
  - a single `predict(patient, model_name)` entry point used by app.py

Run this file directly for a quick smoke test:
    python predict.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Literal

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from preprocessing import (
    CLINICAL_CATEGORICAL,
    CLINICAL_NUMERIC,
    FEATURES_12,
    combine_numeric_categorical,
    percentile_of_score,
)

MODELS_DIR = Path(__file__).parent / "models"

ModelName = Literal["rsf", "gbs", "deepsurv"]


# --------------------------------------------------------------------------
# DeepSurv architecture (must match train/train_deepsurv.py exactly)
# --------------------------------------------------------------------------

class DeepSurv(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.SELU(),
            nn.AlphaDropout(p=0.5),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.SELU(),
            nn.AlphaDropout(p=0.5),

            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)


def cox_ph_loss(log_h: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    risk_set = torch.logcumsumexp(log_h, dim=0)
    return -torch.sum((log_h - risk_set) * events) / torch.clamp(torch.sum(events), min=1e-7)


# --------------------------------------------------------------------------
# Loading artifacts
# --------------------------------------------------------------------------

class ModelBundle:
    """Holds every fitted object needed to go from raw patient input to a
    risk score, for all three models.
    """

    def __init__(self, models_dir: Path = MODELS_DIR):
        preproc_path = models_dir / "preprocessing.pkl"
        if not preproc_path.exists():
            raise FileNotFoundError(
                f"{preproc_path} not found. Run the three scripts in train/ first."
            )
        bundle = joblib.load(preproc_path)
        self.imputer = bundle["imputer"]

        rsf_path = models_dir / "rsf.pkl"
        gbs_path = models_dir / "gbs.pkl"
        deepsurv_path = models_dir / "deepsurv.pt"

        self.rsf_pipeline = None
        self.rsf_train_scores = None
        if rsf_path.exists():
            rsf_bundle = joblib.load(rsf_path)
            self.rsf_pipeline = rsf_bundle["pipeline"]
            self.rsf_train_scores = rsf_bundle.get("train_risk_scores")

        self.gbs_pipeline = None
        self.gbs_train_scores = None
        if gbs_path.exists():
            gbs_bundle = joblib.load(gbs_path)
            self.gbs_pipeline = gbs_bundle["pipeline"]
            self.gbs_train_scores = gbs_bundle.get("train_risk_scores")

        self.deepsurv_model = None
        self.deepsurv_preprocessor = None
        self.deepsurv_train_scores = None
        if deepsurv_path.exists():
            # weights_only=False is required because the checkpoint also
            # stores the fitted sklearn ColumnTransformer (not just tensors).
            # This is safe here because the file is one we generated
            # ourselves via train/train_deepsurv.py.
            checkpoint = torch.load(deepsurv_path, map_location="cpu", weights_only=False)
            self.deepsurv_preprocessor = checkpoint["preprocessor"]
            self.deepsurv_train_scores = checkpoint.get("train_risk_scores")
            model = DeepSurv(input_dim=checkpoint["input_dim"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            self.deepsurv_model = model


_bundle: ModelBundle | None = None


def get_bundle() -> ModelBundle:
    """Lazily load and cache all model artifacts."""
    global _bundle
    if _bundle is None:
        _bundle = ModelBundle()
    return _bundle


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------

def _patient_to_dataframe(patient: Dict) -> pd.DataFrame:
    """Turn a single patient dict (feature name -> value) into the one-row
    DataFrame expected by the preprocessing pipeline.
    """
    required = FEATURES_12 + CLINICAL_NUMERIC + CLINICAL_CATEGORICAL
    missing = [c for c in required if c not in patient]
    if missing:
        raise KeyError(f"Missing patient fields: {missing}")
    return pd.DataFrame([{col: patient[col] for col in required}])


def predict(patient: Dict, model_name: ModelName) -> float:
    """Return a risk score for a single patient using the requested model.

    A HIGHER score means HIGHER predicted risk of recurrence/progression,
    consistent with the training notebook's convention.
    """
    bundle = get_bundle()
    X_raw = _patient_to_dataframe(patient)

    X_num, _ = _impute_with_fitted(X_raw, bundle.imputer)
    X_combined = combine_numeric_categorical(X_num, X_raw)

    if model_name == "rsf":
        if bundle.rsf_pipeline is None:
            raise FileNotFoundError("models/rsf.pkl not found. Run train/train_rsf.py first.")
        return float(bundle.rsf_pipeline.predict(X_combined)[0])

    if model_name == "gbs":
        if bundle.gbs_pipeline is None:
            raise FileNotFoundError("models/gbs.pkl not found. Run train/train_gbs.py first.")
        return float(bundle.gbs_pipeline.predict(X_combined)[0])

    if model_name == "deepsurv":
        if bundle.deepsurv_model is None:
            raise FileNotFoundError("models/deepsurv.pt not found. Run train/train_deepsurv.py first.")
        X_processed = bundle.deepsurv_preprocessor.transform(X_combined)
        if hasattr(X_processed, "toarray"):
            X_processed = X_processed.toarray()
        X_processed = np.asarray(X_processed, dtype=np.float32)
        with torch.no_grad():
            tensor = torch.tensor(X_processed, dtype=torch.float32)
            risk = bundle.deepsurv_model(tensor).reshape(-1).cpu().numpy()
        return float(risk[0])

    raise ValueError(f"Unknown model_name: {model_name!r}. Use 'rsf', 'gbs', or 'deepsurv'.")


def predict_all(patient: Dict) -> Dict[str, float]:
    """Convenience helper: run every available model and return a dict of
    {model_name: risk_score}. Models whose artifact file is missing are
    silently skipped.

    NOTE: the raw scores returned here are NOT comparable across models
    (different scales/definitions). Use predict_all_with_percentile() if
    you need a cross-model comparison.
    """
    results = {}
    for name in ("rsf", "gbs", "deepsurv"):
        try:
            results[name] = predict(patient, name)
        except FileNotFoundError:
            continue
    return results


def predict_all_with_percentile(patient: Dict) -> Dict[str, Dict[str, float]]:
    """Run every available model and return, for each one, both the raw
    score AND a percentile (0-100) relative to that model's own training
    population. Percentiles ARE comparable across models; raw scores are not.

    Returns:
        {
          "rsf":      {"raw": ..., "percentile": ...},
          "gbs":      {"raw": ..., "percentile": ...},
          "deepsurv": {"raw": ..., "percentile": ...},
        }
    (only models whose artifact file exists are included)
    """
    bundle = get_bundle()
    train_scores_by_model = {
        "rsf": bundle.rsf_train_scores,
        "gbs": bundle.gbs_train_scores,
        "deepsurv": bundle.deepsurv_train_scores,
    }

    results = {}
    for name in ("rsf", "gbs", "deepsurv"):
        try:
            raw = predict(patient, name)
        except FileNotFoundError:
            continue

        train_scores = train_scores_by_model[name]
        pct = (
            percentile_of_score(train_scores, raw)
            if train_scores is not None
            else float("nan")
        )
        results[name] = {"raw": raw, "percentile": pct}

    return results


def _impute_with_fitted(X_raw: pd.DataFrame, imputer):
    """Small local wrapper so predict.py does not need to import
    preprocessing.impute_numeric's training-only branch logic.
    """
    from preprocessing import impute_numeric
    return impute_numeric(X_raw, imputer=imputer)


if __name__ == "__main__":
    # Minimal smoke test with an arbitrary (fake) patient. Replace with a
    # real patient's values to sanity-check predictions after training.
    example_patient = {
        **{f: 0.0 for f in FEATURES_12},
        "AGE": 60,
        "CLINICAL_STAGE": 3,
        "GRADE": 3,
        "RACE": 1,
        "PRIMARY_SITE": "Ovary",
        "TUMOR_STATUS": "WITH TUMOR",
        "TUMOR_TISSUE_SITE": "Ovary",
    }
    print("Raw scores (NOT comparable across models):")
    print(predict_all(example_patient))
    print("\nRaw + percentile (percentile IS comparable across models):")
    print(predict_all_with_percentile(example_patient))
