"""
train/train_rsf.py
===================
Trains the Random Survival Forest on the fixed 12-feature + clinical panel
and saves the fitted pipeline to models/rsf.pkl.

Usage:
    python train/train_rsf.py --data path/to/Matched_TCGA_..._clean.xlsx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv
from sklearn.pipeline import Pipeline

# Allow running as `python train/train_rsf.py` from the project root.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from preprocessing import (
    build_column_transformer,
    check_missingness,
    combine_numeric_categorical,
    engineer_features,
    impute_numeric,
    load_raw_data,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def c_index_from_risk(events, durations, risk_scores) -> float:
    """C-index where a larger score represents a higher event risk."""
    return float(concordance_index_censored(
        np.asarray(events, dtype=bool),
        np.asarray(durations, dtype=float),
        np.asarray(risk_scores, dtype=float),
    )[0])


def main(data_path: Path) -> None:
    MODELS_DIR.mkdir(exist_ok=True)

    df = load_raw_data(data_path)
    X, y, df_model = engineer_features(df)
    check_missingness(X)

    X_num, imputer = impute_numeric(X)
    X_combined = combine_numeric_categorical(X_num, X)

    all_events = df_model["DFS_STATUS"].astype(int).to_numpy()
    all_durations = df_model["DFS_MONTHS"].astype(float).to_numpy()
    all_indices = np.arange(len(X_combined))

    train_idx, test_idx = train_test_split(
        all_indices, test_size=0.2, random_state=42, stratify=all_events,
    )

    X_train, X_test = X_combined.iloc[train_idx], X_combined.iloc[test_idx]
    train_events, test_events = all_events[train_idx], all_events[test_idx]
    train_durations, test_durations = all_durations[train_idx], all_durations[test_idx]

    y_train = Surv.from_arrays(event=train_events.astype(bool), time=train_durations.astype(float))

    preprocessor_rsf = build_column_transformer(scale=False)
    pipeline_rsf = Pipeline([
        ("preprocessor", preprocessor_rsf),
        ("rsf", RandomSurvivalForest(
            n_estimators=59,
            min_samples_split=10,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    pipeline_rsf.fit(X_train, y_train)
    risk_scores = pipeline_rsf.predict(X_test)
    c_index = c_index_from_risk(test_events, test_durations, risk_scores)

    if not np.isfinite(c_index):
        raise RuntimeError("RSF returned a non-finite C-index.")

    print(f"Random Survival Forest test C-index: {c_index:.4f}")

    # Training-set risk score distribution, used later to convert a new
    # patient's raw score into a percentile (see preprocessing.percentile_of_score).
    train_risk_scores = pipeline_rsf.predict(X_train)

    joblib.dump({
        "pipeline": pipeline_rsf,
        "c_index": c_index,
        "train_risk_scores": train_risk_scores,
    }, MODELS_DIR / "rsf.pkl")

    # Shared imputer used by predict.py for every model.
    joblib.dump({"imputer": imputer}, MODELS_DIR / "preprocessing.pkl")

    print(f"Saved: {MODELS_DIR / 'rsf.pkl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("Matched_TCGA_Clinical_Expression_Methylation_clean.xlsx"),
        help="Path to the matched clinical/expression/methylation Excel file.",
    )
    args = parser.parse_args()
    main(args.data)
