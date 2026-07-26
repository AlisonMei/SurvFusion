"""
preprocessing.py
================
Shared data-loading, feature-engineering, and preprocessing logic used by
every training script (train/train_rsf.py, train/train_gbs.py,
train/train_deepsurv.py) and by predict.py at inference time.

Keeping this logic in one place guarantees that the exact same
encoding / imputation / scaling is applied during training and during
prediction, so the Streamlit app (app.py) never drifts from the models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------
# Fixed panel definitions (must stay identical to the original notebook)
# --------------------------------------------------------------------------

FEATURES_12 = [
    "cg13904493",
    "ENSG00000137393.10",
    "cg22854223",
    "cg07172280",
    "ENSG00000140105.18",
    "cg11250058",
    "cg22025233",
    "cg06495347",
    "ENSG00000276180.1",
    "ENSG00000227196.1",
    "ENSG00000211749.1",
    "ENSG00000211933.2",
]

CLINICAL_NUMERIC = [
    "AGE",
    "CLINICAL_STAGE",
    "GRADE",
    "RACE",
]

CLINICAL_CATEGORICAL = [
    "PRIMARY_SITE",
    "TUMOR_STATUS",
    "TUMOR_TISSUE_SITE",
]

TARGET = "DFS_MONTHS"
EVENT_COL = "DFS_STATUS"

# Human-readable labels for the app / plots.
FEATURE_LABELS = {
    "cg13904493": "cg13904493 · MAP3K21/MLK4",
    "ENSG00000137393.10": "ENSG00000137393.10 · RNF144B",
    "cg22854223": "cg22854223 · CD82 methylation",
    "cg07172280": "cg07172280 · DPP7",
    "ENSG00000140105.18": "ENSG00000140105.18",
    "cg11250058": "cg11250058 · RAPH1",
    "cg22025233": "cg22025233 · CYP2W1",
    "cg06495347": "cg06495347 · SUOX",
    "ENSG00000276180.1": "ENSG00000276180.1",
    "ENSG00000227196.1": "ENSG00000227196.1",
    "ENSG00000211749.1": "ENSG00000211749.1",
    "ENSG00000211933.2": "ENSG00000211933.2",
}

# --------------------------------------------------------------------------
# Categorical -> numeric encoding maps (same values as the notebook)
# --------------------------------------------------------------------------

GRADE_MAP = {"G1": 1, "G2": 2, "G3": 3, "G4": 4, "GB": 5, "GX": 0}
OS_STATUS_MAP = {"0:LIVING": 0, "1:DECEASED": 1}
DFS_STATUS_MAP = {"0:DiseaseFree": 0, "1:Recurred/Progressed": 1}
STAGE_MAP = {
    "Stage IIA": 1,
    "Stage IIB": 2,
    "Stage IIC": 3,
    "Stage IIIA": 4,
    "Stage IIIB": 5,
    "Stage IIIC": 6,
    "Stage IV": 7,
}
ICD_MAP = {"C48.1": 1, "C48.2": 2, "C56.9": 3}
RACE_MAP = {
    "WHITE": 1,
    "BLACK OR AFRICAN AMERICAN": 2,
    "ASIAN": 3,
    "AMERICAN INDIAN OR ALASKA NATIVE": 4,
}

COLS_TO_DROP = [
    "METHOD_OF_INITIAL_SAMPLE_PROCUREMENT", "ICD_O_3_SITE", "SAMPLE_COUNT",
    "SAMPLE_TYPE", "HISTORY_NEOADJUVANT_TRTYN", "ICD_O_3_HISTOLOGY",
    "INFORMED_CONSENT_VERIFIED", "INITIAL_PATHOLOGIC_DX_YEAR",
    "PATHOLOGY_REPORT_FILE_NAME", "OTHER_PATIENT_ID", "OTHER_SAMPLE_ID",
    "PATHOLOGY_REPORT_UUID", "DFS_STATUS", "OS_STATUS", "Patient_ID",
    "Matched_Sample4", "Expression_Sample_ID", "Methylation_Sample_ID",
    "CASE_ID", "OS_MONTHS",
]


# --------------------------------------------------------------------------
# 1. Raw data loading
# --------------------------------------------------------------------------

def load_raw_data(file_path: Path) -> pd.DataFrame:
    """Load and merge the Clinical / GeneExpression / Methylation sheets.

    Mirrors the original notebook: the two "wide" molecular sheets are
    transposed so that one row = one patient, then inner-joined onto the
    clinical table on ``Patient_ID``.
    """
    file_path = Path(file_path)
    with pd.ExcelFile(file_path) as xls:
        df_clin = pd.read_excel(xls, sheet_name="Clinical_Matched")
        df_gene = pd.read_excel(xls, sheet_name="GeneExpression_Matched")
        df_meth = pd.read_excel(xls, sheet_name="TumorMethylation_Matched")

    df_gene_t = df_gene.T
    df_gene_t.columns = df_gene_t.iloc[0]
    df_gene_t = df_gene_t.iloc[1:]
    df_gene_t.index.name = "Patient_ID"
    df_gene_t = df_gene_t.reset_index()

    df_meth_t = df_meth.T
    df_meth_t.columns = df_meth_t.iloc[0]
    df_meth_t = df_meth_t.iloc[1:]
    df_meth_t.index.name = "Patient_ID"
    df_meth_t = df_meth_t.reset_index()

    df_merged = (
        df_clin
        .merge(df_gene_t, on="Patient_ID", how="inner")
        .merge(df_meth_t, on="Patient_ID", how="inner")
    )

    # Drop the first 5 identifier/bookkeeping columns, exactly like the notebook.
    df = df_merged.iloc[:, 5:].copy()
    return df


# --------------------------------------------------------------------------
# 2. Feature engineering (encoding + dtype coercion + column selection)
# --------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Apply the same cleaning/encoding steps as the notebook and return
    (X, y, df_model) restricted to the fixed 12-feature + clinical panel,
    keeping only rows with a valid outcome.
    """
    df = df.copy()

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").clip(upper=5 * 12)

    df["GRADE"] = df["GRADE"].replace(GRADE_MAP).infer_objects(copy=False)
    df["OS_STATUS"] = df["OS_STATUS"].replace(OS_STATUS_MAP).infer_objects(copy=False)
    df["DFS_STATUS"] = df["DFS_STATUS"].replace(DFS_STATUS_MAP).infer_objects(copy=False)
    df["CLINICAL_STAGE"] = df["CLINICAL_STAGE"].replace(STAGE_MAP).infer_objects(copy=False)
    df["ICD_10"] = df["ICD_10"].replace(ICD_MAP).infer_objects(copy=False)
    df["RACE"] = df["RACE"].replace(RACE_MAP).infer_objects(copy=False)

    X_all = df.drop(columns=[TARGET] + COLS_TO_DROP, errors="ignore")

    # Gene-expression columns: handle possible European decimal formatting.
    gene_cols = [c for c in X_all.columns if c.startswith("ENSG")]
    for col in gene_cols:
        if not pd.api.types.is_numeric_dtype(X_all[col]):
            X_all[col] = (
                X_all[col]
                .astype(str)
                .str.replace(".", "", regex=False)
                .str.replace(",", ".", regex=False)
            )
        X_all[col] = pd.to_numeric(X_all[col], errors="coerce")

    # Methylation columns.
    meth_cols = [c for c in X_all.columns if c.startswith("cg")]
    X_all[meth_cols] = X_all[meth_cols].apply(pd.to_numeric, errors="coerce")

    # Numeric clinical variables.
    for col in CLINICAL_NUMERIC:
        X_all[col] = pd.to_numeric(X_all[col], errors="coerce")

    required_features = FEATURES_12 + CLINICAL_NUMERIC + CLINICAL_CATEGORICAL
    missing_features = [c for c in required_features if c not in X_all.columns]
    if missing_features:
        raise KeyError(
            "The following required 12-feature or clinical columns are missing: "
            + ", ".join(missing_features)
        )

    X = X_all[required_features].copy()
    y = df[TARGET]

    valid_outcome = y.notna() & df[EVENT_COL].notna() & (y > 0)
    X = X.loc[valid_outcome].copy()
    y = y.loc[valid_outcome].copy()
    df_model = df.loc[valid_outcome].copy()

    return X, y, df_model


def check_missingness(X: pd.DataFrame, threshold: float = 0.10) -> None:
    """Raise if any required column has >= `threshold` fraction missing."""
    missing_fraction = X.isna().mean()
    too_missing = missing_fraction[missing_fraction >= threshold]
    if len(too_missing) > 0:
        raise ValueError(
            f"Required model columns have at least {threshold:.0%} missing values:\n"
            + too_missing.to_string()
        )


# --------------------------------------------------------------------------
# 3. Imputation
# --------------------------------------------------------------------------

def impute_numeric(
    X: pd.DataFrame,
    imputer: Optional[SimpleImputer] = None,
) -> Tuple[pd.DataFrame, SimpleImputer]:
    """Median-impute FEATURES_12 + CLINICAL_NUMERIC.

    Pass a previously-fitted `imputer` at inference time; a new one is
    fitted (on `X`) when `imputer` is None (training time).
    """
    numeric_cols = FEATURES_12 + CLINICAL_NUMERIC
    X_num = X[numeric_cols].copy()

    if imputer is None:
        imputer = SimpleImputer(strategy="median")
        values = imputer.fit_transform(X_num)
    else:
        values = imputer.transform(X_num)

    X_num_imputed = pd.DataFrame(values, columns=numeric_cols, index=X_num.index)
    return X_num_imputed, imputer


# --------------------------------------------------------------------------
# 4. Column transformer builders
# --------------------------------------------------------------------------

def build_column_transformer(scale: bool) -> ColumnTransformer:
    """Build the (unfitted) ColumnTransformer used before every model.

    scale=False -> used for Random Survival Forest (tree model, no scaling
                   needed, matches the original notebook).
    scale=True  -> used for Gradient Boosting Survival Analysis and for
                   DeepSurv (both need standardized numeric inputs).
    """
    numeric_cols = FEATURES_12 + CLINICAL_NUMERIC

    if scale:
        numeric_pipeline = Pipeline([
            ("variance", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
        ])
    else:
        numeric_pipeline = Pipeline([
            ("variance", VarianceThreshold(threshold=0.0)),
        ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CLINICAL_CATEGORICAL),
    ])


def combine_numeric_categorical(X_num: pd.DataFrame, X_cat: pd.DataFrame) -> pd.DataFrame:
    """Concatenate imputed numeric columns with the raw categorical columns,
    in the column order expected by build_column_transformer.
    """
    return pd.concat([X_num[FEATURES_12 + CLINICAL_NUMERIC], X_cat[CLINICAL_CATEGORICAL]], axis=1)


# --------------------------------------------------------------------------
# 5. Cross-model risk comparison
# --------------------------------------------------------------------------
#
# RSF, GBS, and DeepSurv each output risk scores on their own scale (RSF:
# cumulative hazard summary; GBS/DeepSurv: log relative risk). The raw
# numbers are NOT comparable across models. To compare them, we convert
# each model's raw score into a percentile relative to that same model's
# scores on the training population: "this patient scores higher than X%
# of the training patients, according to this model." Percentiles (0-100)
# ARE comparable across models.

def percentile_of_score(reference_scores: np.ndarray, value: float) -> float:
    """Return the percentage of `reference_scores` that are <= `value`."""
    reference_scores = np.asarray(reference_scores, dtype=float)
    if len(reference_scores) == 0:
        return float("nan")
    return float(np.mean(reference_scores <= value) * 100.0)
