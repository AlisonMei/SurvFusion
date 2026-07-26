"""
app.py
======
Streamlit front-end for the HGSOC 12-feature survival models.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from preprocessing import (
    CLINICAL_CATEGORICAL,
    CLINICAL_NUMERIC,
    FEATURES_12,
    FEATURE_LABELS,
    GRADE_MAP,
    RACE_MAP,
    STAGE_MAP,
)
from predict import predict_all_with_percentile

st.set_page_config(page_title="HGSOC Survival Risk", layout="wide")

st.title("HGSOC Recurrence Risk — 12-Feature Molecular Panel")
st.caption(
    "Enter a patient's clinical variables and the 12 fixed molecular "
    "features (methylation beta-values and gene expression values) to get "
    "a disease-free-survival risk score from each trained model."
)

MODEL_LABELS = {
    "rsf": "Random Survival Forest",
    "gbs": "Gradient Boosting Survival",
    "deepsurv": "DeepSurv",
}

with st.sidebar:
    st.header("Models to run")
    selected_models = [
        name for name, label in MODEL_LABELS.items()
        if st.checkbox(label, value=True, key=f"chk_{name}")
    ]
    st.markdown("---")
    st.caption(
        "A HIGHER risk score means a HIGHER predicted risk of "
        "recurrence/progression."
    )

st.subheader("Clinical variables")
col1, col2, col3, col4 = st.columns(4)
with col1:
    age = st.number_input("AGE", min_value=18, max_value=100, value=60)
with col2:
    grade_label = st.selectbox("GRADE", list(GRADE_MAP.keys()), index=2)
with col3:
    stage_label = st.selectbox("CLINICAL_STAGE", list(STAGE_MAP.keys()), index=3)
with col4:
    race_label = st.selectbox("RACE", list(RACE_MAP.keys()), index=0)

col5, col6, col7 = st.columns(3)
with col5:
    primary_site = st.text_input("PRIMARY_SITE", value="Ovary")
with col6:
    tumor_status = st.text_input("TUMOR_STATUS", value="WITH TUMOR")
with col7:
    tumor_tissue_site = st.text_input("TUMOR_TISSUE_SITE", value="Ovary")

st.subheader("Molecular panel (12 fixed features)")
st.caption("Methylation features (cg…) are beta-values in [0, 1]; gene-expression features (ENSG…) are normalized expression values.")

molecular_values = {}
mol_cols = st.columns(3)
for i, feature in enumerate(FEATURES_12):
    with mol_cols[i % 3]:
        label = FEATURE_LABELS.get(feature, feature)
        default = 0.5 if feature.startswith("cg") else 5.0
        molecular_values[feature] = st.number_input(
            label, value=default, format="%.4f", key=f"feat_{feature}"
        )

st.markdown("---")

if st.button("Predict risk", type="primary"):
    if not selected_models:
        st.warning("Select at least one model in the sidebar.")
    else:
        patient = {
            **molecular_values,
            "AGE": age,
            "CLINICAL_STAGE": STAGE_MAP[stage_label],
            "GRADE": GRADE_MAP[grade_label],
            "RACE": RACE_MAP[race_label],
            "PRIMARY_SITE": primary_site,
            "TUMOR_STATUS": tumor_status,
            "TUMOR_TISSUE_SITE": tumor_tissue_site,
        }

        try:
            results = predict_all_with_percentile(patient)
        except FileNotFoundError as exc:
            st.error(str(exc))
            results = {}

        results = {k: v for k, v in results.items() if k in selected_models}

        if not results:
            st.error(
                "No trained model artifacts found. Run the scripts in "
                "train/ first (train_rsf.py, train_gbs.py, train_deepsurv.py)."
            )
        else:
            st.subheader("Risk percentile (comparable across models)")
            st.caption(
                "Where this patient falls relative to the training population, "
                "according to each model. 100 = highest risk seen in training; "
                "0 = lowest. Unlike the raw scores below, these percentiles "
                "CAN be compared across models."
            )
            pct_df = pd.DataFrame([
                {"Model": MODEL_LABELS[name], "Risk percentile": vals["percentile"]}
                for name, vals in results.items()
            ]).sort_values("Risk percentile", ascending=False)

            st.dataframe(
                pct_df.style.format({"Risk percentile": "{:.1f}"}),
                hide_index=True, use_container_width=True,
            )
            st.bar_chart(pct_df.set_index("Model"), y_label="Percentile (0-100)")

            with st.expander("Raw model scores (NOT comparable across models)"):
                st.caption(
                    "RSF = cumulative hazard summary; GBS/DeepSurv = log relative "
                    "risk. Different scales — only compare a model's score to "
                    "itself, e.g. across two patients."
                )
                raw_df = pd.DataFrame([
                    {"Model": MODEL_LABELS[name], "Raw score": vals["raw"]}
                    for name, vals in results.items()
                ])
                st.dataframe(raw_df, hide_index=True, use_container_width=True)
