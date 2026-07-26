# HGSOC Survival Models — Project Layout

Extracted from `HGSOC_12_features_full_models.ipynb` into a reusable
Streamlit app + training scripts.

```
project/
  app.py                 # Streamlit UI
  predict.py              # all prediction logic + DeepSurv architecture
  preprocessing.py        # constants, encoding maps, imputer/scaler/encoder builders
  requirements.txt
  models/                 # created by the train/ scripts
      rsf.pkl
      gbs.pkl
      deepsurv.pt
      preprocessing.pkl    # fitted median imputer (shared by all 3 models)
  train/
      train_rsf.py
      train_gbs.py
      train_deepsurv.py
```

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Train the models

Run each script once, pointing `--data` at your Excel file
(`Matched_TCGA_Clinical_Expression_Methylation_clean.xlsx`). Each script
prints its held-out test C-index and writes its artifact into `models/`.

```bash
python train/train_rsf.py --data /path/to/Matched_TCGA_..._clean.xlsx
python train/train_gbs.py --data /path/to/Matched_TCGA_..._clean.xlsx
python train/train_deepsurv.py --data /path/to/Matched_TCGA_..._clean.xlsx --epochs 1000
```

This creates:
- `models/rsf.pkl` — fitted RSF pipeline (preprocessing + model)
- `models/gbs.pkl` — fitted Gradient Boosting Survival pipeline
- `models/deepsurv.pt` — DeepSurv weights + its fitted (scaled) preprocessor
- `models/preprocessing.pkl` — the shared median imputer used before every model

You can run the three scripts in any order; each rewrites
`preprocessing.pkl` with an identical imputer (same data, same
`strategy="median"`), so there is no conflict.

## 3. Run the app

```bash
streamlit run app.py
```

Fill in the clinical variables and the 12 molecular features, choose which
model(s) to run in the sidebar, and click **Predict risk**. A higher score
means a higher predicted risk of recurrence/progression (same convention as
in the notebook).

## Notes / things carried over intentionally from the notebook

- The 12-feature molecular panel, clinical variable list, and all
  categorical-to-numeric maps (`GRADE`, `OS_STATUS`, `DFS_STATUS`,
  `CLINICAL_STAGE`, `ICD_10`, `RACE`) live in `preprocessing.py` and are
  identical to the notebook.
- Numeric imputation is `SimpleImputer(strategy="median")`, fit once on the
  full feature set (before the train/test split), exactly as in the
  notebook.
- RSF uses an unscaled `ColumnTransformer` (`VarianceThreshold` + one-hot);
  GBS and DeepSurv share the same scaled `ColumnTransformer`
  (`VarianceThreshold` + `StandardScaler` + one-hot).
- Model hyperparameters (RSF: `n_estimators=59`; GBS: `n_estimators=895,
  learning_rate=0.05, max_depth=3`; DeepSurv: 64→32→1 SELU network,
  `AlphaDropout(0.5)`, Cox partial-likelihood loss with L1 penalty on the
  first layer) are unchanged from the notebook.
- The notebook's visualization cells (permutation importance, Kaplan–Meier
  plots, model comparison chart) were **not** ported — they're exploratory
  outputs, not part of the prediction path used by `app.py`. Say the word
  if you'd like those turned into a `notebooks/` or `reports/` script too.
