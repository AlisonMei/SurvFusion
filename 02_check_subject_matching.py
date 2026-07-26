# HGSOC Data Preparation Pipeline

This folder contains the data-preparation steps used before training the
HGSOC survival models in SurvFusion. It converts the original RDS objects,
checks subject identifiers across TCGA and GEO files, creates a matched TCGA
multi-omics workbook, summarizes clinical variables, and optionally produces
a mean-imputed complete-case workbook.

The scripts are organized separately from the raw and generated data so that
the code can be uploaded to GitHub without uploading study data.

## Project layout

```text
data_preparation/
  README.md
  requirements.txt
  scripts/
      01_export_rds_to_csv.R
      02_check_subject_matching.py
      03_build_matched_tcga_workbook.py
      04_summarize_clinical_data.py
      05_impute_and_clean_workbook.py
  run_windows/
      install_python_dependencies.bat
      run_01_export_rds_to_csv.bat
      run_02_subject_matching_qc.bat
      run_03_build_matched_workbook.bat
      run_04_clinical_summary.bat
      run_05_impute_and_clean.bat
      run_tcga_pipeline.bat
  data/
      raw_rds/           # local RDS input files; not committed
      exported_csv/      # CSV files created in step 1; not committed
      processed/         # matched and cleaned workbooks; not committed
  outputs/
      matching_qc/       # subject-matching reports; not committed
      reports/           # clinical summaries and patient-ID lists; not committed
```

## Pipeline overview

```text
Six source RDS objects
        |
        v
01_export_rds_to_csv.R
        |
        +-----------------------> six exported CSV files
                                      |
                         +------------+-------------+
                         |                          |
                         v                          v
          02_check_subject_matching.py   03_build_matched_tcga_workbook.py
          optional six-file QC           TCGA clinical + expression + tumor methylation
                         |                          |
                         v                          v
                 matching reports        matched three-sheet TCGA workbook
                                                    |
                                  +-----------------+------------------+
                                  |                                    |
                                  v                                    v
                    04_summarize_clinical_data.py    05_impute_and_clean_workbook.py
                    pre-imputation summary           exploratory mean imputation and
                                                     complete-case cleaning
```

Step 2 is a quality-control step. It does not create the model input workbook
and it does not modify the source files. It checks identifiers across all six
TCGA and GEO CSV files. If only the three TCGA model-development files are
available, step 2 can be skipped.

## 1. Export the RDS objects to CSV

Place the following files in `data/raw_rds/`:

```text
ClinicalDataCBioportal.rds
dataMetTCGAhealthy.rds
dataMetTCGAtumoral.rds
GeneExpressionDataTCGA.rds
GEOGeneExpressionData.rds
GeomethylationBetaValuesData.rds
```

Run from the `data_preparation` folder:

```bash
Rscript scripts/01_export_rds_to_csv.R
```

The script creates these files in `data/exported_csv/`:

```text
ClinicalDataCBioportal.csv
dataMetTCGAhealthy_methylation_matrix.csv
dataMetTCGAtumoral_methylation_matrix.csv
GeneExpressionDataTCGA_matrix.csv
GeoGeneExpressionData_matrix.csv
GeomethylationBetavalues_matrix.csv
```

Matrix and data-frame RDS objects are supported directly. If an object is a
`SummarizedExperiment`, install the Bioconductor package first:

```r
if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager")
}
BiocManager::install("SummarizedExperiment")
```

## 2. Check subject matching across six CSV files

Run:

```bash
python scripts/02_check_subject_matching.py
```

This script reads identifiers only and avoids loading the complete omics
matrices into memory. It recognizes TCGA participant and sample barcodes,
AOCS identifiers, MAOC/MMAY/MWMH/MMAC identifiers, and GSM accessions.

Results are written to `outputs/matching_qc/`:

```text
summary.txt
file_summary.csv
tcga_presence_matrix.csv
tcga_main_three_way_matched.csv
tcga_strict_same_sample4.csv
tcga_paired_tumor_normal.csv
geo_presence_matrix.csv
geo_expression_methylation_matched.csv
pairwise_overlap.csv
duplicate_or_multiple_samples.csv
unresolved_gsm.csv
```

When a GEO file contains only GSM accessions, an optional mapping file can be
placed at `data/exported_csv/geo_gsm_mapping.csv`. Use the provided template as
a starting point:

```text
GSM_ID,Patient_ID
GSM6411618,AOCS-001
```

## 3. Build the matched TCGA workbook

This step uses only:

```text
ClinicalDataCBioportal.csv
GeneExpressionDataTCGA_matrix.csv
dataMetTCGAtumoral_methylation_matrix.csv
```

Run:

```bash
python scripts/03_build_matched_tcga_workbook.py
```

The default matching rules are:

1. Clinical data are matched at TCGA participant level, such as
   `TCGA-XX-YYYY`.
2. Expression and tumor methylation are matched using the same four-block
   sample code, such as `TCGA-XX-YYYY-01A`.
3. Only patients present in all three files are retained.
4. Primary solid tumor samples, sample type `01`, are prioritized when more
   than one candidate is present.

The output is:

```text
data/processed/Matched_TCGA_Clinical_Expression_Methylation.xlsx
```

It contains:

```text
Clinical_Matched
GeneExpression_Matched
TumorMethylation_Matched
```

The clinical rows and omics columns follow the same patient order. To use
participant-level expression and methylation matching instead of strict
four-block sample matching, run:

```bash
python scripts/03_build_matched_tcga_workbook.py --patient-level-match
```

Strict matching should remain the default unless there is a documented reason
to relax the sample-level requirement.

## 4. Summarize the matched clinical data before imputation

Run:

```bash
python scripts/04_summarize_clinical_data.py
```

This step analyzes 32 requested clinical variables and produces:

```text
outputs/reports/Clinical_Matched_Statistical_Summary.xlsx
outputs/reports/Complete_Case_Patient_IDs.txt
```

The summary workbook contains overview, numeric, categorical, missingness,
complete-case, incomplete-case, and variable-check worksheets. This step reads
only `Clinical_Matched`, so the large omics worksheets are not loaded into
memory.

This is a diagnostic step. The complete-case list across all 32 variables is
not automatically the final modelling cohort.

## 5. Optional mean imputation and complete-case cleaning

Run:

```bash
python scripts/05_impute_and_clean_workbook.py
```

The script mean-imputes the following five clinical variables:

```text
DFS_MONTHS
FRACTION_GENOME_ALTERED
LONGEST_DIMENSION
SHORTEST_DIMENSION
SPECIMEN_SECOND_LONGEST_DIMENSION
```

It then checks completeness across the current 29-variable analysis list and
retains patients that are also present in both omics worksheets.

Main outputs:

```text
outputs/reports/Clinical_Matched_Statistical_Summary_After_Mean_Imputation.xlsx
data/processed/Matched_TCGA_Clinical_Expression_Methylation_clean.xlsx
outputs/reports/Complete_Case_Patient_IDs_After_Mean_Imputation.txt
```

Existing outputs are not overwritten. A suffix such as `_2` or `_3` is added
when necessary.

### Important modelling note

This step calculates each mean using all patients in `Clinical_Matched`. It is
appropriate only for the exploratory procedure reproduced from the original
workflow. It should not be used to support final validation performance.

For final machine-learning evaluation, imputation must be fitted using the
training data only and then applied to validation or test data. In repeated
cross-validation, imputation must be fitted separately inside every training
fold. Otherwise, information from held-out patients can influence the model
inputs.

The safest modelling workflow is therefore:

```text
matched workbook without global imputation
        |
        v
training split or cross-validation fold
        |
        v
fit imputer and all other preprocessing on training data only
        |
        v
apply fitted preprocessing to validation/test data
```

## Install Python dependencies

From the `data_preparation` folder:

```bash
python -m pip install -r requirements.txt
```

The subject-matching QC script uses only the Python standard library. The
other Python scripts use `numpy`, `pandas`, `openpyxl`, and `XlsxWriter`.

## Windows shortcuts

Windows users can double-click the files in `run_windows/`.

Recommended order:

```text
install_python_dependencies.bat
run_01_export_rds_to_csv.bat
run_02_subject_matching_qc.bat       optional but recommended
run_03_build_matched_workbook.bat
run_04_clinical_summary.bat          diagnostic
run_05_impute_and_clean.bat          exploratory workflow only
```

`run_tcga_pipeline.bat` installs the Python dependencies and runs steps 3, 4,
and 5. It does not run the R export or the optional six-file subject-matching
QC.

## Custom paths

Each Python script supports command-line options. For example:

```bash
python scripts/02_check_subject_matching.py \
  --data-dir /path/to/exported_csv \
  --output-dir /path/to/matching_qc

python scripts/03_build_matched_tcga_workbook.py \
  --data-dir /path/to/exported_csv \
  --output /path/to/Matched_TCGA.xlsx

python scripts/04_summarize_clinical_data.py \
  --input /path/to/Matched_TCGA.xlsx \
  --output /path/to/Clinical_Summary.xlsx

python scripts/05_impute_and_clean_workbook.py \
  --input /path/to/Matched_TCGA.xlsx \
  --clean-output /path/to/Matched_TCGA_clean.xlsx
```

Use `python <script> --help` to see all available options.

## Data and privacy

The `.gitignore` file excludes RDS, CSV, Excel, model, and generated report
files. Before pushing changes, check `git status` and confirm that no source
data, patient-ID outputs, or trained model artifacts are staged accidentally.
