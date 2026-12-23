# Supplementary_Code

This archive accompanies the revised manuscript and contains the public data files, processed panels, model checkpoints, training and explanation source code, exploratory reviewer re-estimation code, supplementary materials, and archived result tables.

## Contents

- `01_raw_data/` contains the retained GBD, SDI, and World Bank public source exports.
- `02_processed_and_model_input_data/` contains the cleaned country/territory-year panels, model inputs, and metadata.
- `03_model_outputs/` contains the archived v1/v2 checkpoints, predictions, manifests, and training logs.
- `04_pshap_shap_outputs/` contains the formal v1 permutation-SHAP outputs and figures.
- `05_paper_tables_and_sensitivity_data/` contains the manuscript tables and sensitivity data, including group-size-standardized attribution summaries.
- `06_code/` contains the original data-processing, model-training, and explanation pipeline.
- `code/reviewer_reproduction/` contains the validation/test audit, unified 120-epoch exploratory re-estimation, country holdout, and Moran’s I scripts.
- `results/` contains the archived reviewer-audit and sensitivity results used in the response letter.
- `supplementary_materials/` contains the supplementary Word and PDF files.

Start with `REPRODUCTION_CHECKLIST.md`. Data source identifiers and retrieval pages are in `DATA_SOURCES.md`.

The six formal checkpoints and the primary result tables are archived so the reported validation and independent-test metrics can be checked without retraining. The raw files are included because they are public aggregate data. The package does not contain any individual-level or restricted data.

The original formal results and exploratory re-estimation results are kept distinct. The exploratory trainer uses a simplified CPU implementation with fixed seeds and validation early stopping. It is intended for sensitivity checking and does not replace the formal archived checkpoints.
