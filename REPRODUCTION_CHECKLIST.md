# Reproduction checklist

The archive is organized so that a reviewer can inspect the archived outputs first and rerun selected stages when the required Python dependencies are available.

## Archived primary analysis

1. `02_processed_and_model_input_data/` contains the cleaned panels and `log1p` model inputs.
2. `03_model_outputs/model_weights/` contains the six archived v1/v2 checkpoints used for the formal train, validation, and independent test audit.
3. `results/original_audit.csv` reports the re-scored train, validation, and 2020–2023 independent test metrics.
4. `04_pshap_shap_outputs/` contains the archived permutation-SHAP outputs for the three v1 main models.

## Core pipeline

Run from the archive root.

```text
python 06_code/core_pipeline/prepare_data.py
python 06_code/core_pipeline/build_daly_input.py --age-key 10_14 --outcome-key daly
python 06_code/core_pipeline/train_daly_deep_model.py --age-key 10_14 --outcome-key daly --architecture v1
python 06_code/core_pipeline/shap_explain_daly.py --age-key 10_14 --outcome-key daly --model-tag v1
```

Repeat the model-input, training, and explanation commands for `15_19` and `20_24`. The preprocessing script reads the raw files in `01_raw_data/`. Set `GBD_PROJECT_ROOT` when running the scripts from a different working directory.

## Reviewer re-estimation

`code/reviewer_reproduction/train.py` contains the unified 120-epoch exploratory re-estimation tasks, including context-only, missing-data variants, entropy settings, no-location-ID runs, five-fold country holdout, and spatial variants. The script uses validation-set early stopping and fixed seeds. It can be run with a worker count argument.

```text
python code/reviewer_reproduction/train.py 3
python code/reviewer_reproduction/audit_original.py
python code/reviewer_reproduction/spatial.py
python code/reviewer_reproduction/paired_context.py
python code/reviewer_reproduction/group_attribution.py --age-key 10_14
python code/verify_package.py
```

The archived reviewer results are in `results/`. The reviewer re-estimation trainer is intentionally documented as an exploratory sensitivity implementation. It does not replace the archived formal checkpoints or the primary permutation-SHAP outputs.

## Interpretation boundaries

- `R²_log` means the coefficient of determination on the `log1p` DALY scale. The split is identified by the table or file field `split`.
- The formal architecture decision is based on validation performance. The independent 2020–2023 test set is used for the frozen final audit.
- `permutation_summary.csv` is a fixed-model permutation sensitivity ranking. The formal SHAP calculations are in `04_pshap_shap_outputs/` and use the permutation approximation to SHAP.
- Attention weights are internal representation gates and are not treated as feature importance.
- The country-holdout and spatial runs are exploratory diagnostics. They should not be described as proof of adequate generalization to unseen countries.

## Privacy and availability

The archive contains public country/territory-year aggregate data, code, model checkpoints, and derived results. It contains no individual-level records, direct identifiers, or private data. The archive is self-contained for the archived results. The raw public files can also be redownloaded from the sources listed in `DATA_SOURCES.md`.
