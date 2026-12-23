"""Relative paths for the Supplementary_Code archive."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(os.environ.get("GBD_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
RAW_DIR = PACKAGE_ROOT / "01_raw_data"
PROCESSED_DIR = PACKAGE_ROOT / "02_processed_and_model_input_data"
MODEL_DIR = PACKAGE_ROOT / "03_model_outputs"
PSHAP_DIR = PACKAGE_ROOT / "04_pshap_shap_outputs"
TABLE_DIR = PACKAGE_ROOT / "05_paper_tables_and_sensitivity_data"
CODE_DIR = PACKAGE_ROOT / "06_code"
