"""Check that the archive contains the files needed for review."""
from __future__ import annotations

import argparse
from pathlib import Path


REQUIRED = [
    "01_raw_data/depression.csv",
    "02_processed_and_model_input_data/analysis_10_14_daly.csv",
    "02_processed_and_model_input_data/model_input_10_14_daly.csv",
    "03_model_outputs/model_weights/best_10_14_daly_v1_model.pt",
    "04_pshap_shap_outputs/shap_10_14_daly_v1/sample_shap_values.csv",
    "05_paper_tables_and_sensitivity_data/paper_results_summary.csv",
    "06_code/core_pipeline/prepare_data.py",
    "06_code/core_pipeline/train_daly_deep_model.py",
    "06_code/core_pipeline/shap_explain_daly.py",
    "code/reviewer_reproduction/train.py",
    "results/original_audit.csv",
    "supplementary_materials/supplementary_materials_cn_revised_v6.pdf",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.package_root.resolve()
    missing = [item for item in REQUIRED if not (root / item).exists()]
    if missing:
        raise SystemExit("Missing required files:\n" + "\n".join(missing))
    print(f"OK: {len(REQUIRED)} required archive files are present")


if __name__ == "__main__":
    main()
