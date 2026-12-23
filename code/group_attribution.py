"""Compute group-size-standardized attribution summaries.

The input is the sample-level attribution matrix produced by shap_explain_daly.py.
For each socio-ecological group this script reports both the legacy sum of
mean absolute attributions and two group-size-aware summaries. It keeps the
context controls separate from the socio-ecological groups.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_GROUPS = {
    "individual_behavior": ["bmi_val", "bullying_val"],
    "violence": ["csa_val", "ipv_val"],
    "environment": ["pm25_val"],
    "socioeconomic": [
        "sdi",
        "education_public_expenditure_gdp_percent",
        "internet_users_percent_of_population",
        "youth_unemployment_rate",
    ],
}


def summarise(sample_path: Path, manifest_path: Path, output_path: Path) -> pd.DataFrame:
    values = pd.read_csv(sample_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    groups = manifest.get("feature_groups", DEFAULT_GROUPS)
    rows = []
    for group, features in groups.items():
        features = [feature for feature in features if feature in values.columns]
        if not features:
            continue
        matrix = values[features].to_numpy(dtype=float)
        per_feature_abs = np.abs(matrix).mean(axis=0)
        joint_abs = np.abs(matrix.sum(axis=1)).mean()
        sum_abs = float(per_feature_abs.sum())
        size = len(features)
        rows.append(
            {
                "group": group,
                "group_size": size,
                "sum_mean_abs_attribution": sum_abs,
                "mean_abs_attribution_per_feature": sum_abs / size,
                "joint_group_mean_abs_attribution": float(joint_abs),
                "joint_group_mean_abs_per_feature": float(joint_abs / size),
                "features": ";".join(features),
            }
        )
    result = pd.DataFrame(rows).sort_values("mean_abs_attribution_per_feature", ascending=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--age-key", required=True, choices=["10_14", "15_19", "20_24"])
    parser.add_argument("--model-tag", default="v1")
    parser.add_argument("--package-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.package_root.resolve()
    suffix = f"{args.age_key}_daly_{args.model_tag}"
    sample = root / "04_pshap_shap_outputs" / f"shap_{suffix}" / "sample_shap_values.csv"
    manifest = root / "03_model_outputs" / "shap_manifests" / f"shap_manifest_{suffix}.json"
    output = root / "05_paper_tables_and_sensitivity_data" / f"group_attribution_standardized_{suffix}.csv"
    print(summarise(sample, manifest, output).to_string(index=False))


if __name__ == "__main__":
    main()
