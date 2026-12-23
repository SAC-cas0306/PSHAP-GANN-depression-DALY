from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import argparse
import json
import math
from typing import Dict, List

import pandas as pd

from path_config import PACKAGE_ROOT, PROCESSED_DIR, MODEL_DIR

BASE = PACKAGE_ROOT
PROCESSED = PROCESSED_DIR
OUT_DIR = MODEL_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGE_GROUPS = {
    "10_14": {"age_id": 7, "age_name": "10-14"},
    "15_19": {"age_id": 8, "age_name": "15-19"},
    "20_24": {"age_id": 9, "age_name": "20-24"},
}

OUTCOME_COLUMNS = {
    "daly": {"raw_target": "depression_val", "target_name": "target_daly_rate"},
    "prevalence": {"raw_target": "depression_val", "target_name": "target_prevalence_rate"},
    "incidence": {"raw_target": "depression_val", "target_name": "target_incidence_rate"},
}

FEATURE_GROUPS = {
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

LAG_YEARS = (1, 3)


@dataclass
class BuildConfig:
    age_key: str = "15_19"
    outcome_key: str = "daly"
    use_log1p: bool = True
    feature_mode: str = "basic"


NUMERIC_EXCLUDE = {
    "location_id",
    "location_name",
    "age_id",
    "age_name",
    "year",
    "depression_val",
    "depression_upper",
    "depression_lower",
}


def _read_table(age_key: str, outcome_key: str) -> pd.DataFrame:
    path = PROCESSED / f"analysis_{age_key}_{outcome_key}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing analysis table: {path}")
    return pd.read_csv(path)


def _detect_feature_cols(df: pd.DataFrame) -> List[str]:
    numeric_cols = [
        c
        for c in df.columns
        if c not in NUMERIC_EXCLUDE
        and not str(c).startswith("target_")
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    preferred = [
        c
        for c in [
            "bmi_val",
            "bullying_val",
            "csa_val",
            "ipv_val",
            "pm25_val",
            "sdi",
            "education_public_expenditure_gdp_percent",
            "internet_users_percent_of_population",
            "youth_unemployment_rate",
        ]
        if c in numeric_cols
    ]
    extras = [c for c in numeric_cols if c not in preferred]
    return preferred + extras


def _base_group_lookup(feature_cols: List[str]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for group_name, cols in FEATURE_GROUPS.items():
        for col in cols:
            if col in feature_cols:
                lookup[col] = group_name
    for col in feature_cols:
        lookup.setdefault(col, "other")
    return lookup


def _base_feature_name(feature_name: str, base_features: List[str]) -> str:
    for base_col in sorted(base_features, key=len, reverse=True):
        if feature_name == base_col or feature_name.startswith(f"{base_col}_"):
            return base_col
    return feature_name


def _group_features(feature_cols: List[str], base_features: List[str]) -> Dict[str, List[str]]:
    lookup = _base_group_lookup(base_features)
    groups: Dict[str, List[str]] = {}
    for col in feature_cols:
        group_name = lookup.get(_base_feature_name(col, base_features), "other")
        groups.setdefault(group_name, []).append(col)
    return groups


def _add_enhanced_features(df: pd.DataFrame, base_features: List[str]) -> tuple[pd.DataFrame, List[str], dict]:
    df = df.sort_values(["location_id", "year"]).copy()
    model_features = list(base_features)
    missing_indicators: List[str] = []
    lag_features: List[str] = []
    delta_features: List[str] = []
    raw_missing_rate = {col: float(df[col].isna().mean()) for col in base_features}
    grouped = df.groupby("location_id", sort=False)

    for col in base_features:
        if raw_missing_rate[col] > 0:
            miss_col = f"{col}_missing"
            df[miss_col] = df[col].isna().astype(float)
            missing_indicators.append(miss_col)
            model_features.append(miss_col)

        for lag in LAG_YEARS:
            lag_col = f"{col}_lag{lag}"
            df[lag_col] = grouped[col].shift(lag)
            lag_features.append(lag_col)
            model_features.append(lag_col)

        delta_col = f"{col}_delta1"
        df[delta_col] = df[col] - grouped[col].shift(1)
        delta_features.append(delta_col)
        model_features.append(delta_col)

    details = {
        "raw_missing_rate": raw_missing_rate,
        "missing_indicators": missing_indicators,
        "lag_features": lag_features,
        "delta_features": delta_features,
        "lag_years": list(LAG_YEARS),
    }
    return df, model_features, details


def build_model_input(config: BuildConfig) -> pd.DataFrame:
    df = _read_table(config.age_key, config.outcome_key).copy()
    df = df.loc[:, ~df.columns.duplicated()].copy()
    if config.feature_mode not in {"basic", "enhanced"}:
        raise ValueError(f"Unsupported feature_mode: {config.feature_mode}")

    target_base = OUTCOME_COLUMNS[config.outcome_key]["target_name"]
    df[target_base] = pd.to_numeric(df["depression_val"], errors="coerce")
    target_col = target_base
    if config.use_log1p:
        log_name = f"{target_base}_log1p"
        df[log_name] = df[target_base].clip(lower=0).apply(math.log1p)
        target_col = log_name

    base_feature_cols = _detect_feature_cols(df)
    for col in base_feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    feature_engineering = {
        "raw_missing_rate": {col: float(df[col].isna().mean()) for col in base_feature_cols},
        "missing_indicators": [],
        "lag_features": [],
        "delta_features": [],
        "lag_years": [],
    }
    feature_cols = list(base_feature_cols)
    if config.feature_mode == "enhanced":
        df, feature_cols, feature_engineering = _add_enhanced_features(df, base_feature_cols)

    structural_missing_cols = [col for col in feature_cols if df[col].isna().all()]
    keep_cols = [
        "location_id",
        "location_name",
        "year",
        "age_id",
        "age_name",
        "depression_val",
        "depression_upper",
        "depression_lower",
    ] + base_feature_cols + feature_cols + [target_base]
    if config.use_log1p:
        keep_cols.append(f"{target_base}_log1p")
    keep_cols = list(dict.fromkeys([c for c in keep_cols if c in df.columns]))
    df = df[keep_cols].copy()

    feature_groups = _group_features(feature_cols, base_feature_cols)
    feature_medians = df[feature_cols].median(numeric_only=True).to_dict()
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["location_id", "year"]).reset_index(drop=True)

    meta = {
        "age_key": config.age_key,
        "age_id": AGE_GROUPS[config.age_key]["age_id"],
        "age_name": AGE_GROUPS[config.age_key]["age_name"],
        "outcome_key": config.outcome_key,
        "feature_mode": config.feature_mode,
        "target_col": target_col,
        "target_base_col": target_base,
        "base_feature_cols": base_feature_cols,
        "feature_cols": feature_cols,
        "structural_missing_cols": structural_missing_cols,
        "feature_groups": feature_groups,
        "feature_medians": feature_medians,
        "imputation_strategy": "Fit medians on the training split inside the modeling script; do not pre-impute with full-panel statistics.",
        "feature_engineering": feature_engineering,
        "id_columns": ["location_id", "location_name", "year", "age_id", "age_name"],
        "raw_target": "depression_val",
    }

    mode_suffix = "" if config.feature_mode == "basic" else f"_{config.feature_mode}"
    suffix = f"{config.age_key}_{config.outcome_key}{mode_suffix}"
    out_path = PROCESSED / f"model_input_{suffix}.csv"
    meta_path = PROCESSED / "metadata" / f"model_input_{suffix}_meta.json"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": str(out_path),
                "meta": str(meta_path),
                "rows": int(df.shape[0]),
                "cols": int(df.shape[1]),
                "feature_mode": config.feature_mode,
                "base_feature_cols": base_feature_cols,
                "feature_cols": feature_cols,
                "structural_missing_cols": structural_missing_cols,
                "target_col": target_col,
                "feature_groups": feature_groups,
                "feature_engineering": feature_engineering,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return df


def parse_args() -> BuildConfig:
    parser = argparse.ArgumentParser(description="Build a tabular model input from a GBD analysis table.")
    parser.add_argument("--age-key", default="15_19", choices=sorted(AGE_GROUPS.keys()))
    parser.add_argument("--outcome-key", default="daly", choices=sorted(OUTCOME_COLUMNS.keys()))
    parser.add_argument("--no-log1p", action="store_true")
    parser.add_argument("--feature-mode", default="basic", choices=["basic", "enhanced"])
    args = parser.parse_args()
    return BuildConfig(
        age_key=args.age_key,
        outcome_key=args.outcome_key,
        use_log1p=not args.no_log1p,
        feature_mode=args.feature_mode,
    )


if __name__ == "__main__":
    build_model_input(parse_args())
