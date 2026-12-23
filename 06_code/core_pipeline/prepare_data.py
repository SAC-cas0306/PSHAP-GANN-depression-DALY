from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import os
import json

import pandas as pd

from path_config import PACKAGE_ROOT, RAW_DIR, PROCESSED_DIR

BASE = PACKAGE_ROOT
RAW = RAW_DIR
PROCESSED = PROCESSED_DIR
PROCESSED.mkdir(parents=True, exist_ok=True)

YEAR_START = 1990
YEAR_END = 2023
TARGET_SEX_ID = 3
TARGET_METRIC_ID = 3
TARGET_GBD_MEASURE_ID = 29

AGE_SPECS = OrderedDict([
    ("10_14", {"age_id": 7, "age_name": "10-14岁"}),
    ("15_19", {"age_id": 8, "age_name": "15-19岁"}),
    ("20_24", {"age_id": 9, "age_name": "20-24岁"}),
])

OUTCOME_SPECS = OrderedDict([
    ("daly", {"measure_id": 2, "measure_name": "伤残调整生命年"}),
    ("prevalence", {"measure_id": 5, "measure_name": "患病率"}),
    ("incidence", {"measure_id": 6, "measure_name": "发病率"}),
])

EXPOSURE_SPECS = OrderedDict([
    ("bmi", {"encoding": "gbk"}),
    ("bullying", {"encoding": "utf-8-sig"}),
    ("csa", {"encoding": "gbk"}),
    ("ipv", {"encoding": "gbk"}),
    ("pm25", {"encoding": "gbk"}),
])

WB_SPECS = OrderedDict([
    (
        "education",
        {
            "path": RAW / "education.csv",
            "value_name": "education_public_expenditure_gdp_percent",
        },
    ),
    (
        "internet",
        {
            "path": RAW / "internet.csv",
            "value_name": "internet_users_percent_of_population",
        },
    ),
    (
        "unemployment",
        {
            "path": RAW / "unemployment.csv",
            "value_name": "youth_unemployment_rate",
        },
    ),
])


def _read_csv(path: Path, encoding: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, encoding=encoding, low_memory=False, **kwargs)


def _to_int64(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def clean_depression() -> pd.DataFrame:
    path = RAW / "depression.csv"
    df = _read_csv(path, "utf-8-sig")
    needed = [
        "location_id",
        "location_name",
        "sex_id",
        "sex_name",
        "age_id",
        "age_name",
        "measure_id",
        "measure_name",
        "metric_id",
        "metric_name",
        "year",
        "val",
        "upper",
        "lower",
    ]
    df = df[[c for c in needed if c in df.columns]].copy()
    df = df[df["sex_id"].eq(TARGET_SEX_ID)].copy()
    df = df[df["age_id"].isin([spec["age_id"] for spec in AGE_SPECS.values()])].copy()
    df["year"] = _to_int64(df["year"])
    df["measure_id"] = _to_int64(df["measure_id"])
    df["metric_id"] = _to_int64(df["metric_id"])
    df = df[df["year"].between(YEAR_START, YEAR_END)].copy()
    df = df[df["measure_id"].isin([spec["measure_id"] for spec in OUTCOME_SPECS.values()])].copy()
    df = df[df["metric_id"].eq(TARGET_METRIC_ID)].copy()
    df = df.drop_duplicates(subset=["location_id", "age_id", "year", "measure_id"], keep="first")
    df = df.rename(
        columns={
            "val": "depression_val",
            "upper": "depression_upper",
            "lower": "depression_lower",
        }
    )
    keep = [
        "location_id",
        "location_name",
        "sex_id",
        "sex_name",
        "age_id",
        "age_name",
        "measure_id",
        "measure_name",
        "metric_id",
        "metric_name",
        "year",
        "depression_val",
        "depression_upper",
        "depression_lower",
    ]
    return df[[c for c in keep if c in df.columns]].copy()


def clean_exposure(feature_name: str) -> pd.DataFrame:
    spec = EXPOSURE_SPECS[feature_name]
    path = RAW / f"{feature_name}.csv"
    df = _read_csv(path, spec["encoding"])
    needed = [
        "location_id",
        "location_name",
        "sex_id",
        "sex_name",
        "age_id",
        "age_name",
        "measure_id",
        "measure_name",
        "metric_id",
        "metric_name",
        "year",
        "val",
        "upper",
        "lower",
    ]
    df = df[[c for c in needed if c in df.columns]].copy()
    df = df[df["sex_id"].eq(TARGET_SEX_ID)].copy()
    df = df[df["age_id"].isin([spec["age_id"] for spec in AGE_SPECS.values()])].copy()
    df["year"] = _to_int64(df["year"])
    df["measure_id"] = _to_int64(df["measure_id"])
    df["metric_id"] = _to_int64(df["metric_id"])
    df = df[df["year"].between(YEAR_START, YEAR_END)].copy()
    df = df[df["measure_id"].eq(TARGET_GBD_MEASURE_ID)].copy()
    df = df[df["metric_id"].eq(TARGET_METRIC_ID)].copy()
    df = df.drop_duplicates(subset=["location_id", "age_id", "year"], keep="first")
    df = df.rename(
        columns={
            "val": f"{feature_name}_val",
            "upper": f"{feature_name}_upper",
            "lower": f"{feature_name}_lower",
        }
    )
    keep = [
        "location_id",
        "age_id",
        "year",
        f"{feature_name}_val",
        f"{feature_name}_upper",
        f"{feature_name}_lower",
    ]
    return df[[c for c in keep if c in df.columns]].copy()


def clean_sdi() -> pd.DataFrame:
    path = RAW / "sdi.csv"
    df = _read_csv(path, "utf-8-sig")
    needed = ["location_id", "location_name", "year_id", "mean_value"]
    df = df[[c for c in needed if c in df.columns]].copy()
    df["year"] = _to_int64(df["year_id"])
    df["sdi"] = pd.to_numeric(df["mean_value"], errors="coerce")
    df = df[df["year"].between(YEAR_START, YEAR_END)].copy()
    df = df.drop_duplicates(subset=["location_id", "year"], keep="first")
    keep = ["location_id", "year", "sdi"]
    return df[[c for c in keep if c in df.columns]].copy()


def wb_wide_to_long(path: Path, value_name: str) -> pd.DataFrame:
    df = _read_csv(path, "gbk", skiprows=4)
    if "Country Name" not in df.columns:
        raise KeyError(f"Expected World Bank header columns in {path.name}, got: {list(df.columns)[:10]}")
    df = df[df["Country Name"].notna()].copy()
    year_cols = [c for c in df.columns if str(c).isdigit() and YEAR_START <= int(c) <= YEAR_END]
    keep = ["Country Name", "Country Code", "Indicator Name", "Indicator Code"]
    keep = [c for c in keep if c in df.columns]
    df = df[keep + year_cols].copy()
    long_df = df.melt(
        id_vars=keep,
        var_name="year",
        value_name=value_name,
    )
    rename_map = {}
    if "Country Name" in long_df.columns:
        rename_map["Country Name"] = "location_name"
    if "Country Code" in long_df.columns:
        rename_map["Country Code"] = "location_code"
    long_df = long_df.rename(columns=rename_map)
    long_df["year"] = _to_int64(long_df["year"])
    long_df[value_name] = pd.to_numeric(long_df[value_name], errors="coerce")
    long_df = long_df[long_df["year"].between(YEAR_START, YEAR_END)].copy()
    long_df = long_df.drop_duplicates(subset=["location_name", "year"], keep="first")
    keep_cols = ["location_name", "location_code", "year", value_name]
    return long_df[[c for c in keep_cols if c in long_df.columns]].copy()


def build_analysis_table(
    depression: pd.DataFrame,
    exposures: dict[str, pd.DataFrame],
    wb: dict[str, pd.DataFrame],
    age_key: str,
    outcome_key: str,
) -> pd.DataFrame:
    age_spec = AGE_SPECS[age_key]
    outcome_spec = OUTCOME_SPECS[outcome_key]
    base = depression[
        depression["age_id"].eq(age_spec["age_id"])
        & depression["measure_id"].eq(outcome_spec["measure_id"])
    ].copy()
    base = base.sort_values(["location_id", "year"]).reset_index(drop=True)

    for feature_name in EXPOSURE_SPECS:
        feat = exposures[feature_name]
        feat = feat[feat["age_id"].eq(age_spec["age_id"])].copy()
        cols = ["location_id", "age_id", "year", f"{feature_name}_val"]
        feat = feat[[c for c in cols if c in feat.columns]].copy()
        base = base.merge(feat, on=["location_id", "age_id", "year"], how="left")

    base = base.merge(wb["sdi"], on=["location_id", "year"], how="left")

    for feature_name, spec in WB_SPECS.items():
        feat = wb[feature_name]
        feat = feat[[c for c in ["location_name", "year", spec["value_name"]] if c in feat.columns]].copy()
        base = base.merge(feat, on=["location_name", "year"], how="left")

    base = base.drop_duplicates(subset=["location_id", "age_id", "year"], keep="first")
    ordered_columns = [
        "location_id",
        "location_name",
        "age_id",
        "age_name",
        "year",
        "depression_val",
        "depression_upper",
        "depression_lower",
    ] + [f"{name}_val" for name in EXPOSURE_SPECS] + ["sdi"] + [spec["value_name"] for spec in WB_SPECS.values()]
    ordered_columns = [c for c in ordered_columns if c in base.columns]
    return base[ordered_columns].sort_values(["location_id", "year"]).reset_index(drop=True)


def _table_summary(df: pd.DataFrame, path: Path) -> dict:
    missing_rate = df.isna().mean().sort_values(ascending=False).head(10).round(4).to_dict()
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "path": str(path),
        "missing_rate_top10": missing_rate,
    }


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    audit_rows = []

    depression_clean = clean_depression()
    depression_path = PROCESSED / "depression_clean.csv"
    _write_csv(depression_clean, depression_path)
    audit_rows.append(
        {
            "kind": "outcome_clean",
            "file": "depression.csv",
            "rows": int(depression_clean.shape[0]),
            "cols": int(depression_clean.shape[1]),
            "output": str(depression_path),
        }
    )

    exposures = {}
    for feature_name in EXPOSURE_SPECS:
        feat = clean_exposure(feature_name)
        exposures[feature_name] = feat
        out_path = PROCESSED / f"{feature_name}_clean.csv"
        _write_csv(feat, out_path)
        audit_rows.append(
            {
                "kind": "exposure_clean",
                "file": f"{feature_name}.csv",
                "rows": int(feat.shape[0]),
                "cols": int(feat.shape[1]),
                "output": str(out_path),
            }
        )

    sdi = clean_sdi()
    sdi_path = PROCESSED / "sdi_clean.csv"
    _write_csv(sdi, sdi_path)
    audit_rows.append(
        {
            "kind": "sdi_clean",
            "file": "sdi.csv",
            "rows": int(sdi.shape[0]),
            "cols": int(sdi.shape[1]),
            "output": str(sdi_path),
        }
    )

    wb = {"sdi": sdi}
    for feature_name, spec in WB_SPECS.items():
        feat = wb_wide_to_long(spec["path"], spec["value_name"])
        wb[feature_name] = feat
        out_path = PROCESSED / f"{feature_name}_long.csv"
        _write_csv(feat, out_path)
        audit_rows.append(
            {
                "kind": "wb_long",
                "file": spec["path"].name,
                "rows": int(feat.shape[0]),
                "cols": int(feat.shape[1]),
                "output": str(out_path),
            }
        )

    analysis_tables = {}
    for age_key in AGE_SPECS:
        analysis_tables[age_key] = {}
        for outcome_key in OUTCOME_SPECS:
            table = build_analysis_table(depression_clean, exposures, wb, age_key, outcome_key)
            out_path = PROCESSED / f"analysis_{age_key}_{outcome_key}.csv"
            _write_csv(table, out_path)
            analysis_tables[age_key][outcome_key] = _table_summary(table, out_path)

    audit_df = pd.DataFrame(audit_rows)
    audit_path = PROCESSED / "cleaning_audit.csv"
    _write_csv(audit_df, audit_path)

    summary = {
        "age_specs": AGE_SPECS,
        "outcome_specs": OUTCOME_SPECS,
        "analysis_tables": analysis_tables,
        "cleaning_audit_path": str(audit_path),
    }
    summary_path = PROCESSED / "analysis_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
