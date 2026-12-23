from __future__ import annotations

import csv
from pathlib import Path
import os
from typing import Any

import pandas as pd

from path_config import PACKAGE_ROOT, PROCESSED_DIR, TABLE_DIR

BASE = PACKAGE_ROOT
PROCESSED = PROCESSED_DIR
OUTPUT = TABLE_DIR / "missingness_and_variables_table.csv"

AGE_KEYS = ["10_14", "15_19", "20_24"]
AGE_LABELS = {
    "10_14": "10-14",
    "15_19": "15-19",
    "20_24": "20-24",
}

VARIABLES: list[dict[str, Any]] = [
    {
        "variable": "depression_val",
        "label_en": "Depression DALY rate",
        "label_zh": "抑郁症伤残调整寿命年率",
        "role": "Outcome",
        "source": "GBD 2023",
        "source_file": "data/raw/depression.csv",
        "group": "Outcome",
        "description_en": "Age-specific depression DALY rate used as the modeling outcome; modeled as log1p(DALY rate). GBD upper/lower columns were retained as uncertainty bounds but not used as predictors.",
        "description_zh": "按年龄组提取的抑郁症 DALY 率，用作模型结局；建模时使用 log1p 转换。GBD 的 upper/lower 列保留为不确定性区间，但未作为预测变量进入模型。",
        "placement": "Main Table 1; model target definition in Methods",
    },
    {
        "variable": "bmi_val",
        "label_en": "High body-mass index",
        "label_zh": "高体质指数",
        "role": "Predictor",
        "source": "GBD 2023 risk factor estimate",
        "source_file": "data/raw/bmi.csv",
        "group": "Individual / behavioral",
        "description_en": "GBD age-specific estimate representing high BMI exposure / risk-factor burden relevant to adolescent depression modeling.",
        "description_zh": "GBD 按年龄组估计的高 BMI 暴露或相关风险因素指标，用于解释青少年抑郁负担差异。",
        "placement": "Main Table 1; full missingness in Supplementary Table S1",
    },
    {
        "variable": "bullying_val",
        "label_en": "Bullying victimization",
        "label_zh": "遭受欺凌",
        "role": "Predictor",
        "source": "GBD 2023 risk factor estimate",
        "source_file": "data/raw/bullying.csv",
        "group": "Individual / behavioral",
        "description_en": "Age-specific bullying victimization estimate used as a socio-ecological exposure variable.",
        "description_zh": "按年龄组整理的遭受欺凌相关暴露指标，作为社会生态风险因素进入模型。",
        "placement": "Main Table 1; full missingness in Supplementary Table S1",
    },
    {
        "variable": "csa_val",
        "label_en": "Child sexual abuse",
        "label_zh": "儿童期性虐待",
        "role": "Predictor",
        "source": "GBD 2023 risk factor estimate",
        "source_file": "data/raw/csa.csv",
        "group": "Violence exposure",
        "description_en": "GBD age-specific child sexual abuse estimate; structurally unavailable for the 10-14 model input in the current merged table.",
        "description_zh": "GBD 按年龄组估计的儿童期性虐待相关暴露指标；当前合并表中 10-14 岁组为结构性缺失。",
        "placement": "Main Table 1 note; Supplementary Table S1",
    },
    {
        "variable": "ipv_val",
        "label_en": "Intimate partner violence",
        "label_zh": "亲密伴侣暴力",
        "role": "Predictor",
        "source": "GBD 2023 risk factor estimate",
        "source_file": "data/raw/ipv.csv",
        "group": "Violence exposure",
        "description_en": "GBD age-specific intimate partner violence estimate; structurally unavailable for the 10-14 model input in the current merged table.",
        "description_zh": "GBD 按年龄组估计的亲密伴侣暴力相关暴露指标；当前合并表中 10-14 岁组为结构性缺失。",
        "placement": "Main Table 1 note; Supplementary Table S1",
    },
    {
        "variable": "pm25_val",
        "label_en": "Ambient particulate matter pollution",
        "label_zh": "室外颗粒物污染",
        "role": "Predictor",
        "source": "GBD 2023 risk factor estimate",
        "source_file": "data/raw/pm25.csv",
        "group": "Environmental",
        "description_en": "GBD location-year exposure estimate for ambient particulate matter pollution.",
        "description_zh": "GBD 国家-年份层面的室外颗粒物污染暴露估计。",
        "placement": "Main Table 1; full missingness in Supplementary Table S1",
    },
    {
        "variable": "sdi",
        "label_en": "Socio-demographic Index",
        "label_zh": "社会人口学指数",
        "role": "Predictor",
        "source": "GBD SDI",
        "source_file": "data/raw/sdi.csv",
        "group": "Socioeconomic",
        "description_en": "GBD Socio-demographic Index used as a broad development context indicator.",
        "description_zh": "GBD 社会人口学指数，用于表征国家或地区的发展背景。",
        "placement": "Main Table 1; full missingness in Supplementary Table S1",
    },
    {
        "variable": "education_public_expenditure_gdp_percent",
        "label_en": "Public education expenditure (% GDP)",
        "label_zh": "公共教育支出占 GDP 比重",
        "role": "Predictor",
        "source": "World Bank",
        "source_file": "data/raw/education.csv",
        "group": "Socioeconomic",
        "description_en": "World Bank country-year indicator for public education expenditure as a percentage of GDP.",
        "description_zh": "世界银行国家-年份指标，表示公共教育支出占 GDP 的百分比。",
        "placement": "Main Table 1; missingness emphasis in Supplementary Table S1",
    },
    {
        "variable": "internet_users_percent_of_population",
        "label_en": "Internet users (% population)",
        "label_zh": "互联网使用者占人口百分比",
        "role": "Predictor",
        "source": "World Bank",
        "source_file": "data/raw/internet.csv",
        "group": "Socioeconomic",
        "description_en": "World Bank country-year indicator for the percentage of individuals using the internet.",
        "description_zh": "世界银行国家-年份指标，表示互联网使用者占总人口的百分比。",
        "placement": "Main Table 1; missingness emphasis in Supplementary Table S1",
    },
    {
        "variable": "youth_unemployment_rate",
        "label_en": "Youth unemployment rate",
        "label_zh": "青年失业率",
        "role": "Predictor",
        "source": "World Bank",
        "source_file": "data/raw/unemployment.csv",
        "group": "Socioeconomic",
        "description_en": "World Bank country-year youth unemployment indicator.",
        "description_zh": "世界银行国家-年份青年失业率指标。",
        "placement": "Main Table 1; missingness emphasis in Supplementary Table S1",
    },
    {
        "variable": "location_id",
        "label_en": "Location identifier",
        "label_zh": "国家或地区编号",
        "role": "Context control",
        "source": "GBD location metadata",
        "source_file": "Derived during merged panel construction",
        "group": "Context controls",
        "description_en": "Location identifier used by the model to capture persistent geographical context; not interpreted as a modifiable exposure.",
        "description_zh": "模型用于捕捉地区固定背景差异的国家或地区编号；不作为可干预风险因素解释。",
        "placement": "Methods text; control-variable note in Supplementary Table S1",
    },
    {
        "variable": "year",
        "label_en": "Calendar year",
        "label_zh": "年份",
        "role": "Context control",
        "source": "GBD and World Bank year fields",
        "source_file": "Derived during merged panel construction",
        "group": "Context controls",
        "description_en": "Calendar year used by the model to capture secular trends; not interpreted as a modifiable exposure.",
        "description_zh": "模型用于捕捉时间趋势的年份变量；不作为可干预风险因素解释。",
        "placement": "Methods text; control-variable note in Supplementary Table S1",
    },
]


def pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def load_age_tables() -> dict[str, pd.DataFrame]:
    tables = {}
    for age_key in AGE_KEYS:
        path = PROCESSED / f"analysis_{age_key}_daly.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing analysis table: {path}")
        tables[age_key] = pd.read_csv(path)
    return tables


def model_handling(variable: str, role: str, structural_ages: list[str], max_missing: float) -> str:
    if role == "Outcome":
        return "Rows missing location_id, year, or the log1p-transformed DALY outcome are excluded before modeling; current DALY outcome missingness is 0.0% in all three age tables."
    if role == "Context control":
        return "Used as a model context input. Rows missing location_id, year, or target are excluded; location_id and year should be interpreted as controls rather than modifiable predictors."
    if structural_ages:
        return "All-missing age-specific columns are dropped before model fitting for that age group; retained age groups are standardized with training-split statistics, and any remaining missing standardized values are filled with 0.0, equivalent to training-mean imputation on the original scale."
    if max_missing > 0:
        return "Retained as a predictor; features are standardized with training-split means and standard deviations, then missing standardized values are filled with 0.0, equivalent to training-mean imputation on the original scale."
    return "Retained as a complete predictor and standardized with training-split statistics before model fitting."


def methods_text(variable: str, label_en: str, role: str, structural_ages: list[str], max_missing: float) -> str:
    if role == "Outcome":
        return "Depression DALY rates from GBD 2023 were used as the primary outcome and log1p-transformed for model training."
    if role == "Context control":
        return f"{label_en} was included as a contextual control to account for unmeasured geographical or temporal structure, and was not interpreted as a modifiable risk factor."
    if structural_ages:
        ages = ", ".join(AGE_LABELS[a] for a in structural_ages)
        return f"{label_en} was structurally unavailable for the {ages} age model and was therefore not interpreted for that stratum; available strata were analyzed with the same standardized imputation workflow."
    if max_missing >= 0.50:
        return f"{label_en} had substantial country-year missingness and was retained with training-mean imputation after standardization; sensitivity analyses should assess whether conclusions are robust to this missingness."
    if max_missing >= 0.25:
        return f"{label_en} had moderate country-year missingness and was retained with standardized training-mean imputation; missingness should be reported in supplementary materials."
    return f"{label_en} was retained as a socio-ecological predictor; missingness was low or absent in the age-specific DALY analysis tables."


def main() -> None:
    tables = load_age_tables()
    rows = []
    for meta in VARIABLES:
        variable = meta["variable"]
        missing_rates: dict[str, float] = {}
        missing_counts: dict[str, int] = {}
        row_counts: dict[str, int] = {}
        structural_ages: list[str] = []

        for age_key, table in tables.items():
            row_counts[age_key] = len(table)
            if variable not in table.columns:
                missing_rates[age_key] = 1.0
                missing_counts[age_key] = len(table)
                structural_ages.append(age_key)
                continue
            missing_count = int(table[variable].isna().sum())
            missing_rate = float(table[variable].isna().mean())
            missing_counts[age_key] = missing_count
            missing_rates[age_key] = missing_rate
            if missing_rate == 1.0:
                structural_ages.append(age_key)

        applicable = [AGE_LABELS[a] for a in AGE_KEYS if a not in structural_ages]
        max_missing = max(missing_rates.values())
        high_missing = max_missing >= 0.25
        structural_labels = [AGE_LABELS[a] for a in structural_ages]

        rows.append(
            {
                "variable": variable,
                "variable_label_en": meta["label_en"],
                "variable_label_zh": meta["label_zh"],
                "role": meta["role"],
                "data_source": meta["source"],
                "source_file": meta["source_file"],
                "socio_ecological_group": meta["group"],
                "description_en": meta["description_en"],
                "description_zh": meta["description_zh"],
                "applicable_age_groups": "; ".join(applicable) if applicable else "None",
                "missing_rate_10_14": pct(missing_rates["10_14"]),
                "missing_n_10_14": missing_counts["10_14"],
                "n_10_14": row_counts["10_14"],
                "missing_rate_15_19": pct(missing_rates["15_19"]),
                "missing_n_15_19": missing_counts["15_19"],
                "n_15_19": row_counts["15_19"],
                "missing_rate_20_24": pct(missing_rates["20_24"]),
                "missing_n_20_24": missing_counts["20_24"],
                "n_20_24": row_counts["20_24"],
                "structural_missing": "Yes" if structural_ages else "No",
                "structural_missing_age_groups": "; ".join(structural_labels),
                "high_missing_flag": "Yes" if high_missing else "No",
                "analysis_handling_note": model_handling(variable, meta["role"], structural_ages, max_missing),
                "methods_text_suggestion": methods_text(variable, meta["label_en"], meta["role"], structural_ages, max_missing),
                "recommended_reporting_location": meta["placement"],
            }
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8-sig")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
