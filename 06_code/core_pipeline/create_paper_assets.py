from __future__ import annotations

import csv
import json
from pathlib import Path
import os
from typing import Any

import pandas as pd

from path_config import PACKAGE_ROOT, PROCESSED_DIR, MODEL_DIR, PSHAP_DIR, TABLE_DIR

BASE = PACKAGE_ROOT
PROCESSED = PROCESSED_DIR
MODELS = MODEL_DIR
OUTPUTS = PSHAP_DIR
PAPER_ASSETS = TABLE_DIR

AGE_LABELS = {
    "10_14": "10-14",
    "15_19": "15-19",
    "20_24": "20-24",
}

PRIMARY_MODEL_TAG = "v1"
OUTCOME_KEY = "daly"
TOP_N = 5

FEATURE_LABELS = {
    "bmi_val": "High body-mass index",
    "bullying_val": "Bullying victimization",
    "csa_val": "Child sexual abuse",
    "ipv_val": "Intimate partner violence",
    "pm25_val": "Ambient particulate matter pollution",
    "sdi": "Socio-demographic Index",
    "education_public_expenditure_gdp_percent": "Public education expenditure (% GDP)",
    "internet_users_percent_of_population": "Internet users (% population)",
    "youth_unemployment_rate": "Youth unemployment rate",
    "location_id": "Location fixed context",
    "year": "Calendar year",
}

GROUP_LABELS = {
    "individual_behavior": "Individual / behavioral",
    "violence": "Violence exposure",
    "environment": "Environmental",
    "socioeconomic": "Socioeconomic",
    "context_controls": "Context controls",
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def top_join(frame: pd.DataFrame, key_col: str, value_col: str, n: int = TOP_N) -> str:
    rows = frame.sort_values(value_col, ascending=False).head(n)
    parts = []
    for _, row in rows.iterrows():
        key = str(row[key_col])
        label = FEATURE_LABELS.get(key, GROUP_LABELS.get(key, key))
        parts.append(f"{label} ({fmt(row[value_col], 4)})")
    return "; ".join(parts)


def top_features_with_groups(frame: pd.DataFrame, n: int = TOP_N) -> str:
    rows = frame.sort_values("mean_abs_shap", ascending=False).head(n)
    parts = []
    for _, row in rows.iterrows():
        feature = str(row["feature"])
        group = str(row.get("group", ""))
        label = FEATURE_LABELS.get(feature, feature)
        group_label = GROUP_LABELS.get(group, group)
        parts.append(f"{label} [{group_label}] {fmt(row['mean_abs_shap'], 4)}")
    return "; ".join(parts)


def get_missing_note(age_key: str, analysis_summary: dict[str, Any]) -> str:
    table = analysis_summary["analysis_tables"][age_key][OUTCOME_KEY]
    missing_rates = table.get("missing_rate_top10", {})
    high_missing = []
    for feature, rate in missing_rates.items():
        if feature in {"location_id", "location_name", "year", "age_id", "age_name"}:
            continue
        try:
            rate_float = float(rate)
        except (TypeError, ValueError):
            continue
        if rate_float >= 0.25:
            high_missing.append(f"{FEATURE_LABELS.get(feature, feature)}: {rate_float:.1%}")
    return "; ".join(high_missing)


def build_summary() -> pd.DataFrame:
    PAPER_ASSETS.mkdir(parents=True, exist_ok=True)
    comparison = pd.read_csv(MODELS / "model_comparison_daly.csv")
    recommendation = read_json(MODELS / "model_recommendation_daly.json")
    analysis_summary = read_json(PROCESSED / "analysis_summary.json")

    rec_lookup = {item["age_key"]: item for item in recommendation["recommended_models"]}
    rows: list[dict[str, Any]] = []

    for age_key in AGE_LABELS:
        suffix = f"{age_key}_{OUTCOME_KEY}_{PRIMARY_MODEL_TAG}"
        shap_dir = OUTPUTS / f"shap_{suffix}"
        meta = read_json(PROCESSED / "metadata" / f"model_input_{age_key}_{OUTCOME_KEY}_meta.json")
        shap_summary = read_json(shap_dir / "shap_summary.json")
        feature_summary = pd.read_csv(shap_dir / "feature_summary.csv")
        group_importance = pd.read_csv(shap_dir / "group_importance.csv")
        control_importance = pd.read_csv(shap_dir / "control_importance.csv")

        model_row = comparison[
            (comparison["age_key"] == age_key)
            & (comparison["outcome_key"] == OUTCOME_KEY)
            & (comparison["model_tag"] == PRIMARY_MODEL_TAG)
        ].iloc[0]

        sensitivity = comparison[
            (comparison["age_key"] == age_key)
            & (comparison["outcome_key"] == OUTCOME_KEY)
            & (comparison["model_tag"] != PRIMARY_MODEL_TAG)
        ].copy()
        sensitivity_note = ""
        if not sensitivity.empty:
            sens = sensitivity.iloc[0]
            delta = float(model_row["test_r2_log"]) - float(sens["test_r2_log"])
            sensitivity_note = (
                f"Primary {PRIMARY_MODEL_TAG} exceeded {sens['model_tag']} by "
                f"{delta:.3f} test R2_log"
            )

        row = {
            "age_key": age_key,
            "age_group": AGE_LABELS[age_key],
            "outcome": "DALY rate, log1p-transformed for modeling",
            "primary_model_tag": PRIMARY_MODEL_TAG,
            "architecture_version": model_row["architecture_version"],
            "n_rows": analysis_summary["analysis_tables"][age_key][OUTCOME_KEY]["rows"],
            "n_features": len(meta["feature_cols"]),
            "test_r2_log": fmt(model_row["test_r2_log"], 3),
            "test_rmse_log": fmt(model_row["test_rmse_log"], 3),
            "test_mae_log": fmt(model_row["test_mae_log"], 3),
            "test_r2_raw": fmt(model_row["test_r2_raw"], 3),
            "test_rmse_raw": fmt(model_row["test_rmse_raw"], 3),
            "test_mae_raw": fmt(model_row["test_mae_raw"], 3),
            "interval_coverage": fmt(model_row["interval_coverage"], 3),
            "top_feature": FEATURE_LABELS.get(shap_summary["top_feature"], shap_summary["top_feature"]),
            "top_5_features_mean_abs_shap": top_features_with_groups(feature_summary),
            "top_groups_mean_abs_shap": top_join(group_importance, "group", "mean_abs_shap", n=5),
            "control_importance_mean_abs_shap": top_join(control_importance, "control", "mean_abs_shap", n=2),
            "shap_algorithm": shap_summary["algorithm"],
            "n_background": shap_summary["n_background"],
            "n_explained": shap_summary["n_explained"],
            "structural_missing_features": "; ".join(
                FEATURE_LABELS.get(col, col) for col in meta.get("structural_missing_cols", [])
            ),
            "high_missing_note": get_missing_note(age_key, analysis_summary),
            "sensitivity_note": sensitivity_note,
            "model_path": str(model_row["model_path"]),
            "shap_dir": str(shap_dir),
            "importance_dashboard": str(shap_dir / "importance_dashboard.png"),
            "feature_importance_csv": str(shap_dir / "feature_importance.csv"),
            "group_importance_csv": str(shap_dir / "group_importance.csv"),
            "recommended_model_path": rec_lookup[age_key]["model_path"],
        }
        rows.append(row)

    return pd.DataFrame(rows)


def write_checklist(summary: pd.DataFrame) -> None:
    lines = [
        "# GBD Adolescent Depression SHAP Manuscript Checklist",
        "",
        "## Current Primary Analysis Status",
        "",
        "- Primary outcome: DALY rate, modeled with log1p transformation.",
        "- Primary model tag: v1 / group_attention_v1, selected by held-out 2020-2023 test R2_log.",
        "- Age strata: 10-14, 15-19, and 20-24 years.",
        "- Each DALY age-specific analysis table contains 6,936 rows and 9 modeled socio-ecological features.",
        "- SHAP outputs are available for each primary age-specific model using permutation SHAP with 64 background rows and 80 explained rows.",
        "",
        "## Model Performance To Report",
        "",
    ]

    for _, row in summary.iterrows():
        caution = ""
        try:
            r2_log = float(row["test_r2_log"])
        except ValueError:
            r2_log = 0.0
        if r2_log < 0.30:
            caution = " Interpret cautiously because held-out explanatory performance is modest."
        lines.append(
            f"- {row['age_group']} years: R2_log={row['test_r2_log']}, "
            f"RMSE_log={row['test_rmse_log']}, MAE_log={row['test_mae_log']}; "
            f"R2_raw={row['test_r2_raw']}.{caution}"
        )

    lines.extend(
        [
            "",
            "## SHAP Findings To Convert Into Results Text",
            "",
        ]
    )

    for _, row in summary.iterrows():
        lines.append(f"- {row['age_group']} years: {row['top_5_features_mean_abs_shap']}.")

    lines.extend(
        [
            "",
            "## Robustness And Sensitivity Checks Still Needed",
            "",
            "- Compare v1 primary models against v2 sensitivity models in text and supplementary material; current summary indicates v1 performs better by held-out R2_log in all three age groups.",
            "- Re-run SHAP or feature ranking on a larger explained sample if computation time allows, because the current SHAP summaries explain 80 rows per age group.",
            "- Check whether high missingness in World Bank predictors changes conclusions: internet users, education expenditure, and youth unemployment have substantial missingness in the merged tables.",
            "- For 10-14 years, explicitly document that child sexual abuse and intimate partner violence are structurally missing and should not be interpreted as absent or unimportant for that age group.",
            "- Add an ablation analysis without location_id and year controls, or report them separately, because context controls dominate total SHAP importance.",
            "- Consider sensitivity models using prevalence and incidence outcomes as secondary analyses if the manuscript needs broader disease-burden triangulation.",
            "- Avoid causal wording; describe SHAP findings as model-attributed associations in an ecological country-year panel.",
            "",
            "## Recommended Tables",
            "",
            "- Table 1: Data sources, age groups, time span, outcome and predictor definitions.",
            "- Table 2: Primary and sensitivity model performance by age group, using log-scale and raw-scale metrics.",
            "- Table 3: Top SHAP-ranked socio-ecological predictors by age group and feature domain.",
            "- Supplementary Table S1: Missingness and imputation summary for each predictor.",
            "- Supplementary Table S2: Full SHAP feature importance and group importance outputs.",
            "",
            "## Recommended Figures",
            "",
            "- Figure 1: Study workflow from GBD and World Bank data extraction through cleaning, modeling, and SHAP interpretation.",
            "- Figure 2: Held-out model performance comparison by age group, including v1 and v2.",
            "- Figure 3: SHAP feature importance panels for 10-14, 15-19, and 20-24 years.",
            "- Figure 4: SHAP dependence plots for the strongest recurring features, especially BMI, internet use, and PM2.5.",
            "- Supplementary Figure S1: Group-level SHAP importance by socio-ecological domain.",
            "- Supplementary Figure S2: Waterfall examples for high-burden country-year cases.",
            "",
            "## Manuscript Wording Guardrails",
            "",
            "- Use 'associated with higher/lower model-predicted DALY burden' rather than 'caused'.",
            "- State that location and year controls capture unmeasured geographical and temporal context, not modifiable risk factors.",
            "- For 20-24 years, report the lower R2_log transparently and frame interpretations as exploratory.",
            "- Make clear that 10-14 violence-variable interpretation is limited by structural missingness for CSA and IPV.",
            "- Mention that model interpretation was based on a sampled SHAP explanation set, while model performance used held-out prediction results.",
            "",
            "## Immediate Next Actions",
            "",
            "- Draft Results paragraph 1 from model performance metrics.",
            "- Draft Results paragraph 2 from age-specific SHAP top features.",
            "- Create a missingness/imputation table before finalizing Methods.",
            "- Decide whether location_id and year should stay in the primary SHAP figure or move to a control-only supplementary panel.",
            "- Prepare figure captions for the existing importance_dashboard.png files under each v1 SHAP directory.",
        ]
    )

    (PAPER_ASSETS / "next_manuscript_checklist.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    summary = build_summary()
    summary_path = PAPER_ASSETS / "paper_results_summary.csv"
    summary.to_csv(summary_path, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8-sig")
    write_checklist(summary)
    print(f"Wrote {summary_path}")
    print(f"Wrote {PAPER_ASSETS / 'next_manuscript_checklist.md'}")


if __name__ == "__main__":
    main()
