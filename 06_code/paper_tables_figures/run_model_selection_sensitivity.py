from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

try:
    from lightgbm import LGBMRegressor
except Exception as exc:  # pragma: no cover
    LGBMRegressor = None
    LIGHTGBM_IMPORT_ERROR = exc
else:
    LIGHTGBM_IMPORT_ERROR = None

try:
    from xgboost import XGBRegressor
except Exception as exc:  # pragma: no cover
    XGBRegressor = None
    XGBOOST_IMPORT_ERROR = exc
else:
    XGBOOST_IMPORT_ERROR = None

try:
    import statsmodels.api as sm
except Exception as exc:  # pragma: no cover
    sm = None
    STATSMODELS_IMPORT_ERROR = exc
else:
    STATSMODELS_IMPORT_ERROR = None


BASE = Path(r"D:\Desktop\GBD")
PROCESSED = BASE / "work" / "processed"
ASSETS = BASE / "outputs" / "paper_assets"
OUT = ASSETS / "sensitivity_model_selection_benchmarks.csv"
OUT_PIVOT = ASSETS / "sensitivity_model_selection_benchmarks_pivot.csv"
OUT_NOTE = ASSETS / "sensitivity_model_selection_notes_cn.md"

AGE_KEYS = ["10_14", "15_19", "20_24"]
OUTCOME_KEY = "daly"
TARGET_LOG = "target_daly_rate_log1p"
TARGET_RAW = "target_daly_rate"
CONTEXT_COLS = ["location_id", "year"]


def rmse(y_true, y_pred) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def metrics(y_log, pred_log) -> dict[str, float]:
    y_raw = np.expm1(y_log)
    pred_raw = np.expm1(pred_log)
    return {
        "test_rmse_log": rmse(y_log, pred_log),
        "test_mae_log": float(mean_absolute_error(y_log, pred_log)),
        "test_r2_log": float(r2_score(y_log, pred_log)),
        "test_rmse_raw": rmse(y_raw, pred_raw),
        "test_mae_raw": float(mean_absolute_error(y_raw, pred_raw)),
        "test_r2_raw": float(r2_score(y_raw, pred_raw)),
    }


def split_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["year"] <= 2016].copy()
    test = df[df["year"] >= 2020].copy()
    return train, test


def load_age(age_key: str) -> tuple[pd.DataFrame, list[str], dict]:
    input_path = PROCESSED / f"model_input_{age_key}_{OUTCOME_KEY}.csv"
    meta_path = PROCESSED / f"model_input_{age_key}_{OUTCOME_KEY}_meta.json"
    df = pd.read_csv(input_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols = list(meta["feature_cols"])
    for col in feature_cols + CONTEXT_COLS + [TARGET_LOG, TARGET_RAW]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Drop features that are structurally absent for an age group, such as CSA/IPV in 10-14.
    feature_cols = [col for col in feature_cols if not df[col].isna().all()]
    df = df.dropna(subset=["location_id", "year", TARGET_LOG, TARGET_RAW]).copy()
    return df, feature_cols, meta


def one_hot_encoder(dense: bool = False):
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    except TypeError:  # sklearn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=not dense)


def make_preprocessor(feature_cols: list[str], scale_numeric: bool, dense_output: bool = False) -> ColumnTransformer:
    numeric_cols = feature_cols + ["year"]
    numeric_steps = [("impute", SimpleImputer(strategy="mean"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", one_hot_encoder(dense=dense_output)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("loc", categorical_pipe, ["location_id"]),
        ],
        remainder="drop",
        sparse_threshold=0.0 if dense_output else 0.3,
    )


def candidate_models(feature_cols: list[str]) -> list[tuple[str, Pipeline | object, str]]:
    models: list[tuple[str, Pipeline | object, str]] = []
    models.append((
        "Ridge",
        Pipeline([
            ("prep", make_preprocessor(feature_cols, scale_numeric=True)),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ]),
        "linear_regularized",
    ))
    models.append((
        "RandomForest",
        Pipeline([
            ("prep", make_preprocessor(feature_cols, scale_numeric=False)),
            ("model", RandomForestRegressor(
                n_estimators=500,
                min_samples_leaf=3,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "tree_ensemble",
    ))
    models.append((
        "HistGradientBoosting",
        Pipeline([
            ("prep", make_preprocessor(feature_cols, scale_numeric=False)),
            ("to_dense", FunctionTransformer(lambda x: x.toarray() if hasattr(x, "toarray") else x, accept_sparse=True)),
            ("model", HistGradientBoostingRegressor(
                max_iter=450,
                learning_rate=0.04,
                l2_regularization=0.05,
                random_state=42,
            )),
        ]),
        "sklearn_boosting",
    ))
    if LGBMRegressor is not None:
        models.append((
            "LightGBM",
            Pipeline([
            ("prep", make_preprocessor(feature_cols, scale_numeric=False)),
                ("to_dense", FunctionTransformer(lambda x: x.toarray() if hasattr(x, "toarray") else x, accept_sparse=True)),
                ("model", LGBMRegressor(
                    n_estimators=700,
                    learning_rate=0.03,
                    num_leaves=31,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_alpha=0.05,
                    reg_lambda=0.2,
                    random_state=42,
                    n_jobs=-1,
                    verbosity=-1,
                )),
            ]),
            "tree_boosting",
        ))
    if XGBRegressor is not None:
        models.append((
            "XGBoost",
            Pipeline([
            ("prep", make_preprocessor(feature_cols, scale_numeric=False)),
                ("to_dense", FunctionTransformer(lambda x: x.toarray() if hasattr(x, "toarray") else x, accept_sparse=True)),
                ("model", XGBRegressor(
                    n_estimators=700,
                    learning_rate=0.03,
                    max_depth=4,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=-1,
                )),
            ]),
            "tree_boosting",
        ))
    return models


def run_sklearn_like(age_key: str, df: pd.DataFrame, feature_cols: list[str]) -> list[dict]:
    train, test = split_time(df)
    x_cols = feature_cols + CONTEXT_COLS
    y_train = train[TARGET_LOG].to_numpy(dtype=float)
    y_test = test[TARGET_LOG].to_numpy(dtype=float)
    records = []
    for model_name, model, model_family in candidate_models(feature_cols):
        rec = {
            "age_key": age_key,
            "outcome_key": OUTCOME_KEY,
            "model_name": model_name,
            "model_family": model_family,
            "split_strategy": "fixed_time_1990_2016_train_2020_2023_test",
            "n_train": len(train),
            "n_test": len(test),
            "feature_setting": "socioecological_plus_year_location",
            "status": "ok",
            "note": "",
        }
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(train[x_cols], y_train)
            pred = np.asarray(model.predict(test[x_cols]), dtype=float)
            rec.update(metrics(y_test, pred))
        except Exception as exc:
            rec["status"] = "failed"
            rec["note"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            for key in ["test_rmse_log", "test_mae_log", "test_r2_log", "test_rmse_raw", "test_mae_raw", "test_r2_raw"]:
                rec[key] = np.nan
        records.append(rec)
    return records


def run_lmm(age_key: str, df: pd.DataFrame, feature_cols: list[str]) -> dict:
    train, test = split_time(df)
    rec = {
        "age_key": age_key,
        "outcome_key": OUTCOME_KEY,
        "model_name": "LMM_location_random_intercept_year_linear",
        "model_family": "linear_mixed_model",
        "split_strategy": "fixed_time_1990_2016_train_2020_2023_test",
        "n_train": len(train),
        "n_test": len(test),
        "feature_setting": "socioecological_plus_year_location_random_intercept",
        "status": "ok",
        "note": "location_id random intercept; year included as standardized linear fixed effect for future-year prediction",
    }
    for key in ["test_rmse_log", "test_mae_log", "test_r2_log", "test_rmse_raw", "test_mae_raw", "test_r2_raw"]:
        rec[key] = np.nan
    if sm is None:
        rec["status"] = "skipped"
        rec["note"] = f"statsmodels unavailable: {STATSMODELS_IMPORT_ERROR}"
        return rec

    train = train.copy()
    test = test.copy()
    use_cols = list(feature_cols)
    mu = train[use_cols].mean()
    sigma = train[use_cols].std().replace(0, 1.0)
    train[use_cols] = (train[use_cols] - mu) / sigma
    test[use_cols] = (test[use_cols] - mu) / sigma
    train[use_cols] = train[use_cols].fillna(0.0)
    test[use_cols] = test[use_cols].fillna(0.0)
    y_min = float(train["year"].min())
    y_rng = max(1.0, float(train["year"].max() - train["year"].min()))
    train["year_scaled"] = (train["year"] - y_min) / y_rng
    test["year_scaled"] = (test["year"] - y_min) / y_rng
    exog_cols = use_cols + ["year_scaled"]
    try:
        exog_train = sm.add_constant(train[exog_cols], has_constant="add")
        exog_test = sm.add_constant(test[exog_cols], has_constant="add")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sm.MixedLM(train[TARGET_LOG].astype(float), exog_train.astype(float), groups=train["location_id"].astype(str))
            result = model.fit(reml=False, method="lbfgs", maxiter=250, disp=False)
        fixed = np.asarray(exog_test.astype(float)) @ np.asarray(result.fe_params)
        re = result.random_effects
        offsets = []
        for loc in test["location_id"].astype(str):
            val = re.get(loc)
            if val is None:
                offsets.append(0.0)
            else:
                offsets.append(float(np.asarray(val)[0]))
        pred = fixed + np.asarray(offsets)
        rec.update(metrics(test[TARGET_LOG].to_numpy(dtype=float), pred))
        if not getattr(result, "converged", False):
            rec["note"] += "; optimizer did not fully converge"
    except Exception as exc:
        rec["status"] = "failed"
        rec["note"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    return rec


def append_existing_deep_learning(records: list[dict]) -> None:
    comparison_path = ASSETS / "model_comparison_daly.csv"
    if not comparison_path.exists():
        comparison_path = BASE / "work" / "models" / "model_comparison_daly.csv"
    df = pd.read_csv(comparison_path)
    df = df[df["outcome_key"] == OUTCOME_KEY].copy()
    name_map = {"v1": "GANN-v1", "v2": "SEI-v2"}
    family_map = {"v1": "deep_learning_primary", "v2": "deep_learning_sensitivity"}
    for _, row in df.iterrows():
        records.append({
            "age_key": row["age_key"],
            "outcome_key": row["outcome_key"],
            "model_name": name_map.get(str(row["model_tag"]), str(row["model_tag"])),
            "model_family": family_map.get(str(row["model_tag"]), "deep_learning"),
            "split_strategy": "fixed_time_1990_2016_train_2020_2023_test",
            "n_train": np.nan,
            "n_test": np.nan,
            "feature_setting": "socioecological_group_attention_plus_year_location",
            "status": "ok_existing",
            "note": str(row.get("architecture_version", "")),
            "test_rmse_log": float(row["test_rmse_log"]),
            "test_mae_log": float(row["test_mae_log"]),
            "test_r2_log": float(row["test_r2_log"]),
            "test_rmse_raw": float(row["test_rmse_raw"]),
            "test_mae_raw": float(row["test_mae_raw"]),
            "test_r2_raw": float(row["test_r2_raw"]),
        })


def write_note(results: pd.DataFrame) -> None:
    ok = results[results["status"].isin(["ok", "ok_existing"])].copy()
    best = ok.sort_values(["age_key", "test_r2_log"], ascending=[True, False]).groupby("age_key").head(3)
    lines = [
        "# 敏感性分析结果说明",
        "",
        "本次补充完成了模型选择敏感性分析：在既有 GANN-v1 与 SEI-v2 深度学习结果基础上，加入 Ridge、RandomForest、HistGradientBoosting、LightGBM 和线性混合模型作为基准学习器。XGBoost 若在当前 Python 环境不可用，则暂不写入正文结果，不影响其余基准模型比较。",
        "",
        "## 各年龄组 R2_log 排名前三模型",
        "",
    ]
    for age_key in AGE_KEYS:
        sub = best[best["age_key"] == age_key]
        lines.append(f"### {age_key.replace('_', '-')}")
        for _, row in sub.iterrows():
            lines.append(
                f"- {row['model_name']}: R2_log={row['test_r2_log']:.3f}, "
                f"RMSE_log={row['test_rmse_log']:.3f}, MAE_log={row['test_mae_log']:.3f}, "
                f"R2_raw={row['test_r2_raw']:.3f}"
            )
        lines.append("")
    skipped = results[~results["status"].isin(["ok", "ok_existing"])]
    if not skipped.empty:
        lines.append("## 未完成或跳过项")
        for _, row in skipped.iterrows():
            lines.append(f"- {row['age_key']} {row['model_name']}: {row['status']}；{row['note']}")
        lines.append("")
    lines.append("建议将核心结果整理为正文表4，并在表下直接解释 GANN-v1 与最佳传统基准模型的差异；不另设补充表。")
    OUT_NOTE.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    records: list[dict] = []
    for age_key in AGE_KEYS:
        df, feature_cols, _ = load_age(age_key)
        records.extend(run_sklearn_like(age_key, df, feature_cols))
        records.append(run_lmm(age_key, df, feature_cols))
    append_existing_deep_learning(records)

    results = pd.DataFrame(records)
    ordered_cols = [
        "age_key", "outcome_key", "model_name", "model_family", "split_strategy",
        "feature_setting", "status", "n_train", "n_test",
        "test_rmse_log", "test_mae_log", "test_r2_log",
        "test_rmse_raw", "test_mae_raw", "test_r2_raw", "note",
    ]
    results = results[ordered_cols].sort_values(["age_key", "test_r2_log", "model_name"], ascending=[True, False, True])
    results.to_csv(OUT, index=False, encoding="utf-8-sig")

    pivot = results.pivot_table(index="model_name", columns="age_key", values="test_r2_log", aggfunc="first")
    pivot = pivot.reindex(columns=AGE_KEYS)
    pivot.to_csv(OUT_PIVOT, encoding="utf-8-sig")
    write_note(results)
    print(OUT)
    print(OUT_PIVOT)
    print(OUT_NOTE)
    print(results[["age_key", "model_name", "status", "test_r2_log", "test_rmse_log", "test_mae_log", "test_r2_raw"]].to_string(index=False))


if __name__ == "__main__":
    main()
