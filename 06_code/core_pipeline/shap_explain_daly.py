from __future__ import annotations

import argparse
import json
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import torch
except (ModuleNotFoundError, OSError) as exc:  # pragma: no cover
    torch = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None

try:
    import shap
except ModuleNotFoundError as exc:  # pragma: no cover
    shap = None
    SHAP_IMPORT_ERROR = exc
else:
    SHAP_IMPORT_ERROR = None

from deep_daly_model import build_model_for_checkpoint

from path_config import PACKAGE_ROOT, PROCESSED_DIR, MODEL_DIR, PSHAP_DIR

BASE = PACKAGE_ROOT
PROCESSED = PROCESSED_DIR
MODELS = MODEL_DIR
MODEL_WEIGHTS = MODELS / "model_weights"
PREDICTIONS = MODELS / "predictions"
SHAP_MANIFESTS = MODELS / "shap_manifests"
OUTPUTS = PSHAP_DIR

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    }
)


def _resolve_paths(age_key: str, outcome_key: str) -> dict[str, Path]:
    suffix = f"{age_key}_{outcome_key}"
    fig_dir = OUTPUTS / f"shap_{suffix}"
    return {
        "suffix": suffix,
        "input_path": PROCESSED / f"model_input_{suffix}.csv",
        "meta_path": PROCESSED / "metadata" / f"model_input_{suffix}_meta.json",
        "manifest_path": SHAP_MANIFESTS / f"shap_manifest_{suffix}.json",
        "checkpoint_path": MODEL_WEIGHTS / f"best_{suffix}_model.pt",
        "prediction_path": PREDICTIONS / f"predictions_{suffix}.csv",
        "fig_dir": fig_dir,
    }


def _resolve_tagged_paths(age_key: str, outcome_key: str, model_tag: str | None) -> dict[str, Path]:
    suffix = f"{age_key}_{outcome_key}"
    if not model_tag:
        return _resolve_paths(age_key, outcome_key)
    tagged_suffix = f"{suffix}_{model_tag}"
    fig_dir = OUTPUTS / f"shap_{tagged_suffix}"
    return {
        "suffix": tagged_suffix,
        "input_path": PROCESSED / f"model_input_{suffix}.csv",
        "meta_path": PROCESSED / "metadata" / f"model_input_{suffix}_meta.json",
        "manifest_path": SHAP_MANIFESTS / f"shap_manifest_{tagged_suffix}.json",
        "checkpoint_path": MODEL_WEIGHTS / f"best_{tagged_suffix}_model.pt",
        "prediction_path": PREDICTIONS / f"predictions_{tagged_suffix}.csv",
        "fig_dir": fig_dir,
    }


def _torch_load(path: Path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _load_artifacts(paths: dict[str, Path]):
    if torch is None:
        raise RuntimeError(f"torch not available: {TORCH_IMPORT_ERROR}")
    if shap is None:
        raise RuntimeError(f"shap not available: {SHAP_IMPORT_ERROR}")
    df = pd.read_csv(paths["input_path"])
    meta = json.loads(paths["meta_path"].read_text(encoding="utf-8")) if paths["meta_path"].exists() else {}
    manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    checkpoint = _torch_load(paths["checkpoint_path"], map_location="cpu")
    return df, meta, manifest, checkpoint


def _rebuild_model(manifest, checkpoint):
    group_dims = manifest["group_dims"]
    hidden_dim = checkpoint["config"]["hidden_dim"]
    dropout = checkpoint["config"]["dropout"]
    year_min = checkpoint["year_min"]
    year_max = checkpoint["year_max"]
    n_locations = len(checkpoint["location_vocab"])
    model = build_model_for_checkpoint(
        group_dims=group_dims,
        hidden_dim=hidden_dim,
        dropout=dropout,
        n_locations=n_locations,
        year_min=year_min,
        year_max=year_max,
        architecture=checkpoint.get("architecture_version") or manifest.get("architecture_version"),
        state_dict=checkpoint.get("model_state_dict"),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _build_raw_matrix(df: pd.DataFrame, manifest: dict) -> np.ndarray:
    feature_cols = manifest["feature_cols"]
    temp = df.copy()
    for col in feature_cols + ["location_id", "year"]:
        temp[col] = pd.to_numeric(temp[col], errors="coerce")
    temp = temp[feature_cols + ["location_id", "year"]].copy()
    return temp.to_numpy(dtype=np.float32)


def _predict_fn_factory(model, manifest, checkpoint):
    feature_cols = manifest["feature_cols"]
    mu = pd.Series(manifest["normalization"]["mean"], index=feature_cols).reindex(feature_cols)
    sigma = pd.Series(manifest["normalization"]["std"], index=feature_cols).reindex(feature_cols)
    mu_values = mu.to_numpy(dtype=np.float32)
    sigma_values = sigma.to_numpy(dtype=np.float32)
    sigma_values = np.where(np.isfinite(sigma_values) & (sigma_values != 0), sigma_values, 1.0)
    loc_vocab = checkpoint["location_vocab"]
    year_min = float(checkpoint["year_min"])

    def predict_fn(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        x_num_raw = arr[:, : len(feature_cols)]
        location_raw = arr[:, len(feature_cols)]
        year_raw = arr[:, len(feature_cols) + 1]
        x_num_std = (x_num_raw - mu_values) / sigma_values
        x_num_std = np.nan_to_num(x_num_std, nan=0.0, posinf=0.0, neginf=0.0)
        location_idx = np.array([loc_vocab.get(int(round(v)), 0) for v in location_raw], dtype=np.int64)
        year_t = np.nan_to_num(year_raw, nan=year_min).astype(np.float32)
        with torch.no_grad():
            mean, _, _ = model(
                torch.tensor(x_num_std, dtype=torch.float32),
                torch.tensor(location_idx, dtype=torch.long),
                torch.tensor(year_t, dtype=torch.float32),
            )
        return mean.cpu().numpy().reshape(-1)

    return predict_fn


def _group_specs(manifest: dict) -> dict[str, list[str]]:
    specs = dict(manifest["feature_groups"])
    specs["context_controls"] = ["location_id", "year"]
    return specs


def _feature_group_lookup(manifest: dict) -> dict[str, str]:
    lookup = {}
    for group_name, cols in manifest["feature_groups"].items():
        for col in cols:
            lookup[col] = group_name
    return lookup


def _plot_bar(series: pd.Series, title: str, xlabel: str, out_path: Path, color: str):
    fig, ax = plt.subplots(figsize=(8.8, max(4.2, 0.34 * len(series))))
    order = series.sort_values(ascending=True)
    ax.barh(order.index, order.values, color=color)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_dashboard(group_summary: pd.Series, feature_importance: pd.Series, control_importance: pd.Series, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    plots = [
        (group_summary, "Grouped SHAP", "#2a6fdb"),
        (feature_importance, "Feature SHAP", "#d95f02"),
        (control_importance, "Context controls", "#7570b3"),
    ]
    for ax, (series, title, color) in zip(axes, plots):
        order = series.sort_values(ascending=True)
        ax.barh(order.index, order.values, color=color)
        ax.set_title(title)
        ax.set_xlabel("Mean absolute SHAP")
        ax.set_ylabel("")
        ax.grid(axis="x", linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_dependence(
    df: pd.DataFrame,
    feature_name: str,
    shap_vals: np.ndarray,
    out_path: Path,
    color_feature: str | None = None,
):
    values = pd.to_numeric(df[feature_name], errors="coerce").to_numpy(dtype=float)
    shap_vals = np.asarray(shap_vals, dtype=float)
    mask = np.isfinite(values) & np.isfinite(shap_vals)
    color_values = None
    color_label = None
    if color_feature and color_feature in df.columns:
        color_values = pd.to_numeric(df[color_feature], errors="coerce").to_numpy(dtype=float)
        mask &= np.isfinite(color_values)
        color_label = "SDI" if color_feature == "sdi" else ("Year" if color_feature == "year" else color_feature)
    fig, ax = plt.subplots(figsize=(7.4, 5.3))
    if color_values is None or np.nanmin(color_values[mask]) == np.nanmax(color_values[mask]):
        ax.scatter(values[mask], shap_vals[mask], s=18, alpha=0.55, color="#1b9e77", edgecolors="none")
    else:
        sc = ax.scatter(
            values[mask],
            shap_vals[mask],
            c=color_values[mask],
            cmap="viridis",
            s=18,
            alpha=0.72,
            edgecolors="none",
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        if color_label:
            cbar.set_label(color_label)
    ax.set_title(f"SHAP dependence: {feature_name}")
    ax.set_xlabel(feature_name)
    ax.set_ylabel("SHAP value")
    ax.grid(True, linestyle="--", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_waterfall(feature_names: list[str], shap_vals: np.ndarray, out_path: Path, title: str):
    order = np.argsort(np.abs(shap_vals))[::-1]
    feature_names = np.array(feature_names)[order]
    shap_vals = np.array(shap_vals)[order]
    colors = ["#1b9e77" if v >= 0 else "#d95f02" for v in shap_vals]
    fig, ax = plt.subplots(figsize=(10.4, max(4.8, 0.36 * len(shap_vals))))
    ax.barh(range(len(shap_vals)), shap_vals[::-1], color=colors[::-1])
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(feature_names[::-1])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Explain the grouped deep model with SHAP.")
    parser.add_argument("--age-key", default="15_19", choices=sorted({"10_14", "15_19", "20_24"}))
    parser.add_argument("--outcome-key", default="daly", choices=sorted({"daly", "prevalence", "incidence"}))
    parser.add_argument("--background-size", type=int, default=64)
    parser.add_argument("--sample-size", type=int, default=80)
    parser.add_argument("--max-evals", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-tag", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    paths = _resolve_tagged_paths(args.age_key, args.outcome_key, args.model_tag)
    fig_dir = paths["fig_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    if torch is None or shap is None:
        note = {
            "status": "skipped",
            "reason": f"torch={TORCH_IMPORT_ERROR}, shap={SHAP_IMPORT_ERROR}",
            "age_key": args.age_key,
            "outcome_key": args.outcome_key,
        }
        (fig_dir / "dependency_check.json").write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(note, ensure_ascii=False, indent=2))
        return

    df, meta, manifest, checkpoint = _load_artifacts(paths)
    model = _rebuild_model(manifest, checkpoint)
    feature_cols = manifest["feature_cols"]
    group_specs = _group_specs(manifest)
    feature_lookup = _feature_group_lookup(manifest)
    raw_cols = feature_cols + ["location_id", "year"]

    train_df = df[df["year"] <= 2016].copy()
    test_df = df[df["year"] >= 2020].copy()
    if test_df.empty:
        test_df = df.copy()
    background_df = train_df.sample(min(args.background_size, len(train_df)), random_state=args.seed).copy()
    explain_df = test_df.sample(min(args.sample_size, len(test_df)), random_state=args.seed).copy()

    background = _build_raw_matrix(background_df[raw_cols], manifest)
    explain_matrix = _build_raw_matrix(explain_df[raw_cols], manifest)
    predict_fn = _predict_fn_factory(model, manifest, checkpoint)

    masker = shap.maskers.Independent(background)
    explainer = shap.Explainer(predict_fn, masker, algorithm="permutation")
    explanation = explainer(explain_matrix, max_evals=args.max_evals)
    shap_values = np.asarray(explanation.values)
    if shap_values.ndim == 3:
        shap_values = shap_values[..., 0]

    feature_values = shap_values[:, : len(feature_cols)]
    control_values = shap_values[:, len(feature_cols):]

    feature_importance = pd.Series(np.abs(feature_values).mean(axis=0), index=feature_cols)
    feature_signed = pd.Series(feature_values.mean(axis=0), index=feature_cols)
    control_importance = pd.Series(np.abs(control_values).mean(axis=0), index=["location_id", "year"])
    control_signed = pd.Series(control_values.mean(axis=0), index=["location_id", "year"])

    feature_summary = pd.DataFrame(
        {
            "feature": feature_cols,
            "group": [feature_lookup.get(col, "other") for col in feature_cols],
            "mean_abs_shap": feature_importance.values,
            "mean_shap": feature_signed.values,
            "std_shap": feature_values.std(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    group_rows = []
    for group_name, cols in group_specs.items():
        idxs = [raw_cols.index(c) for c in cols if c in raw_cols]
        if not idxs:
            continue
        group_signed = shap_values[:, idxs].sum(axis=1)
        group_mean_abs = float(np.abs(group_signed).mean())
        group_feature_abs = pd.Series(np.abs(shap_values[:, idxs]).mean(axis=0), index=[raw_cols[i] for i in idxs])
        denom = float(group_feature_abs.sum()) if float(group_feature_abs.sum()) != 0 else 1.0
        for feat_name, feat_abs in group_feature_abs.items():
            share = float(feat_abs / denom)
            group_rows.append(
                {
                    "group": group_name,
                    "feature": feat_name,
                    "mean_abs_shap": float(feat_abs),
                    "mean_shap": float(shap_values[:, raw_cols.index(feat_name)].mean()),
                    "within_group_share": share,
                    "hierarchical_score": float(group_mean_abs * share),
                    "group_mean_abs_shap": group_mean_abs,
                }
            )
    hierarchy_df = pd.DataFrame(group_rows).sort_values(["group", "hierarchical_score"], ascending=[True, False])

    feature_importance_path = fig_dir / "feature_importance.csv"
    feature_summary_path = fig_dir / "feature_summary.csv"
    control_importance_path = fig_dir / "control_importance.csv"
    control_summary_path = fig_dir / "control_summary.csv"
    group_importance_path = fig_dir / "group_importance.csv"
    hierarchy_path = fig_dir / "hierarchical_decomposition.csv"
    importance_dashboard_path = fig_dir / "importance_dashboard.png"

    pd.DataFrame({"feature": feature_importance.index, "mean_abs_shap": feature_importance.values}).to_csv(
        feature_importance_path, index=False, encoding="utf-8-sig"
    )
    feature_summary.to_csv(feature_summary_path, index=False, encoding="utf-8-sig")
    pd.DataFrame({"control": control_importance.index, "mean_abs_shap": control_importance.values}).to_csv(
        control_importance_path, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        {
            "control": control_importance.index,
            "mean_abs_shap": control_importance.values,
            "mean_shap": control_signed.values,
        }
    ).to_csv(control_summary_path, index=False, encoding="utf-8-sig")
    group_summary = hierarchy_df.groupby("group", as_index=False)["group_mean_abs_shap"].max().rename(columns={"group_mean_abs_shap": "mean_abs_shap"})
    group_summary.to_csv(group_importance_path, index=False, encoding="utf-8-sig")
    hierarchy_df.to_csv(hierarchy_path, index=False, encoding="utf-8-sig")

    _plot_dashboard(
        group_summary.set_index("group")["mean_abs_shap"],
        feature_importance,
        control_importance,
        importance_dashboard_path,
    )
    _plot_bar(group_summary.set_index("group")["mean_abs_shap"], "Grouped SHAP importance", "Mean absolute SHAP", fig_dir / "group_importance.png", "#2a6fdb")
    _plot_bar(feature_importance, "Feature-level SHAP importance", "Mean absolute SHAP", fig_dir / "feature_importance.png", "#d95f02")
    _plot_bar(control_importance, "Context control importance", "Mean absolute SHAP", fig_dir / "control_importance.png", "#7570b3")

    top_feature = feature_importance.sort_values(ascending=False).index[0]
    top_feature_path = fig_dir / f"dependence_{top_feature}.png"
    color_feature = "sdi" if "sdi" in explain_df.columns else ("year" if "year" in explain_df.columns else None)
    _plot_dependence(
        explain_df,
        top_feature,
        shap_values[:, raw_cols.index(top_feature)],
        top_feature_path,
        color_feature=color_feature,
    )

    row_idx = int(np.argmax(np.abs(feature_values).sum(axis=1)))
    waterfall_path = fig_dir / "waterfall_top_case.png"
    _plot_waterfall(feature_cols, feature_values[row_idx], waterfall_path, "Top-case SHAP waterfall")

    shap_matrix_path = fig_dir / "sample_shap_values.csv"
    pd.DataFrame(shap_values, columns=raw_cols).to_csv(shap_matrix_path, index=False, encoding="utf-8-sig")

    summary = {
        "age_key": args.age_key,
        "outcome_key": args.outcome_key,
        "model_tag": args.model_tag,
        "n_background": int(len(background_df)),
        "n_explained": int(len(explain_df)),
        "algorithm": "permutation",
        "max_evals": int(args.max_evals),
        "top_feature": top_feature,
        "feature_importance_path": str(feature_importance_path),
        "feature_summary_path": str(feature_summary_path),
        "control_importance_path": str(control_importance_path),
        "control_summary_path": str(control_summary_path),
        "group_importance_path": str(group_importance_path),
        "hierarchy_path": str(hierarchy_path),
        "importance_dashboard_path": str(importance_dashboard_path),
        "sample_shap_matrix_path": str(shap_matrix_path),
        "figure_dir": str(fig_dir),
        "model_path": str(paths["checkpoint_path"]),
        "manifest_path": str(paths["manifest_path"]),
        "architecture_version": checkpoint.get("architecture_version") or manifest.get("architecture_version") or "group_attention_v1",
        "meta_rows": int(len(df)),
    }
    (fig_dir / "shap_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
