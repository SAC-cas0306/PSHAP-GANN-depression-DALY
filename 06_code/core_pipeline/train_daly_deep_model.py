from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import argparse
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
except (ModuleNotFoundError, OSError) as exc:  # pragma: no cover - runtime guard
    torch = None
    Dataset = object  # type: ignore[misc, assignment]
    DataLoader = None  # type: ignore[assignment]
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None

from deep_daly_model import (
    ARCHITECTURE_VERSION,
    INTERACTION_ARCHITECTURE_VERSION,
    LEGACY_ARCHITECTURE_VERSION,
    WIDE_TEMPORAL_GRAPH_VERSION,
    build_model_for_checkpoint,
)

from path_config import PACKAGE_ROOT, PROCESSED_DIR, MODEL_DIR

BASE = PACKAGE_ROOT
PROCESSED = PROCESSED_DIR
MODELS = MODEL_DIR
MODEL_WEIGHTS = MODELS / "model_weights"
PREDICTIONS = MODELS / "predictions"
SHAP_MANIFESTS = MODELS / "shap_manifests"
TRAINING_LOGS = MODELS / "training_logs"
for _directory in (MODEL_WEIGHTS, PREDICTIONS, SHAP_MANIFESTS, TRAINING_LOGS):
    _directory.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    age_key: str = "15_19"
    outcome_key: str = "daly"
    architecture: str = ARCHITECTURE_VERSION
    model_tag: Optional[str] = None
    feature_mode: str = "basic"
    batch_size: int = 32
    epochs: int = 120
    lr: float = 1e-3
    weight_decay: float = 1e-5
    hidden_dim: int = 96
    dropout: float = 0.15
    patience: int = 15
    seed: int = 42
    use_gpu: bool = True
    attn_entropy_weight: float = 0.01
    calibration_alpha: float = 0.1
    mean_loss_weight: float = 0.15
    gradient_clip: float = 1.0
    lr_scheduler_patience: int = 5


class TabularDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, feature_cols: List[str], target_col: str, location_vocab: Dict[int, int]):
        self.frame = frame.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.location_vocab = location_vocab

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        x_num = torch.tensor(row[self.feature_cols].to_numpy(dtype=np.float32), dtype=torch.float32)
        loc_idx = self.location_vocab.get(int(row["location_id"]), 0)
        year = torch.tensor(float(row["year"]), dtype=torch.float32)
        y = torch.tensor(float(row[self.target_col]), dtype=torch.float32)
        return {
            "x_num": x_num,
            "location_id": torch.tensor(loc_idx, dtype=torch.long),
            "year": year,
            "y": y,
        }


class HierarchicalSHAPSkeleton:
    """Keeps model metadata aligned with grouped SHAP post-processing."""

    def __init__(
        self,
        feature_cols: List[str],
        group_dims: Dict[str, int],
        feature_groups: Dict[str, List[str]],
        mean: pd.Series,
        std: pd.Series,
        architecture_version: str,
    ):
        self.feature_cols = feature_cols
        self.group_dims = group_dims
        self.feature_groups = feature_groups
        self.mean = mean
        self.std = std
        self.architecture_version = architecture_version

    def export_manifest(self, path: Path, extra: dict | None = None) -> None:
        payload = {
            "feature_cols": self.feature_cols,
            "group_dims": self.group_dims,
            "feature_groups": self.feature_groups,
            "normalization": {
                "mean": self.mean.to_dict(),
                "std": self.std.to_dict(),
            },
            "architecture_version": self.architecture_version,
            "note": "Grouped SHAP can be computed over the socio-ecological interaction attention network inputs.",
        }
        if extra:
            payload.update(extra)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def gaussian_nll(mean, log_var, target):
    return torch.mean(0.5 * (log_var + (target - mean) ** 2 * torch.exp(-log_var)))


def attention_entropy(attn_weights):
    eps = 1e-8
    return (-attn_weights * torch.log(attn_weights.clamp_min(eps))).sum(dim=1).mean()


def set_seed(seed: int):
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def split_panel(df: pd.DataFrame):
    years = sorted(df["year"].unique().tolist())
    train_years = [y for y in years if y <= 2016]
    val_years = [y for y in years if 2017 <= y <= 2019]
    test_years = [y for y in years if y >= 2020]
    return (
        df[df["year"].isin(train_years)].copy(),
        df[df["year"].isin(val_years)].copy(),
        df[df["year"].isin(test_years)].copy(),
    )


def build_location_vocab(df: pd.DataFrame):
    locs = sorted(df["location_id"].dropna().astype(int).unique().tolist())
    return {loc: i + 1 for i, loc in enumerate(locs)}


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2}


def evaluate(model, loader, device):
    model.eval()
    ys = []
    preds = []
    with torch.no_grad():
        for batch in loader:
            x_num = batch["x_num"].to(device)
            loc = batch["location_id"].to(device)
            year = batch["year"].to(device)
            y = batch["y"].to(device)
            mean, _, _ = model(x_num, loc, year)
            ys.append(y.cpu().numpy())
            preds.append(mean.cpu().numpy())
    return evaluate_predictions(np.concatenate(ys), np.concatenate(preds))


def predict_with_uncertainty(model, loader, device):
    model.eval()
    y_true = []
    means = []
    sigmas = []
    with torch.no_grad():
        for batch in loader:
            x_num = batch["x_num"].to(device)
            loc = batch["location_id"].to(device)
            year = batch["year"].to(device)
            y = batch["y"].to(device)
            mean, log_var, _ = model(x_num, loc, year)
            sigma = torch.exp(0.5 * log_var)
            y_true.append(y.cpu().numpy())
            means.append(mean.cpu().numpy())
            sigmas.append(sigma.cpu().numpy())
    return np.concatenate(y_true), np.concatenate(means), np.concatenate(sigmas)


def _resolve_paths(age_key: str, outcome_key: str, feature_mode: str) -> Tuple[Path, Path]:
    suffix = f"{age_key}_{outcome_key}"
    if feature_mode != "basic":
        suffix = f"{suffix}_{feature_mode}"
    return (
        PROCESSED / f"model_input_{suffix}.csv",
        PROCESSED / "metadata" / f"model_input_{suffix}_meta.json",
    )


def _normalise_architecture(value: str) -> str:
    aliases = {
        "v1": LEGACY_ARCHITECTURE_VERSION,
        "legacy": LEGACY_ARCHITECTURE_VERSION,
        LEGACY_ARCHITECTURE_VERSION: LEGACY_ARCHITECTURE_VERSION,
        "v2": INTERACTION_ARCHITECTURE_VERSION,
        "interaction": INTERACTION_ARCHITECTURE_VERSION,
        INTERACTION_ARCHITECTURE_VERSION: INTERACTION_ARCHITECTURE_VERSION,
        "v3": WIDE_TEMPORAL_GRAPH_VERSION,
        "wide": WIDE_TEMPORAL_GRAPH_VERSION,
        "temporal": WIDE_TEMPORAL_GRAPH_VERSION,
        WIDE_TEMPORAL_GRAPH_VERSION: WIDE_TEMPORAL_GRAPH_VERSION,
        ARCHITECTURE_VERSION: WIDE_TEMPORAL_GRAPH_VERSION,
    }
    try:
        return aliases[value]
    except KeyError as exc:
        valid = ", ".join(sorted(aliases))
        raise ValueError(f"Unknown architecture '{value}'. Valid values: {valid}") from exc


def _default_model_tag(architecture_version: str) -> str:
    if architecture_version == LEGACY_ARCHITECTURE_VERSION:
        return "v1"
    if architecture_version == INTERACTION_ARCHITECTURE_VERSION:
        return "v2"
    return "v3"


def _model_tag(config: TrainConfig, architecture_version: str) -> str:
    return (config.model_tag or _default_model_tag(architecture_version)).strip()


def _tagged_suffix(age_key: str, outcome_key: str, model_tag: str, feature_mode: str) -> str:
    suffix = f"{age_key}_{outcome_key}"
    if model_tag:
        suffix = f"{suffix}_{model_tag}"
    if feature_mode != "basic":
        suffix = f"{suffix}_{feature_mode}"
    return suffix


def _resolve_output_paths(config: TrainConfig, architecture_version: str) -> dict[str, Path | str]:
    model_tag = _model_tag(config, architecture_version)
    output_suffix = _tagged_suffix(config.age_key, config.outcome_key, model_tag, config.feature_mode)
    return {
        "model_tag": model_tag,
        "checkpoint_path": MODEL_WEIGHTS / f"best_{output_suffix}_model.pt",
        "prediction_path": PREDICTIONS / f"predictions_{output_suffix}.csv",
        "manifest_path": SHAP_MANIFESTS / f"shap_manifest_{output_suffix}.json",
        "history_path": TRAINING_LOGS / f"training_history_{output_suffix}.json",
        "note_path": TRAINING_LOGS / f"training_note_{output_suffix}.json",
    }


def _torch_load(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _maybe_inv(x: np.ndarray, target_col: str) -> np.ndarray:
    return np.expm1(x) if target_col.endswith("_log1p") else x


def train(config: TrainConfig):
    if torch is None:
        raise RuntimeError(f"torch is not available: {TORCH_IMPORT_ERROR}")

    set_seed(config.seed)
    architecture_version = _normalise_architecture(config.architecture)
    output_paths = _resolve_output_paths(config, architecture_version)
    model_tag = str(output_paths["model_tag"])

    input_path, meta_path = _resolve_paths(config.age_key, config.outcome_key, config.feature_mode)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing model input: {input_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta file: {meta_path}")

    df = pd.read_csv(input_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.setdefault("feature_mode", config.feature_mode)
    meta.setdefault("architecture_version", architecture_version)

    feature_cols = meta["feature_cols"]
    target_col = meta["target_col"]
    feature_groups = meta["feature_groups"]
    group_dims = {name: len(cols) for name, cols in feature_groups.items()}

    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    nonempty_feature_cols = [c for c in feature_cols if not df[c].isna().all()]
    dropped = [c for c in feature_cols if c not in nonempty_feature_cols]
    if dropped:
        feature_cols = nonempty_feature_cols
        feature_groups = {
            name: [c for c in cols if c in feature_cols]
            for name, cols in feature_groups.items()
            if any(c in feature_cols for c in cols)
        }
        group_dims = {name: len(cols) for name, cols in feature_groups.items()}
        meta["feature_cols"] = feature_cols
        meta["feature_groups"] = feature_groups
        meta["dropped_all_nan_cols"] = dropped

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=["location_id", "year", target_col]).copy()

    train_df, val_df, test_df = split_panel(df)
    location_vocab = build_location_vocab(train_df)

    mu = train_df[feature_cols].mean()
    sigma = train_df[feature_cols].std().replace(0, 1.0)
    for frame in [train_df, val_df, test_df]:
        frame[feature_cols] = (frame[feature_cols] - mu) / sigma
        frame[feature_cols] = frame[feature_cols].fillna(0.0)

    train_loader = DataLoader(TabularDataset(train_df, feature_cols, target_col, location_vocab), batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(TabularDataset(val_df, feature_cols, target_col, location_vocab), batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(TabularDataset(test_df, feature_cols, target_col, location_vocab), batch_size=config.batch_size, shuffle=False)

    device = torch.device("cuda" if (config.use_gpu and torch.cuda.is_available()) else "cpu")
    model = build_model_for_checkpoint(
        group_dims=group_dims,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
        n_locations=len(location_vocab),
        year_min=int(df["year"].min()),
        year_max=int(df["year"].max()),
        architecture=architecture_version,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=config.lr_scheduler_patience,
    )
    n_parameters = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    best_rmse = float("inf")
    patience = 0
    best_path = output_paths["checkpoint_path"]

    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            x_num = batch["x_num"].to(device)
            loc = batch["location_id"].to(device)
            year = batch["year"].to(device)
            y = batch["y"].to(device)
            mean, log_var, attn_weights = model(x_num, loc, year)
            mean_loss = torch.nn.functional.smooth_l1_loss(mean, y)
            loss = (
                gaussian_nll(mean, log_var, y)
                + config.mean_loss_weight * mean_loss
                + config.attn_entropy_weight * attention_entropy(attn_weights)
            )
            optimizer.zero_grad()
            loss.backward()
            if config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            losses.append(loss.item())

        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["rmse"])
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "lr": float(optimizer.param_groups[0]["lr"]),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(record)
        print(record)

        if val_metrics["rmse"] < best_rmse:
            best_rmse = val_metrics["rmse"]
            patience = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "feature_cols": feature_cols,
                    "group_dims": group_dims,
                    "location_vocab": location_vocab,
                    "mu": mu.to_dict(),
                    "sigma": sigma.to_dict(),
                    "year_min": int(df["year"].min()),
                    "year_max": int(df["year"].max()),
                    "config": config.__dict__,
                    "meta": meta,
                    "architecture_version": architecture_version,
                    "model_tag": model_tag,
                    "feature_mode": config.feature_mode,
                    "n_parameters": n_parameters,
                },
                best_path,
            )
        else:
            patience += 1
            if patience >= config.patience:
                break

    ckpt = _torch_load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device)

    val_true, val_mean, val_sigma = predict_with_uncertainty(model, val_loader, device)
    test_true, test_mean, test_sigma = predict_with_uncertainty(model, test_loader, device)
    val_abs_resid = np.abs(val_true - val_mean)
    standardized_abs_resid = val_abs_resid / np.maximum(val_sigma, 1e-6)
    conformal_q = float(np.quantile(standardized_abs_resid, 1 - config.calibration_alpha))
    conformal_abs_q = float(np.quantile(val_abs_resid, 1 - config.calibration_alpha))

    test_half_width = np.maximum(conformal_q * test_sigma, conformal_abs_q)
    test_lower = test_mean - test_half_width
    test_upper = test_mean + test_half_width
    interval_coverage = float(np.mean((test_true >= test_lower) & (test_true <= test_upper)))
    mean_interval_width = float(np.mean(test_upper - test_lower))

    raw_test_true = _maybe_inv(test_true, target_col)
    raw_test_mean = _maybe_inv(test_mean, target_col)
    raw_test_lower = _maybe_inv(test_lower, target_col)
    raw_test_upper = _maybe_inv(test_upper, target_col)
    test_metrics_raw = evaluate_predictions(raw_test_true, raw_test_mean)

    prediction_df = test_df.reset_index(drop=True).copy()
    prediction_df["pred_log_scale"] = test_mean
    prediction_df["pred_lower_log_scale"] = test_lower
    prediction_df["pred_upper_log_scale"] = test_upper
    prediction_df["pred_raw_scale"] = raw_test_mean
    prediction_df["pred_lower_raw_scale"] = raw_test_lower
    prediction_df["pred_upper_raw_scale"] = raw_test_upper
    prediction_df["abs_error_log_scale"] = np.abs(test_true - test_mean)
    prediction_df["covered_by_interval"] = (test_true >= test_lower) & (test_true <= test_upper)
    prediction_path = output_paths["prediction_path"]
    prediction_df.to_csv(prediction_path, index=False, encoding="utf-8-sig")

    summary = {
        "test_metrics": test_metrics,
        "test_metrics_raw_scale": test_metrics_raw,
        "prediction_interval": {
            "alpha": config.calibration_alpha,
            "standardized_conformal_q": conformal_q,
            "absolute_conformal_q": conformal_abs_q,
            "coverage": interval_coverage,
            "mean_width_log_scale": mean_interval_width,
        },
        "prediction_path": str(prediction_path),
    }

    print({"test_metrics": test_metrics, "prediction_interval": summary["prediction_interval"], "best_path": str(best_path)})

    manifest = HierarchicalSHAPSkeleton(
        feature_cols=feature_cols,
        group_dims=group_dims,
        feature_groups=feature_groups,
        mean=mu,
        std=sigma,
        architecture_version=architecture_version,
    )
    manifest_path = output_paths["manifest_path"]
    manifest.export_manifest(
        manifest_path,
        extra={
            "model_path": str(best_path),
            "test_metrics": test_metrics,
            "history_path": str(output_paths["history_path"]),
            "prediction_summary": summary,
            "architecture_version": architecture_version,
            "model_tag": model_tag,
            "feature_mode": config.feature_mode,
            "n_parameters": n_parameters,
            "note": "Use grouped SHAP to aggregate feature attributions within each socio-ecological block; the model also learns cross-block interaction representations.",
        },
    )

    history_path = output_paths["history_path"]
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    output_paths["note_path"].write_text(
        json.dumps(
            {
                "status": "trained",
                "age_key": config.age_key,
                "outcome_key": config.outcome_key,
                "feature_mode": config.feature_mode,
                "model_path": str(best_path),
                "manifest_path": str(manifest_path),
                "prediction_path": str(prediction_path),
                "architecture_version": architecture_version,
                "model_tag": model_tag,
                "n_parameters": n_parameters,
                "next_step": f"Run the SHAP explainer script with --model-tag {model_tag} --feature-mode {config.feature_mode} to generate group and feature attribution plots.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "model_path": str(best_path),
        "manifest_path": str(manifest_path),
        "prediction_path": str(prediction_path),
        "test_metrics": test_metrics,
        "test_metrics_raw_scale": test_metrics_raw,
        "prediction_interval": summary["prediction_interval"],
        "feature_cols": feature_cols,
        "group_dims": group_dims,
        "dropped_all_nan_cols": dropped,
        "architecture_version": architecture_version,
        "model_tag": model_tag,
        "feature_mode": config.feature_mode,
        "n_parameters": n_parameters,
    }


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train the grouped deep model for GBD adolescent depression.")
    parser.add_argument("--age-key", default="15_19", choices=sorted({"10_14", "15_19", "20_24"}))
    parser.add_argument("--outcome-key", default="daly", choices=sorted({"daly", "prevalence", "incidence"}))
    parser.add_argument("--architecture", default=WIDE_TEMPORAL_GRAPH_VERSION, choices=sorted({"v1", "v2", "v3", "legacy", "interaction", "wide", "temporal", LEGACY_ARCHITECTURE_VERSION, INTERACTION_ARCHITECTURE_VERSION, WIDE_TEMPORAL_GRAPH_VERSION}))
    parser.add_argument("--model-tag", default=None)
    parser.add_argument("--feature-mode", default="basic", choices=["basic", "enhanced"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--attn-entropy-weight", type=float, default=0.01)
    parser.add_argument("--calibration-alpha", type=float, default=0.1)
    parser.add_argument("--mean-loss-weight", type=float, default=0.15)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--lr-scheduler-patience", type=int, default=5)
    args = parser.parse_args()
    return TrainConfig(
        age_key=args.age_key,
        outcome_key=args.outcome_key,
        architecture=args.architecture,
        model_tag=args.model_tag,
        feature_mode=args.feature_mode,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        patience=args.patience,
        seed=args.seed,
        use_gpu=not args.cpu_only,
        attn_entropy_weight=args.attn_entropy_weight,
        calibration_alpha=args.calibration_alpha,
        mean_loss_weight=args.mean_loss_weight,
        gradient_clip=args.gradient_clip,
        lr_scheduler_patience=args.lr_scheduler_patience,
    )


def main():
    cfg = parse_args()
    if torch is None:
        note = {
            "status": "skipped",
            "reason": f"torch is not available: {TORCH_IMPORT_ERROR}",
            "age_key": cfg.age_key,
            "outcome_key": cfg.outcome_key,
            "feature_mode": cfg.feature_mode,
            "next_step": "Install torch, then rerun this script to train and export the SHAP manifest.",
        }
        note_path = TRAINING_LOGS / f"training_dependency_check_{cfg.age_key}_{cfg.outcome_key}_{cfg.feature_mode}.json"
        note_path.write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(note, ensure_ascii=False, indent=2))
        return

    result = train(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
