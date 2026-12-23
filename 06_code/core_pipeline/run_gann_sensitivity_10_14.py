from __future__ import annotations

import json
import sys
import argparse
from pathlib import Path
import os

import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader, Dataset


from path_config import PACKAGE_ROOT, PROCESSED_DIR, TABLE_DIR, CODE_DIR

BASE = PACKAGE_ROOT
PROCESSED = PROCESSED_DIR
ASSET = TABLE_DIR
WORK = CODE_DIR / "core_pipeline"
sys.path.insert(0, str(WORK))

from deep_daly_model import build_model_for_checkpoint  # noqa: E402


AGE_KEY = "10_14"
INPUT = PROCESSED / f"model_input_{AGE_KEY}_daly.csv"
META = PROCESSED / "metadata" / f"model_input_{AGE_KEY}_daly_meta.json"
OUT = ASSET / "gann_sensitivity_10_14.csv"
EPOCHS = 45
PATIENCE = 8
BATCH_SIZE = 512
HIDDEN_DIM = 96

TARGET = "target_daly_rate_log1p"
RAW_TARGET = "target_daly_rate"
HIGH_MISSING = {
    "education_public_expenditure_gdp_percent",
    "youth_unemployment_rate",
}


class PanelDataset(Dataset):
    def __init__(self, frame, feature_cols, location_vocab, location_mode, year_mode, year_min):
        self.frame = frame.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.location_vocab = location_vocab
        self.location_mode = location_mode
        self.year_mode = year_mode
        self.year_min = float(year_min)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        x = row[self.feature_cols].to_numpy(dtype=np.float32)
        if self.location_mode:
            loc = self.location_vocab.get(int(row["location_id"]), 0)
        else:
            loc = 0
        year = float(row["year"]) if self.year_mode else self.year_min
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(loc, dtype=torch.long),
            torch.tensor(year, dtype=torch.float32),
            torch.tensor(float(row[TARGET]), dtype=torch.float32),
        )


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_frames(df, split_name):
    if split_name == "main":
        return (
            df[df.year <= 2016].copy(),
            df[df.year.between(2017, 2019)].copy(),
            df[df.year >= 2020].copy(),
        )
    if split_name == "pre_covid":
        # Use a temporally honest inner validation window before the replacement test period.
        return (
            df[df.year <= 2011].copy(),
            df[df.year.between(2012, 2014)].copy(),
            df[df.year.between(2015, 2019)].copy(),
        )
    raise ValueError(split_name)


def evaluate(model, loader, device):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for x, loc, year, y in loader:
            mean, _, _ = model(x.to(device), loc.to(device), year.to(device))
            ys.append(y.numpy())
            preds.append(mean.cpu().numpy())
    y = np.concatenate(ys)
    p = np.concatenate(preds)
    raw_y = np.expm1(y)
    raw_p = np.expm1(p)
    ss_log = np.sum((y - y.mean()) ** 2)
    ss_raw = np.sum((raw_y - raw_y.mean()) ** 2)
    return {
        "r2_log": float(1 - np.sum((y - p) ** 2) / ss_log),
        "rmse_log": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae_log": float(np.mean(np.abs(y - p))),
        "r2_raw": float(1 - np.sum((raw_y - raw_p) ** 2) / ss_raw),
        "rmse_raw": float(np.sqrt(np.mean((raw_y - raw_p) ** 2))),
        "mae_raw": float(np.mean(np.abs(raw_y - raw_p))),
    }


def gaussian_nll(mean, log_var, target):
    return torch.mean(0.5 * (log_var + (target - mean) ** 2 * torch.exp(-log_var)))


def attention_entropy(attn_weights):
    eps = 1e-8
    return (-attn_weights * torch.log(attn_weights.clamp_min(eps))).sum(dim=1).mean()


def build_variant(df, meta, variant):
    feature_cols = list(meta["feature_cols"])
    feature_groups = {k: list(v) for k, v in meta["feature_groups"].items()}
    data = df.copy()

    if variant == "drop_high_missing":
        feature_cols = [c for c in feature_cols if c not in HIGH_MISSING]
        feature_groups["socioeconomic"] = [
            c for c in feature_groups["socioeconomic"] if c in feature_cols
        ]
    elif variant == "missing_indicators":
        for source, flag in [
            ("education_public_expenditure_gdp_percent", "is_missing_edu"),
            ("youth_unemployment_rate", "is_missing_youth_unemp"),
        ]:
            data[flag] = data[source].isna().astype(float)
            feature_cols.append(flag)
            feature_groups["socioeconomic"].append(flag)

    feature_cols = [c for c in feature_cols if not data[c].isna().all()]
    feature_groups = {
        group: [c for c in cols if c in feature_cols]
        for group, cols in feature_groups.items()
        if any(c in feature_cols for c in cols)
    }
    return data, feature_cols, feature_groups


def run_variant(df, meta, variant, split_name, context_mode):
    data, feature_cols, feature_groups = build_variant(df, meta, variant)
    train, val, test = split_frames(data, split_name)
    if not len(train) or not len(val) or not len(test):
        raise ValueError(f"empty split: {variant}, {split_name}")

    mu = train[feature_cols].mean()
    sigma = train[feature_cols].std().replace(0, 1.0)
    frames = []
    for frame in [train, val, test]:
        current = frame.copy()
        current[feature_cols] = (current[feature_cols] - mu) / sigma
        current[feature_cols] = current[feature_cols].fillna(0.0)
        frames.append(current)
    train, val, test = frames

    location_mode = context_mode in {"year_location", "location_only"}
    year_mode = context_mode in {"year", "year_location"}
    location_vocab = {
        loc: i + 1 for i, loc in enumerate(sorted(train.location_id.astype(int).unique()))
    } if location_mode else {}
    year_min = int(data.year.min())
    year_max = int(data.year.max())

    train_loader = DataLoader(
        PanelDataset(train, feature_cols, location_vocab, location_mode, year_mode, year_min),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        PanelDataset(val, feature_cols, location_vocab, location_mode, year_mode, year_min),
        batch_size=128,
        shuffle=False,
    )
    test_loader = DataLoader(
        PanelDataset(test, feature_cols, location_vocab, location_mode, year_mode, year_min),
        batch_size=128,
        shuffle=False,
    )

    group_dims = {k: len(v) for k, v in feature_groups.items()}
    model = build_model_for_checkpoint(
        group_dims=group_dims,
        hidden_dim=HIDDEN_DIM,
        dropout=0.15,
        n_locations=max(1, len(location_vocab)),
        year_min=year_min,
        year_max=year_max,
        architecture="group_attention_v1",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best_state = None
    best_rmse = float("inf")
    stale = 0

    for _ in range(EPOCHS):
        model.train()
        for x, loc, year, y in train_loader:
            mean, log_var, attn_weights = model(x, loc, year)
            loss = (
                gaussian_nll(mean, log_var, y)
                + 0.15 * torch.nn.functional.smooth_l1_loss(mean, y)
                + 0.01 * attention_entropy(attn_weights)
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_metrics = evaluate(model, val_loader, torch.device("cpu"))
        if val_metrics["rmse_log"] < best_rmse:
            best_rmse = val_metrics["rmse_log"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    model.load_state_dict(best_state)
    result = evaluate(model, test_loader, torch.device("cpu"))
    result.update({
        "age_key": AGE_KEY,
        "variant": variant,
        "split": split_name,
        "context_mode": context_mode,
        "n_features": len(feature_cols),
        "n_test": len(test),
    })
    print(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--jobs",
        default="pre_covid,drop_high_missing,missing_indicators,context_none,context_year,context_full",
        help="comma-separated job names",
    )
    parser.add_argument("--output", default=str(OUT))
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    set_seed()
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    global EPOCHS, PATIENCE, BATCH_SIZE, HIDDEN_DIM
    if args.fast:
        EPOCHS = 18
        PATIENCE = 4
        BATCH_SIZE = 1024
        HIDDEN_DIM = 64
    df = pd.read_csv(INPUT)
    meta = json.loads(META.read_text(encoding="utf-8"))
    for col in meta["feature_cols"] + ["location_id", "year", TARGET, RAW_TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["location_id", "year", TARGET, RAW_TARGET]).copy()

    all_jobs = {
        "pre_covid": ("full", "pre_covid", "year_location"),
        "drop_high_missing": ("drop_high_missing", "main", "year_location"),
        "missing_indicators": ("missing_indicators", "main", "year_location"),
        "context_none": ("full", "main", "none"),
        "context_year": ("full", "main", "year"),
        "context_full": ("full", "main", "year_location"),
    }
    selected = [name.strip() for name in args.jobs.split(",") if name.strip()]
    jobs = [all_jobs[name] for name in selected]
    results = []
    for variant, split_name, context_mode in jobs:
        result = run_variant(df, meta, variant, split_name, context_mode)
        results.append(result)
        pd.DataFrame(results).to_csv(args.output, index=False, encoding="utf-8-sig")
    out = pd.DataFrame(results)
    cols = [
        "age_key", "variant", "split", "context_mode", "n_features", "n_test",
        "r2_log", "rmse_log", "mae_log", "r2_raw", "rmse_raw", "mae_raw",
    ]
    out[cols].to_csv(args.output, index=False, encoding="utf-8-sig")
    print(out[cols].to_string(index=False))
    print(args.output)


if __name__ == "__main__":
    main()
