"""Uji kestabilan XGBoost terhadap seed acak (subsample/colsample bersifat acak).

Melatih XGBoost lokal dengan beberapa seed pada pembagian latih/uji yang sama, lalu melaporkan
rata-rata dan simpangan baku metrik. Gunakan angka ini (bukan satu run) saat membandingkan dengan baseline.

Jalankan:  python -m src.seed_robustness [--seeds 10]
Keluaran:  reports/tables/xgb_seed_robustness.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.evaluate import regression_metrics
from src.utils import ensure_dir, get_xgb_params, load_config, load_feature_columns, resolve


def main(n_seeds: int = 10, config_path: str = "config/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    cols = load_feature_columns(cfg)
    df = pd.read_parquet(resolve(cfg["paths"]["processed"]))
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    params = get_xgb_params(cfg, train["target"].mean())

    rows = []
    for seed in range(n_seeds):
        m = XGBRegressor(**params, random_state=seed, n_jobs=-1).fit(train[cols], train["target"])
        p = np.clip(m.predict(test[cols]), 0, None)
        rows.append({"seed": seed, **regression_metrics(test["target"], p)})
    res = pd.DataFrame(rows)
    res.to_csv(ensure_dir(cfg["paths"]["tables"]) / "xgb_seed_robustness.csv", index=False)

    summ = res[["MAE", "RMSE", "R2", "sMAPE_%"]].agg(["mean", "std", "min", "max"]).round(3)
    print(f"[seed] XGBoost, {n_seeds} seed, data uji {len(test)} baris")
    print(summ.to_string())

    # bandingkan dengan baseline deterministik dari run sebelumnya (bila ada)
    met = resolve(cfg["paths"]["tables"]) / "metrics_baselines.csv"
    if met.exists():
        m = pd.read_csv(met)
        m = m[(m.wilayah == "ALL") & (~m.model.str.startswith("XGBoost"))].set_index("model")["MAE"]
        print("\nMAE baseline (satu run, deterministik):")
        print(m.round(3).to_string())
        beat = int((res["MAE"] < m.min()).sum())
        print(f"\nXGBoost mengalahkan baseline terbaik ({m.idxmin()}, MAE {m.min():.3f}) pada {beat} dari {n_seeds} seed.")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--config", default="config/config.yaml")
    a = ap.parse_args()
    main(a.seeds, a.config)
