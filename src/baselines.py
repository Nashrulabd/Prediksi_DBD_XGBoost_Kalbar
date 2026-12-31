"""Tahap 7 (baseline) & 9: model pembanding + XGBoost lokal (non-terdistribusi).

Model: Naive, Seasonal naive, ARIMA, Ridge, Random Forest, XGBoost (lokal).
Keluaran:
  reports/tables/predictions_baselines.csv
  reports/tables/metrics_baselines.csv
  models/xgb_local.json

Jalankan:  python -m src.baselines [--skip-arima]
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.evaluate import metrics_table
from src.utils import ensure_dir, get_xgb_params, load_config, load_feature_columns, resolve


def arima_forecasts(clean: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> pd.Series:
    """ARIMA pada log1p(kasus) per wilayah; dilatih di data latih, lalu peramalan
    H-langkah dari setiap titik asal (origin) uji memakai state yang diperbarui (tanpa refit)."""
    from statsmodels.tsa.arima.model import ARIMA

    c, h = cfg["columns"], cfg["horizon"]
    region, date, target = c["region"], c["date"], c["target"]
    order = tuple(cfg["arima"]["order"])
    out = pd.Series(np.nan, index=test.index)

    for r, tg in test.groupby(region):
        series = clean[clean[region] == r].sort_values(date).reset_index(drop=True)
        y = np.log1p(series[target].to_numpy(float))
        pos = {d: i for i, d in enumerate(series[date])}
        t_pos = np.array([pos[d] for d in tg[date]])
        first_origin = t_pos.min()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ARIMA(y[: first_origin + 1], order=order).fit()
            full = res.apply(y)
            for idx, t in zip(tg.index, t_pos):
                try:
                    f = full.predict(start=t + 1, end=t + h, dynamic=True)
                    out.loc[idx] = np.expm1(np.asarray(f)[-1])
                except Exception:
                    out.loc[idx] = np.nan
    return out.clip(lower=0)


def main(skip_arima: bool = False, config_path: str = "config/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    c = cfg["columns"]
    cols = load_feature_columns(cfg)
    df = pd.read_parquet(resolve(cfg["paths"]["processed"]))
    train, test = df[df["split"] == "train"], df[df["split"] == "test"].copy()
    seed = cfg["seed"]

    pred = test[[c["region"], c["date"]]].rename(columns={c["region"]: "region", c["date"]: "date"})
    pred["y_true"] = test["target"].to_numpy()

    pred["Naive"] = test["total_cases_lag0"].to_numpy()
    pred["Seasonal naive"] = test["seasonal_naive"].to_numpy()

    if not skip_arima:
        clean = pd.read_parquet(resolve(cfg["paths"]["interim"]))
        pred["ARIMA"] = arima_forecasts(clean, test, cfg).to_numpy()

    fitted = {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)),
        "XGBoost (lokal)": XGBRegressor(**get_xgb_params(cfg, train["target"].mean()), random_state=seed, n_jobs=-1),
    }
    for name, mdl in fitted.items():
        mdl.fit(train[cols], train["target"])
        pred[name] = np.clip(mdl.predict(test[cols]), 0, None)

    models_dir = ensure_dir(cfg["paths"]["models"])
    fitted["XGBoost (lokal)"].save_model(models_dir / "xgb_local.json")

    tab = ensure_dir(cfg["paths"]["tables"])
    pred.to_csv(tab / "predictions_baselines.csv", index=False)
    model_cols = [m for m in pred.columns if m not in ("region", "date", "y_true")]
    table = metrics_table(pred, model_cols)
    table.to_csv(tab / "metrics_baselines.csv", index=False)

    print(f"[baselines] horizon = {cfg['horizon']} minggu, n_uji = {len(test)}")
    print(table[table.wilayah == "ALL"].drop(columns="wilayah").round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-arima", action="store_true")
    ap.add_argument("--config", default="config/config.yaml")
    a = ap.parse_args()
    main(a.skip_arima, a.config)
