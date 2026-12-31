"""Tahap 8-9: metrik evaluasi, walk-forward CV, dan spatial CV (leave-one-region-out).

Jalankan:  python -m src.evaluate
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ----------------------------------------------------------------------
# Metrik
# ----------------------------------------------------------------------
def smape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = np.abs(y) + np.abs(p)
    return float(np.mean(np.where(denom == 0, 0.0, 2 * np.abs(y - p) / np.where(denom == 0, 1, denom))) * 100)


def regression_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": r2_score(y, p) if len(y) > 1 else np.nan,
        "sMAPE_%": smape(y, p),
        "n": int(len(y)),
    }


def metrics_table(pred: pd.DataFrame, model_cols: list[str], region_col: str = "region",
                  y_col: str = "y_true") -> pd.DataFrame:
    """Metrik per model: keseluruhan dan per wilayah."""
    rows = []
    for m in model_cols:
        rows.append({"model": m, "wilayah": "ALL", **regression_metrics(pred[y_col], pred[m])})
        for r, g in pred.groupby(region_col):
            rows.append({"model": m, "wilayah": r, **regression_metrics(g[y_col], g[m])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Skema validasi
# ----------------------------------------------------------------------
def walk_forward_splits(train_df: pd.DataFrame, region_col: str, horizon: int, n_splits: int):
    """Expanding-window per wilayah. Indeks mengacu pada posisi baris train_df.

    Fold k: latih pada [0, cut_k), validasi pada [cut_k + horizon, cut_{k+1}).
    Jeda `horizon` mencegah target latih menembus periode validasi.
    """
    train_df = train_df.reset_index(drop=True)
    per_region = {r: g.index.to_numpy() for r, g in train_df.groupby(region_col)}
    for k in range(n_splits):
        tr, va = [], []
        for idx in per_region.values():
            n = len(idx)
            first, step = int(n * 0.5), (n - int(n * 0.5)) / n_splits
            cut = int(first + k * step)
            end = int(first + (k + 1) * step) if k < n_splits - 1 else n
            tr.append(idx[:cut])
            va.append(idx[min(cut + horizon, end):end])
        yield np.concatenate(tr), np.concatenate(va)


def leave_one_region_out(df: pd.DataFrame, region_col: str):
    for r in sorted(df[region_col].unique()):
        yield r, df.index[df[region_col] != r].to_numpy(), df.index[df[region_col] == r].to_numpy()


# ----------------------------------------------------------------------
def main(config_path: str = "config/config.yaml") -> None:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    from src.utils import ensure_dir, get_xgb_params, load_config, load_feature_columns, resolve

    cfg = load_config(config_path)
    df = pd.read_parquet(resolve(cfg["paths"]["processed"]))
    cols = load_feature_columns(cfg)
    region = cfg["columns"]["region"]
    tab = ensure_dir(cfg["paths"]["tables"])

    def models(y_mean):
        return {
            "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   RidgeCV(alphas=np.logspace(-2, 3, 20))),
            "XGBoost": XGBRegressor(**get_xgb_params(cfg, y_mean), random_state=cfg["seed"], n_jobs=-1),
        }

    # 1) walk-forward CV (hanya bagian latih)
    train = df[df["split"] == "train"].reset_index(drop=True)
    rows = []
    for k, (tr, va) in enumerate(walk_forward_splits(train, region, cfg["horizon"], cfg["cv"]["n_splits"])):
        for name, mdl in models(train.loc[tr, "target"].mean()).items():
            mdl.fit(train.loc[tr, cols], train.loc[tr, "target"])
            p = np.clip(mdl.predict(train.loc[va, cols]), 0, None)
            rows.append({"fold": k, "model": name, **regression_metrics(train.loc[va, "target"], p)})
    cv = pd.DataFrame(rows)
    cv.to_csv(tab / "cv_walk_forward.csv", index=False)
    print("[CV walk-forward] rata-rata per model")
    print(cv.groupby("model")[["MAE", "RMSE", "R2", "sMAPE_%"]].mean().round(3).to_string())

    # 2) spatial CV: leave-one-region-out (fitur region_code dibuang)
    cols_sp = [c for c in cols if c != "region_code"]
    sp_rows = []
    d = df.reset_index(drop=True)
    for r, tr, te in leave_one_region_out(d, region):
        for name, mdl in models(d.loc[tr, "target"].mean()).items():
            mdl.fit(d.loc[tr, cols_sp], d.loc[tr, "target"])
            p = np.clip(mdl.predict(d.loc[te, cols_sp]), 0, None)
            sp_rows.append({"wilayah_uji": r, "model": name, **regression_metrics(d.loc[te, "target"], p)})
    sp = pd.DataFrame(sp_rows)
    sp.to_csv(tab / "cv_leave_one_region_out.csv", index=False)
    print("[CV spasial leave-one-region-out]")
    print(sp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
