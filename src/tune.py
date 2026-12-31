"""Tahap 7: hyperparameter tuning XGBoost dengan Optuna + walk-forward CV (hanya data latih).

Jalankan:  python -m src.tune --trials 40
Hasil disimpan ke config/best_params.yaml dan otomatis dipakai oleh skrip lain.
"""
from __future__ import annotations

import argparse

import numpy as np
import optuna
import pandas as pd
import yaml
from xgboost import XGBRegressor

from src.evaluate import regression_metrics, walk_forward_splits
from src.utils import LOG_LINK_OBJECTIVES, load_config, load_feature_columns, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--config", default="config/config.yaml")
    a = ap.parse_args()

    cfg = load_config(a.config)
    cols = load_feature_columns(cfg)
    region = cfg["columns"]["region"]
    df = pd.read_parquet(resolve(cfg["paths"]["processed"]))
    train = df[df["split"] == "train"].reset_index(drop=True)
    folds = list(walk_forward_splits(train, region, cfg["horizon"], cfg["cv"]["n_splits"]))
    objective_name = cfg["xgboost"]["objective"]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 800, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
            "objective": objective_name,
        }
        maes = []
        for tr, va in folds:
            bs = {"base_score": max(float(train.loc[tr, "target"].mean()), 1e-3)} if objective_name in LOG_LINK_OBJECTIVES else {}
            m = XGBRegressor(**params, **bs, random_state=cfg["seed"], n_jobs=-1)
            m.fit(train.loc[tr, cols], train.loc[tr, "target"])
            p = np.clip(m.predict(train.loc[va, cols]), 0, None)
            maes.append(regression_metrics(train.loc[va, "target"], p)["MAE"])
        return float(np.mean(maes))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    study.optimize(objective, n_trials=a.trials, show_progress_bar=False)

    out = resolve(cfg["paths"]["best_params"])
    with open(out, "w", encoding="utf-8") as fh:
        yaml.safe_dump({"cv_mae": float(study.best_value), "trials": a.trials,
                        "params": {k: (v if not isinstance(v, np.generic) else v.item())
                                   for k, v in study.best_params.items()}}, fh, sort_keys=False)
    print(f"[tune] MAE CV terbaik = {study.best_value:.3f}")
    print(f"[tune] parameter tersimpan di {out}")


if __name__ == "__main__":
    main()
