"""Fungsi bantu: baca konfigurasi, resolusi path, parameter model."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config/config.yaml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(path: str | Path) -> Path:
    """Ubah path relatif (terhadap root proyek) menjadi absolut."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def ensure_dir(path: str | Path) -> Path:
    p = resolve(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


LOG_LINK_OBJECTIVES = ("count:poisson", "reg:gamma", "reg:tweedie")


def get_xgb_params(cfg: dict, y_train_mean: float | None = None) -> dict:
    """Parameter XGBoost dari config, ditimpa hasil tuning (best_params.yaml) bila ada.

    Untuk objective berlink-log (Poisson dll.) base_score WAJIB di skala asli target; bila dibiarkan
    default, hasil sangat bergantung versi XGBoost (diuji: MAE 29.8 vs 9.5). Karena itu
    base_score diset ke rata-rata target latih bila `y_train_mean` diberikan.
    """
    params = dict(cfg["xgboost"])
    best = resolve(cfg["paths"]["best_params"])
    if best.exists():
        with open(best, encoding="utf-8") as fh:
            tuned = yaml.safe_load(fh) or {}
        params.update(tuned.get("params", {}))
    if y_train_mean is not None and params.get("objective") in LOG_LINK_OBJECTIVES:
        params["base_score"] = max(float(y_train_mean), 1e-3)
    return params


def load_feature_columns(cfg: dict) -> list[str]:
    with open(resolve(cfg["paths"]["feature_columns"]), encoding="utf-8") as fh:
        return json.load(fh)
