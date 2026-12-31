"""Tahap 10: interpretasi model dengan SHAP pada XGBoost lokal.

Nilai SHAP dihitung dengan paket `shap` (TreeExplainer). Jika paket itu tidak bisa dipakai
(mis. Windows memblokir ekstensi C-nya: "Application Control policy has blocked this file"),
otomatis dipakai TreeSHAP bawaan XGBoost (`pred_contribs=True`), yang secara matematis sama
(nilai pada skala keluaran mentah model, yaitu log-rate untuk objective Poisson).

Keluaran:
  reports/figures/shap_summary.png, shap_bar.png, shap_by_variable.png
  reports/tables/shap_importance.csv, shap_by_variable.csv

Jalankan:  python -m src.explain   (setelah python -m src.baselines)
"""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from src.utils import ensure_dir, load_config, load_feature_columns, resolve  # noqa: E402


def base_variable(name: str) -> str:
    """'reanalysis_air_temp_c_lag4' -> 'reanalysis_air_temp_c'."""
    return re.sub(r"_(lag|roll)\d+$", "", name)


def compute_shap_values(model: XGBRegressor, X: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Kembalikan (matriks SHAP [n_baris, n_fitur], nama metode)."""
    try:
        import shap

        return np.asarray(shap.TreeExplainer(model).shap_values(X)), "shap"
    except Exception as exc:  # ImportError, DLL diblokir, ketidakcocokan versi, dll.
        print(f"[explain] paket shap tidak bisa dipakai ({type(exc).__name__}); "
              "memakai TreeSHAP bawaan XGBoost.")
        contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return contribs[:, :-1], "xgboost-native"  # kolom terakhir = bias


def plot_bar(imp: pd.DataFrame, out, top_n: int = 20) -> None:
    top = imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(top) + 1.2))
    ax.barh(top["fitur"], top["mean_abs_shap"], color="#2a7ab0")
    ax.set_xlabel("mean(|nilai SHAP|)")
    ax.set_title("Kepentingan fitur (SHAP)")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_beeswarm(sv: np.ndarray, X: pd.DataFrame, imp: pd.DataFrame, out, top_n: int = 20) -> None:
    """Beeswarm sederhana: sumbu x = nilai SHAP, warna = nilai fitur (rendah -> tinggi)."""
    feats = imp["fitur"].head(top_n).tolist()[::-1]
    idx = {c: i for i, c in enumerate(X.columns)}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(feats) + 1.5))
    sc = None
    for row, f in enumerate(feats):
        v = X[f].to_numpy(float)
        lo, hi = np.nanpercentile(v, [5, 95])
        norm = np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(v)
        sc = ax.scatter(sv[:, idx[f]], row + rng.uniform(-0.28, 0.28, len(v)), c=norm,
                        cmap="coolwarm", s=7, alpha=0.8, linewidths=0)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("nilai SHAP (dampak pada prediksi)")
    if sc is not None:
        cb = fig.colorbar(sc, ax=ax, pad=0.01)
        cb.set_label("nilai fitur (rendah -> tinggi)")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(config_path: str = "config/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    cols = load_feature_columns(cfg)
    df = pd.read_parquet(resolve(cfg["paths"]["processed"]))
    test = df[df["split"] == "test"]

    model = XGBRegressor()
    model.load_model(resolve(cfg["paths"]["models"]) / "xgb_local.json")

    X = test[cols]
    sv, method = compute_shap_values(model, X)

    fig_dir, tab_dir = ensure_dir(cfg["paths"]["figures"]), ensure_dir(cfg["paths"]["tables"])

    imp = pd.DataFrame({"fitur": cols, "mean_abs_shap": np.abs(sv).mean(axis=0)}) \
        .sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(tab_dir / "shap_importance.csv", index=False)

    by_var = (imp.assign(variabel=imp["fitur"].map(base_variable))
                 .groupby("variabel", as_index=False)["mean_abs_shap"].sum()
                 .sort_values("mean_abs_shap", ascending=False))
    by_var.to_csv(tab_dir / "shap_by_variable.csv", index=False)

    # Grafik digambar sendiri dengan matplotlib agar tidak bergantung pada shap.
    plot_beeswarm(sv, X, imp, fig_dir / "shap_summary.png")
    plot_bar(imp, fig_dir / "shap_bar.png")

    top = by_var.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["variabel"], top["mean_abs_shap"], color="#2a7ab0")
    ax.set_xlabel("Total mean |SHAP| (semua lag/rolling)")
    ax.set_title("Kontribusi per variabel dasar")
    plt.tight_layout()
    fig.savefig(fig_dir / "shap_by_variable.png", dpi=150)
    plt.close(fig)

    print(f"[explain] metode: {method} | 10 fitur teratas:")
    print(imp.head(10).round(3).to_string(index=False))
    return imp


if __name__ == "__main__":
    main()
