"""Tahap 11: grafik hasil (time series prediksi vs aktual, benchmark, EDA, peta opsional).

Jalankan:  python -m src.visualize
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils import ensure_dir, load_config, resolve  # noqa: E402


def plot_cases_overview(clean: pd.DataFrame, cfg: dict, out) -> None:
    c = cfg["columns"]
    regions = sorted(clean[c["region"]].unique())
    fig, axes = plt.subplots(len(regions), 1, figsize=(10, 2.6 * len(regions)), squeeze=False)
    for ax, r in zip(axes[:, 0], regions):
        g = clean[clean[c["region"]] == r]
        ax.plot(g[c["date"]], g[c["target"]], lw=1, color="#c0392b")
        ax.set_title(f"Kasus mingguan - {r}")
        ax.set_ylabel("kasus")
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_predictions(pred: pd.DataFrame, model_cols: list[str], out) -> None:
    regions = sorted(pred["region"].unique())
    fig, axes = plt.subplots(len(regions), 1, figsize=(10, 3.2 * len(regions)), squeeze=False)
    for ax, r in zip(axes[:, 0], regions):
        g = pred[pred["region"] == r].sort_values("date")
        ax.plot(pd.to_datetime(g["date"]), g["y_true"], color="black", lw=1.6, label="Aktual")
        for m in model_cols:
            ax.plot(pd.to_datetime(g["date"]), g[m], lw=1.1, label=m)
        ax.set_title(f"Prediksi vs aktual (periode uji) - {r}")
        ax.legend(fontsize=8, ncol=3)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_benchmark(bench: pd.DataFrame, out) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(bench["workers"], bench["fit_seconds"], marker="o", color="#2a7ab0")
    ax[0].set_xlabel("jumlah worker")
    ax[0].set_ylabel("waktu training (detik)")
    ax[0].set_title("Waktu training")
    ax[1].plot(bench["workers"], bench["speedup"], marker="o", label="speedup aktual", color="#2a7ab0")
    ax[1].plot(bench["workers"], bench["workers"] / bench["workers"].min(), ls="--", color="gray", label="ideal")
    ax[1].set_xlabel("jumlah worker")
    ax[1].set_title("Speedup")
    ax[1].legend()
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_model_comparison(metrics: pd.DataFrame, out) -> None:
    m = metrics[metrics["wilayah"] == "ALL"].sort_values("MAE")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(m["model"], m["MAE"], color="#2a7ab0")
    ax.invert_yaxis()
    ax.set_xlabel("MAE (kasus)")
    ax.set_title("Perbandingan model (data uji)")
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_choropleth(values: pd.DataFrame, shapefile: str, join_col: str, value_col: str, out) -> None:
    """Peta choropleth per kabupaten/kota (butuh geopandas + shapefile; dipakai untuk data Kalbar)."""
    import geopandas as gpd

    gdf = gpd.read_file(shapefile).merge(values, on=join_col, how="left")
    ax = gdf.plot(column=value_col, cmap="OrRd", legend=True, edgecolor="grey", figsize=(7, 7))
    ax.set_axis_off()
    ax.figure.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


def main(config_path: str = "config/config.yaml") -> None:
    cfg = load_config(config_path)
    fig_dir, tab_dir = ensure_dir(cfg["paths"]["figures"]), resolve(cfg["paths"]["tables"])

    clean = pd.read_parquet(resolve(cfg["paths"]["interim"]))
    plot_cases_overview(clean, cfg, fig_dir / "cases_overview.png")

    pred_f = tab_dir / "predictions_baselines.csv"
    if pred_f.exists():
        pred = pd.read_csv(pred_f)
        spark_f = tab_dir / "predictions_xgb_spark.csv"
        if spark_f.exists():
            sp = pd.read_csv(spark_f)[["region", "date", "XGBoost (Spark)"]]
            pred = pred.merge(sp, on=["region", "date"], how="left")
        show = [m for m in ["Seasonal naive", "XGBoost (lokal)", "XGBoost (Spark)"] if m in pred.columns]
        plot_predictions(pred, show, fig_dir / "prediksi_vs_aktual.png")
    met_f = tab_dir / "metrics_baselines.csv"
    if met_f.exists():
        plot_model_comparison(pd.read_csv(met_f), fig_dir / "perbandingan_model.png")
    bench_f = tab_dir / "benchmark_workers.csv"
    if bench_f.exists():
        plot_benchmark(pd.read_csv(bench_f), fig_dir / "benchmark_speedup.png")
    print(f"[visualize] grafik tersimpan di {fig_dir}")


if __name__ == "__main__":
    main()
