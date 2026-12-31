"""Tahap 6: rekayasa fitur temporal + spasial, target H minggu ke depan, dan pembagian latih/uji.

Dua implementasi dengan hasil yang sama:
  * build_features()        -> pandas (cepat untuk data kecil)
  * build_features_spark()  -> PySpark window functions (skala besar / terdistribusi)

Desain anti-kebocoran data:
  * Semua fitur pada baris t hanya memakai informasi sampai waktu t.
  * target = total_cases pada t + horizon.
  * Baris latih yang target-nya jatuh di periode uji diberi label "purged" (dibuang).

Jalankan:  python -m src.features
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from src.utils import ensure_dir, load_config, resolve

SPLIT_TRAIN, SPLIT_TEST, SPLIT_PURGED = "train", "test", "purged"


# ----------------------------------------------------------------------
# Pandas
# ----------------------------------------------------------------------
def load_neighbors(cfg: dict) -> dict[str, list[str]]:
    nf = cfg.get("neighbors_file")
    if not nf:
        return {}
    with open(resolve(nf), encoding="utf-8") as fh:
        return yaml.safe_load(fh)["neighbors"]


def build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    c, f, h = cfg["columns"], cfg["features"], cfg["horizon"]
    region, date, week, target = c["region"], c["date"], c["week"], c["target"]
    if 52 - h < 0:
        raise ValueError("horizon harus <= 52 untuk seasonal naive")

    df = df.sort_values([region, date]).reset_index(drop=True)
    g = df.groupby(region, group_keys=False)
    new: dict[str, pd.Series] = {}

    # musiman (sin/cos minggu dalam tahun) + kode wilayah
    ang = 2 * np.pi * df[week] / 52.18
    new["week_sin"], new["week_cos"] = np.sin(ang), np.cos(ang)
    codes = {r: i for i, r in enumerate(sorted(df[region].unique()))}
    new["region_code"] = df[region].map(codes)

    # lag & rolling variabel iklim/lingkungan
    for v in cfg["climate_vars"]:
        for L in f["lags"]:
            new[f"{v}_lag{L}"] = g[v].shift(L)
        for w in f["rolling_windows"]:
            new[f"{v}_roll{w}"] = g[v].transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())

    # lag kasus (autoregresif) -- lag0 = kasus pada minggu t (diketahui saat prediksi)
    for L in f["case_lags"]:
        new[f"{target}_lag{L}"] = g[target].shift(L)
    for w in f["case_rolling_windows"]:
        new[f"{target}_roll{w}"] = g[target].transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())

    # seasonal naive: kasus pada minggu yang sama tahun lalu relatif terhadap target
    new["seasonal_naive"] = g[target].shift(52 - h)

    out = pd.concat([df, pd.DataFrame(new)], axis=1)

    # fitur spasial: rata-rata kasus wilayah tetangga (spatial lag)
    neigh = load_neighbors(cfg)
    if neigh:
        wide = df.pivot(index=date, columns=region, values=target)
        rows = []
        for r, nbs in neigh.items():
            nbs = [n for n in nbs if n in wide.columns]
            if r in wide.columns and nbs:
                s = wide[nbs].mean(axis=1)
                rows.append(pd.DataFrame({
                    region: r, date: s.index,
                    "neighbor_cases_lag0": s.values,
                    "neighbor_cases_lag1": s.shift(1).values,
                }))
        if rows:
            out = out.merge(pd.concat(rows), on=[region, date], how="left")

    # target: kasus H minggu ke depan
    out["target"] = out.groupby(region)[target].shift(-h)

    # buang periode awal (lag belum lengkap) dan baris tanpa target
    out["_pos"] = out.groupby(region).cumcount()
    out = out[out["_pos"] >= f["burn_in_weeks"]].drop(columns="_pos")
    out = out.dropna(subset=["target"]).reset_index(drop=True)

    return assign_split(out, cfg)


def assign_split(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Pisah waktu per wilayah: train | purged (H baris) | test."""
    region, h = cfg["columns"]["region"], cfg["horizon"]
    tf = cfg["split"]["test_fraction"]
    df = df.copy()
    pos = df.groupby(region).cumcount()
    n = df.groupby(region)[region].transform("size")
    test_start = np.floor(n * (1 - tf)).astype(int)
    split = np.where(pos >= test_start, SPLIT_TEST,
                     np.where(pos >= test_start - h, SPLIT_PURGED, SPLIT_TRAIN))
    df["split"] = split
    return df


def get_feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    c = cfg["columns"]
    meta = {c["region"], c["date"], c["year"], c["target"], "target", "split"}
    return [col for col in df.columns if col not in meta and pd.api.types.is_numeric_dtype(df[col])]


# ----------------------------------------------------------------------
# PySpark (hasil setara; dipakai untuk data besar)
# ----------------------------------------------------------------------
def build_features_spark(sdf, cfg: dict):
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    c, f, h = cfg["columns"], cfg["features"], cfg["horizon"]
    region, date, week, target = c["region"], c["date"], c["week"], c["target"]
    if cfg.get("neighbors_file"):
        raise NotImplementedError(
            "Fitur spasial (neighbors_file) baru tersedia di build_features() versi pandas. "
            "Gunakan `python -m src.features` (pandas) untuk membuat features.parquet; "
            "Spark dipakai untuk pelatihan, atau port join tetangga ke Spark bila data sangat besar."
        )
    w = Window.partitionBy(region).orderBy(date)

    ang =2 * 3.141592653589793 * F.col(week) / 52.18
    sdf = sdf.withColumn("week_sin", F.sin(ang)).withColumn("week_cos", F.cos(ang))

    codes = sorted(r[0] for r in sdf.select(region).distinct().collect())
    mapping = F.create_map(*[x for i, r in enumerate(codes) for x in (F.lit(r), F.lit(i))])
    sdf = sdf.withColumn("region_code", mapping[F.col(region)])

    for v in cfg["climate_vars"]:
        for L in f["lags"]:
            sdf = sdf.withColumn(f"{v}_lag{L}", F.lag(v, L).over(w))
        for win in f["rolling_windows"]:
            avg = F.avg(v).over(w.rowsBetween(-(win - 1), 0))
            cnt = F.count(v).over(w.rowsBetween(-(win - 1), 0))
            sdf = sdf.withColumn(f"{v}_roll{win}", F.when(cnt == win, avg))

    for L in f["case_lags"]:
        sdf = sdf.withColumn(f"{target}_lag{L}", F.lag(target, L).over(w) if L else F.col(target))
    for win in f["case_rolling_windows"]:
        avg = F.avg(target).over(w.rowsBetween(-(win - 1), 0))
        cnt = F.count(target).over(w.rowsBetween(-(win - 1), 0))
        sdf = sdf.withColumn(f"{target}_roll{win}", F.when(cnt == win, avg))

    sdf = sdf.withColumn("seasonal_naive", F.lag(target, 52 - h).over(w) if 52 - h else F.col(target))
    sdf = sdf.withColumn("target", F.lead(target, h).over(w))

    # burn-in + buang target kosong
    sdf = sdf.withColumn("_pos", F.row_number().over(w) - 1)
    sdf = sdf.filter(F.col("_pos") >= f["burn_in_weeks"]).drop("_pos")
    sdf = sdf.filter(F.col("target").isNotNull())

    # split (rumus identik dengan assign_split)
    tf = cfg["split"]["test_fraction"]
    sdf = sdf.withColumn("_pos", F.row_number().over(w) - 1)
    sdf = sdf.withColumn("_n", F.count("*").over(Window.partitionBy(region)))
    sdf = sdf.withColumn("_ts", F.floor(F.col("_n") * (1 - tf)).cast("int"))
    sdf = sdf.withColumn(
        "split",
        F.when(F.col("_pos") >= F.col("_ts"), SPLIT_TEST)
         .when(F.col("_pos") >= F.col("_ts") - h, SPLIT_PURGED)
         .otherwise(SPLIT_TRAIN),
    ).drop("_pos", "_n", "_ts")
    return sdf


# ----------------------------------------------------------------------
def main(config_path: str = "config/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    df = pd.read_parquet(resolve(cfg["paths"]["interim"]))
    feats = build_features(df, cfg)
    cols = get_feature_columns(feats, cfg)

    out = resolve(cfg["paths"]["processed"])
    ensure_dir(out.parent)
    # timestamp 'ms' agar bisa dibaca Spark (Spark 3.x menolak TIMESTAMP nanodetik)
    feats.to_parquet(out, index=False, coerce_timestamps="ms", allow_truncated_timestamps=True)
    with open(resolve(cfg["paths"]["feature_columns"]), "w", encoding="utf-8") as fh:
        json.dump(cols, fh, indent=2)

    print(f"[features] {feats.shape[0]} baris, {len(cols)} fitur -> {out}")
    print(feats.groupby([cfg["columns"]["region"], "split"]).size().unstack().to_string())
    return feats


if __name__ == "__main__":
    main()
