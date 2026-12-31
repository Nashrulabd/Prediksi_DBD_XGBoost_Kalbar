"""Tahap 3-4: baca dan gabungkan sumber data mentah.

Untuk DengAI: fitur iklim + label kasus digabung berdasarkan (region, year, week).
Untuk data Kalbar: sediakan CSV dengan kolom yang sama (lihat data/raw/TEMPLATE_kalbar.csv),
atau tambahkan fungsi baca baru di sini lalu panggil `merge_sources`.

Jalankan:  python -m src.data_ingestion
"""
from __future__ import annotations

import pandas as pd

from src.utils import ensure_dir, load_config, resolve


def load_raw(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = pd.read_csv(resolve(cfg["paths"]["raw_features"]))
    labels = pd.read_csv(resolve(cfg["paths"]["raw_labels"]))
    return features, labels


def merge_sources(features: pd.DataFrame, labels: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    c = cfg["columns"]
    keys = [c["region"], c["year"], c["week"]]
    merged = features.merge(labels, on=keys, how="left", validate="one_to_one")
    if merged[c["target"]].isna().any():
        raise ValueError("Ada baris fitur tanpa label kasus; periksa kunci gabung.")
    return merged


def main(config_path: str = "config/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    features, labels = load_raw(cfg)
    merged = merge_sources(features, labels, cfg)
    out = resolve(cfg["paths"]["merged_raw"])
    ensure_dir(out.parent)
    merged.to_parquet(out, index=False)
    c = cfg["columns"]
    print(f"[ingestion] {len(merged)} baris, {merged.shape[1]} kolom -> {out}")
    print(merged.groupby(c["region"]).size().rename("jumlah_minggu").to_string())
    return merged


if __name__ == "__main__":
    main()
