"""Tahap 4: pembersihan data (konversi satuan, imputasi, validasi kontinuitas waktu).

Jalankan:  python -m src.preprocessing
"""
from __future__ import annotations

import pandas as pd

from src.utils import ensure_dir, load_config, resolve


def clean(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = cfg["columns"]
    region, date, target = c["region"], c["date"], c["target"]

    df = df.copy()
    df[date] = pd.to_datetime(df[date])
    df = df.sort_values([region, date]).reset_index(drop=True)

    # 1) Konversi Kelvin -> Celsius (nama kolom _k -> _c)
    for col in cfg.get("kelvin_to_celsius", []):
        df[col.replace("_k", "_c")] = df[col] - 273.15
        df = df.drop(columns=col)
    for col in cfg.get("range_rename", []):
        df = df.rename(columns={col: col.replace("_k", "_c")})

    # 2) Imputasi: interpolasi linear per wilayah (urut waktu), lalu isi tepi
    num_cols = [
        x for x in df.select_dtypes("number").columns
        if x not in (c["year"], c["week"], target)
    ]
    missing_before = df[num_cols].isna().sum()
    df[num_cols] = df.groupby(region)[num_cols].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )
    missing_after = df[num_cols].isna().sum()

    # 3) Batas fisik
    for col in cfg.get("non_negative_vars", []):
        if col in df:
            df[col] = df[col].clip(lower=0)

    # 4) Validasi kontinuitas mingguan per wilayah
    for r, g in df.groupby(region):
        # DengAI memuat selisih 7-9 hari karena konvensi penomoran minggu; > 10 hari = minggu hilang.
        gaps = g[date].diff().dropna().dt.days
        bad = (gaps > 10).sum()
        if bad:
            print(f"[peringatan] {r}: {bad} selisih tanggal > 10 hari (ada minggu hilang?)")

    report = pd.DataFrame({"missing_sebelum": missing_before, "missing_sesudah": missing_after})
    return df, report


def main(config_path: str = "config/config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    df = pd.read_parquet(resolve(cfg["paths"]["merged_raw"]))
    cleaned, report = clean(df, cfg)
    out = resolve(cfg["paths"]["interim"])
    ensure_dir(out.parent)
    cleaned.to_parquet(out, index=False, coerce_timestamps="ms", allow_truncated_timestamps=True)
    tab = ensure_dir(cfg["paths"]["tables"])
    report.to_csv(tab / "missing_report.csv")
    print(f"[preprocessing] {len(cleaned)} baris -> {out}")
    print(f"[preprocessing] total missing: {int(report.missing_sebelum.sum())} -> {int(report.missing_sesudah.sum())}")
    return cleaned


if __name__ == "__main__":
    main()
