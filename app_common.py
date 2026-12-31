"""Fungsi bersama aplikasi Streamlit: memuat tabel hasil, model, dan data."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

CATATAN_DATA = (
    "Data yang dipakai aplikasi ini adalah dataset **DengAI** (San Juan dan Iquitos) sebagai data "
    "pengembangan, **bukan data Kalimantan Barat**. Hasil tidak boleh dibaca sebagai kondisi DBD di Kalbar."
)

# Pusat kasar 14 kabupaten/kota Kalbar (perkiraan, bukan batas administrasi resmi).
KALBAR_PUSAT = {
    "Sambas": (1.36, 109.30), "Singkawang": (0.91, 108.98), "Bengkayang": (0.85, 109.48),
    "Mempawah": (0.36, 109.08), "Landak": (0.45, 109.80), "Pontianak": (-0.03, 109.33),
    "Kubu Raya": (-0.35, 109.35), "Sanggau": (0.10, 110.60), "Sekadau": (0.00, 110.95),
    "Sintang": (0.07, 111.50), "Melawi": (-0.40, 111.70), "Kapuas Hulu": (0.83, 112.93),
    "Ketapang": (-1.83, 110.00), "Kayong Utara": (-1.20, 109.80),
}


@st.cache_data
def read_table(name: str) -> pd.DataFrame | None:
    p = TABLES / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def read_features() -> pd.DataFrame | None:
    p = ROOT / "data" / "processed" / "features.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data
def read_clean() -> pd.DataFrame | None:
    p = ROOT / "data" / "interim" / "merged_clean.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_resource
def load_model():
    """Muat model sebagai Booster (tidak bergantung pada versi scikit-learn)."""
    import xgboost as xgb

    p = ROOT / "models" / "xgb_local.json"
    if not p.exists():
        return None
    b = xgb.Booster()
    b.load_model(str(p))
    return b


def predict(booster, X: pd.DataFrame):
    import xgboost as xgb

    return booster.predict(xgb.DMatrix(X, feature_names=list(X.columns)))


@st.cache_data
def feature_columns() -> list[str]:
    with open(ROOT / "data" / "processed" / "feature_columns.json", encoding="utf-8") as fh:
        return json.load(fh)


def need(df, nama: str) -> bool:
    """Tampilkan pesan bila tabel hasil belum ada; True bila tabel tersedia."""
    if df is None:
        st.warning(f"Berkas `reports/tables/{nama}` belum ada. Jalankan tahap pipeline yang menghasilkannya "
                   "(lihat README), lalu muat ulang halaman ini.")
        return False
    return True


def fmt(x: float, d: int = 3) -> str:
    """Angka dengan koma desimal gaya Indonesia."""
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
