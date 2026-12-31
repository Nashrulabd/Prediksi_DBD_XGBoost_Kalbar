import io

import numpy as np
import pandas as pd
import streamlit as st

from app_common import ROOT, feature_columns, load_model, predict
from src.features import build_features
from src.preprocessing import clean
from src.utils import load_config

st.title("Prediksi data baru")
st.write("Unggah CSV mingguan dengan kolom yang sama seperti data pengembangan (lihat "
         "`data/raw/TEMPLATE_kalbar.csv`: iklim dalam Kelvin, `total_cases`, `city`, `year`, `weekofyear`, "
         "`week_start_date`). Aplikasi menghitung fitur lalu memprediksi kasus **4 minggu setelah** tiap tanggal.")
st.caption("Setiap wilayah butuh minimal 53 minggu berurutan (52 untuk burn-in). Model memakai kode wilayah "
           "dari data latih; untuk wilayah baru, hasilnya tidak tervalidasi.")

model = load_model()
if model is None:
    st.error("`models/xgb_local.json` belum ada. Jalankan `python -m src.baselines`.")
    st.stop()

up = st.file_uploader("File CSV", type="csv")
contoh = st.checkbox("Pakai contoh dari data mentah proyek (DengAI)", value=up is None)
if up is not None:
    raw = pd.read_csv(up)
elif contoh:
    f = ROOT / "data" / "raw" / "dengue_features_train.csv"
    l = ROOT / "data" / "raw" / "dengue_labels_train.csv"
    if not (f.exists() and l.exists()):
        st.stop()
    raw = pd.read_csv(f).merge(pd.read_csv(l), on=["city", "year", "weekofyear"])
else:
    st.stop()

cfg = load_config()
try:
    cfg = {**cfg, "neighbors_file": None}
    bersih, _ = clean(raw, cfg)
    # build_features membuang baris tanpa target (H minggu terakhir); baris placeholder menjaga baris itu.
    h = cfg["horizon"]
    pad = []
    for r, g in bersih.groupby(cfg["columns"]["region"]):
        last = g.sort_values(cfg["columns"]["date"]).tail(1)
        for k in range(1, h + 1):
            x = last.copy()
            x[cfg["columns"]["date"]] = last[cfg["columns"]["date"]].iloc[0] + pd.Timedelta(weeks=k)
            x[cfg["columns"]["target"]] = 0.0  # placeholder agar baris asli terakhir tidak dibuang; baris ini sendiri dibuang
            pad.append(x)
    feats = build_features(pd.concat([bersih] + pad, ignore_index=True), cfg)
except Exception as e:  # noqa: BLE001
    st.error(f"Gagal memproses data: {e}")
    st.stop()

cols = feature_columns()
miss = [c for c in cols if c not in feats.columns]
if miss:
    st.error(f"Kolom fitur tidak lengkap: {miss[:5]}")
    st.stop()

feats = feats.copy()
feats["prediksi_kasus_4_minggu"] = np.clip(predict(model, feats[cols]), 0, None)
region, date, target = cfg["columns"]["region"], cfg["columns"]["date"], cfg["columns"]["target"]
out = feats[[region, date, target, "prediksi_kasus_4_minggu"]]
out = out.rename(columns={target: "kasus_saat_ini"})
out["tanggal_target"] = out[date] + pd.Timedelta(weeks=cfg["horizon"])
st.success(f"{len(out)} baris diprediksi.")
w = st.selectbox("Wilayah", sorted(out[region].unique()))
d = out[out[region] == w].set_index("tanggal_target")
st.line_chart(d[["prediksi_kasus_4_minggu"]])
st.dataframe(out.tail(30), hide_index=True)
buf = io.StringIO()
out.to_csv(buf, index=False)
st.download_button("Unduh hasil (CSV)", buf.getvalue(), "prediksi.csv", "text/csv")
