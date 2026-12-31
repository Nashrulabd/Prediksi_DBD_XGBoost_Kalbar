import streamlit as st

from app_common import CATATAN_DATA, fmt, read_table

st.title("Prediksi Spasial-Temporal Kasus DBD dengan XGBoost")
st.info(CATATAN_DATA)

m = read_table("metrics_baselines.csv")
if m is not None:
    a = m[m["wilayah"] == "ALL"].sort_values("MAE")
    best, naive = a.iloc[0], a[a["model"] == "Naive"].iloc[0]
    st.subheader("Ringkasan hasil (data uji, kedua kota)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model terbaik (MAE)", best["model"])
    c2.metric("MAE", fmt(best["MAE"]), f"{fmt(best['MAE'] - naive['MAE'])} vs Naive", delta_color="inverse")
    c3.metric("RMSE", fmt(best["RMSE"]))
    c4.metric("R²", fmt(best["R2"]))
    st.caption(f"Jumlah data uji: {int(best['n'])} minggu. Horizon prediksi: 4 minggu ke depan.")

s = read_table("xgb_seed_robustness.csv")
if s is not None and "MAE" in s.columns:
    st.write(f"Stabilitas XGBoost pada {len(s)} seed: MAE {fmt(s['MAE'].mean())} ± {fmt(s['MAE'].std())}.")

st.subheader("Isi aplikasi")
st.markdown(
    """
- **Data dan EDA**: kasus dan iklim per kota, nilai hilang.
- **Perbandingan model**: Naive, Seasonal naive, ARIMA, Ridge, Random Forest, XGBoost; validasi walk-forward dan spasial.
- **Prediksi vs aktual**: grafik interaktif per kota dan model.
- **Interpretasi SHAP**: fitur yang paling memengaruhi prediksi.
- **Benchmark Spark**: waktu latih dengan 1, 2, 4 worker (mode lokal).
- **Prediksi data baru**: unggah CSV format sama, hasil dihitung dengan model tersimpan.
- **Peta wilayah**: tampilan per kabupaten/kota; siap dipakai begitu data Kalbar tersedia.
"""
)
st.warning("Keterbatasan: hanya 2 kota, ±1.000 baris (bukan big data), benchmark Spark mode lokal, "
           "SHAP bukan hubungan sebab-akibat.")
