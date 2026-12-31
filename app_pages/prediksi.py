import altair as alt
import pandas as pd
import streamlit as st

from app_common import CATATAN_DATA, need, read_table

st.title("Prediksi vs aktual (data uji)")
st.info(CATATAN_DATA)
p = read_table("predictions_baselines.csv")
if not need(p, "predictions_baselines.csv"):
    st.stop()
sp = read_table("predictions_xgb_spark.csv")
if sp is not None:
    p = p.merge(sp, on=["region", "date", "y_true"], how="left")

p["date"] = pd.to_datetime(p["date"])
c1, c2 = st.columns([1, 3])
w = c1.selectbox("Wilayah", sorted(p["region"].unique()))
modelcols = [c for c in p.columns if c not in ("region", "date", "y_true")]
pilih = c2.multiselect("Model", modelcols, default=[c for c in ["XGBoost (lokal)", "Ridge"] if c in modelcols])
d = p[p["region"] == w]
long = d.melt(id_vars=["region", "date"], value_vars=["y_true"] + pilih, var_name="seri", value_name="kasus")
long["seri"] = long["seri"].replace({"y_true": "Aktual"})
st.altair_chart(alt.Chart(long).mark_line().encode(
    x="date:T", y="kasus:Q", color="seri:N", strokeDash=alt.condition(alt.datum.seri == "Aktual", alt.value([0]), alt.value([4, 3])),
    tooltip=["date", "seri", "kasus"]).interactive())
st.caption("Target adalah kasus 4 minggu setelah tanggal pada sumbu waktu.")

if pilih:
    err = pd.DataFrame({m: (d[m] - d["y_true"]).abs() for m in pilih})
    st.write("MAE pada pilihan ini:", {m: round(float(err[m].mean()), 3) for m in pilih})
with st.expander("Tabel prediksi"):
    st.dataframe(d, hide_index=True)
