import altair as alt
import streamlit as st

from app_common import CATATAN_DATA, need, read_table

st.title("Perbandingan model")
st.info(CATATAN_DATA)
m = read_table("metrics_baselines.csv")
if not need(m, "metrics_baselines.csv"):
    st.stop()

wil = list(m["wilayah"].unique())
w = st.radio("Wilayah", wil, horizontal=True, index=wil.index("ALL") if "ALL" in wil else 0)
metrik = st.selectbox("Metrik", ["MAE", "RMSE", "R2", "sMAPE_%"])
t = m[m["wilayah"] == w].sort_values(metrik, ascending=(metrik != "R2"))
st.altair_chart(alt.Chart(t).mark_bar().encode(
    x=alt.X(f"{metrik}:Q"), y=alt.Y("model:N", sort=None), tooltip=["model", metrik]))
st.caption("MAE, RMSE, sMAPE: makin kecil makin baik. R²: makin besar makin baik (negatif = lebih buruk dari rata-rata).")
st.dataframe(t.round(3), hide_index=True)

st.subheader("Stabilitas XGBoost terhadap seed")
s = read_table("xgb_seed_robustness.csv")
if s is not None:
    st.dataframe(s.describe().loc[["mean", "std", "min", "max"]].round(3).T)
    with st.expander("Hasil per seed"):
        st.dataframe(s)

st.subheader("Validasi walk-forward")
wf = read_table("cv_walk_forward.csv")
if wf is not None:
    st.dataframe(wf.round(3), hide_index=True)
st.subheader("Validasi spasial (leave-one-region-out)")
lo = read_table("cv_leave_one_region_out.csv")
if lo is not None:
    st.dataframe(lo.round(3), hide_index=True)
    st.caption("Hanya dua kota dengan skala berbeda, sehingga ini bukan bukti generalisasi spasial.")
