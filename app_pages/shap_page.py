import altair as alt
import streamlit as st

from app_common import CATATAN_DATA, FIGURES, need, read_table

st.title("Interpretasi SHAP")
st.info(CATATAN_DATA)
imp = read_table("shap_importance.csv")
if not need(imp, "shap_importance.csv"):
    st.stop()

n = st.slider("Jumlah fitur teratas", 5, 30, 15)
t = imp.sort_values("mean_abs_shap", ascending=False).head(n)
st.altair_chart(alt.Chart(t).mark_bar().encode(
    x="mean_abs_shap:Q", y=alt.Y("fitur:N", sort="-x"), tooltip=["fitur", "mean_abs_shap"]))
st.caption("Rerata nilai mutlak SHAP pada skala log (objektif Poisson). Menunjukkan pengaruh pada prediksi model, "
           "bukan hubungan sebab-akibat.")

v = read_table("shap_by_variable.csv")
if v is not None:
    st.subheader("Digabung per variabel dasar")
    st.altair_chart(alt.Chart(v.sort_values("mean_abs_shap", ascending=False).head(12)).mark_bar().encode(
        x="mean_abs_shap:Q", y=alt.Y("variabel:N", sort="-x")))

sm = FIGURES / "shap_summary.png"
if sm.exists():
    st.subheader("Ringkasan SHAP (beeswarm)")
    st.image(str(sm))
