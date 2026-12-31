import altair as alt
import streamlit as st

from app_common import CATATAN_DATA, read_clean, read_table

st.title("Data dan EDA")
st.info(CATATAN_DATA)
df = read_clean()
if df is None:
    st.warning("`data/interim/merged_clean.parquet` belum ada. Jalankan `python -m src.preprocessing`.")
    st.stop()

wil = sorted(df["city"].unique())
pilih = st.multiselect("Wilayah", wil, default=wil)
d = df[df["city"].isin(pilih)]
c1, c2, c3 = st.columns(3)
c1.metric("Baris", f"{len(d):,}".replace(",", "."))
c2.metric("Rentang", f"{d['week_start_date'].min():%Y-%m-%d} s.d. {d['week_start_date'].max():%Y-%m-%d}")
c3.metric("Rata-rata kasus/minggu", f"{d['total_cases'].mean():.1f}".replace(".", ","))

st.subheader("Kasus mingguan")
st.altair_chart(
    alt.Chart(d).mark_line().encode(x="week_start_date:T", y="total_cases:Q", color="city:N",
                                    tooltip=["city", "week_start_date", "total_cases"]).interactive(),
)
st.subheader("Pola musiman (rata-rata per minggu dalam tahun)")
mus = d.groupby(["city", "weekofyear"], as_index=False)["total_cases"].mean()
st.altair_chart(alt.Chart(mus).mark_line().encode(x="weekofyear:Q", y="total_cases:Q", color="city:N"))

st.subheader("Hubungan variabel iklim dengan kasus")
num = [c for c in d.select_dtypes("number").columns if c not in ("year", "weekofyear", "total_cases")]
v = st.selectbox("Variabel iklim", num, index=num.index("station_precip_mm") if "station_precip_mm" in num else 0)
st.altair_chart(alt.Chart(d).mark_circle(opacity=0.4).encode(x=f"{v}:Q", y="total_cases:Q", color="city:N",
                tooltip=["city", "week_start_date", v, "total_cases"]).interactive())

mr = read_table("missing_report.csv")
if mr is not None:
    with st.expander("Laporan nilai hilang (sebelum imputasi)"):
        st.dataframe(mr)
with st.expander("Tabel data bersih"):
    st.dataframe(d)
