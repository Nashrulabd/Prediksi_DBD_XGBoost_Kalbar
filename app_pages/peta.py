import pandas as pd
import pydeck as pdk
import streamlit as st

from app_common import CATATAN_DATA, KALBAR_PUSAT

st.title("Peta wilayah")
st.info(CATATAN_DATA)
st.write(
    "Halaman ini menampilkan nilai per kabupaten/kota di Kalimantan Barat. Data DengAI tidak punya wilayah Kalbar, "
    "jadi peta baru terisi bila kamu mengunggah hasil prediksi atau data per wilayah. Format CSV: kolom "
    "`wilayah` (nama kabupaten/kota) dan `nilai` (mis. prediksi kasus)."
)
with st.expander("Nama wilayah yang dikenali"):
    st.write(", ".join(KALBAR_PUSAT))
    st.caption("Titik memakai koordinat perkiraan pusat wilayah, bukan batas administrasi. Untuk peta choropleth "
               "sungguhan, pakai shapefile batas kabupaten/kota (BIG atau GADM) dengan geopandas.")

up = st.file_uploader("CSV (wilayah, nilai)", type="csv")
demo = st.toggle("Tampilkan DEMO dengan data simulasi acak", value=False)

if up is not None:
    d = pd.read_csv(up)
    if not {"wilayah", "nilai"} <= set(d.columns):
        st.error("CSV harus punya kolom `wilayah` dan `nilai`.")
        st.stop()
    judul = "Data yang diunggah"
elif demo:
    import numpy as np

    rng = np.random.default_rng(0)
    d = pd.DataFrame({"wilayah": list(KALBAR_PUSAT), "nilai": rng.integers(2, 60, len(KALBAR_PUSAT))})
    judul = "DEMO: DATA SIMULASI ACAK, BUKAN HASIL PENELITIAN"
    st.error(judul)
else:
    st.stop()

d["lat"] = d["wilayah"].map(lambda w: KALBAR_PUSAT.get(str(w).strip(), (None, None))[0])
d["lon"] = d["wilayah"].map(lambda w: KALBAR_PUSAT.get(str(w).strip(), (None, None))[1])
tak = d[d["lat"].isna()]["wilayah"].tolist()
if tak:
    st.warning(f"Nama tidak dikenali dan dilewati: {', '.join(map(str, tak))}")
d = d.dropna(subset=["lat"]).copy()
if d.empty:
    st.stop()
mx = d["nilai"].max() or 1
d["radius"] = 8000 + 40000 * d["nilai"] / mx
d["r"] = (255 * d["nilai"] / mx).astype(int)
layer = pdk.Layer("ScatterplotLayer", d, get_position="[lon, lat]", get_radius="radius",
                  get_fill_color="[r, 80, 255 - r, 160]", pickable=True)
st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=pdk.ViewState(latitude=0.2, longitude=110.5, zoom=6),
                         tooltip={"text": "{wilayah}: {nilai}"}))
st.dataframe(d[["wilayah", "nilai"]].sort_values("nilai", ascending=False), hide_index=True)
