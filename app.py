"""Aplikasi Streamlit: dashboard hasil prediksi DBD dengan XGBoost.

Jalankan:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Prediksi DBD dengan XGBoost", page_icon="🦟", layout="wide")

halaman = st.navigation(
    [
        st.Page("app_pages/beranda.py", title="Beranda", icon="🏠", default=True),
        st.Page("app_pages/data_eda.py", title="Data dan EDA", icon="📊"),
        st.Page("app_pages/model.py", title="Perbandingan model", icon="⚖️"),
        st.Page("app_pages/prediksi.py", title="Prediksi vs aktual", icon="📈"),
        st.Page("app_pages/shap_page.py", title="Interpretasi SHAP", icon="🔍"),
        st.Page("app_pages/benchmark.py", title="Benchmark Spark", icon="⚡"),
        st.Page("app_pages/prediksi_baru.py", title="Prediksi data baru", icon="📤"),
        st.Page("app_pages/peta.py", title="Peta wilayah", icon="🗺️"),
    ]
)
with st.sidebar:
    st.caption("Proyek: prediksi spasial-temporal DBD, XGBoost, Spark")
halaman.run()
