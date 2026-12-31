import altair as alt
import streamlit as st

from app_common import need, read_table

st.title("Benchmark XGBoost terdistribusi (Spark)")
b = read_table("benchmark_workers.csv")
if not need(b, "benchmark_workers.csv"):
    st.stop()
st.dataframe(b.round(3), hide_index=True)

w = "num_workers" if "num_workers" in b.columns else b.columns[0]
cols = [c for c in ("speedup", "efficiency") if c in b.columns]
if cols:
    long = b.melt(id_vars=[w], value_vars=cols, var_name="ukuran", value_name="nilai")
    st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
        x=alt.X(f"{w}:O", title="Jumlah worker"), y="nilai:Q", color="ukuran:N"))
st.warning(
    "Speedup di bawah 1 wajar: data hanya ±1.000 baris dan Spark berjalan di mode lokal (semua worker memakai "
    "satu mesin), sehingga biaya koordinasi melebihi pekerjaan yang dibagi. Hasil ini bukan bukti skalabilitas "
    "pada data besar; itu memerlukan cluster multi-node dan data yang jauh lebih besar."
)
