# Kerangka Laporan dan Jadwal

Judul: **Analisis Big Data untuk Prediksi Spasial-Temporal Penyebaran Demam Berdarah Dengue (DBD) di Kalimantan Barat
Menggunakan Algoritma Extreme Gradient Boosting (XGBoost) Berbasis Distributed Computing**

## Pemetaan bab ke artefak proyek

| Bab | Sumber isi |
|---|---|
| 1 Pendahuluan | `01_bab1_pendahuluan.md` |
| 2 Tinjauan pustaka | `02_bab2_tinjauan_pustaka.md`, `references.bib` |
| 3 Metodologi | `03_bab3_metodologi.md` (merujuk `config/config.yaml`, `src/`) |
| 4 Hasil dan pembahasan | `04_bab4_hasil_pembahasan.md` (tabel di `reports/tables/`, gambar di `reports/figures/`) |
| 5 Kesimpulan | `05_bab5_kesimpulan.md` |

## Jadwal 12 minggu

| Minggu | Kegiatan |
|---|---|
| 1-2 | Literatur, rumusan masalah, ajukan permohonan data ke Dinkes Kalbar/kab-kota |
| 2-4 | Pipeline pada DengAI: EDA, fitur, XGBoost lokal (sambil menunggu data) |
| 4-6 | Siapkan cluster Spark, XGBoost terdistribusi |
| 6-8 | Ganti ke data Kalbar, ulangi pipeline, tuning, validasi spasial-temporal |
| 8-10 | Benchmark distributed, SHAP, peta choropleth |
| 10-12 | Penulisan laporan |

## Daftar periksa sebelum menulis klaim

- [ ] Data Kalbar sudah dipakai (bukan DengAI) untuk semua tabel hasil utama.
- [ ] Ada bukti skala big data (jumlah baris/ukuran data) bila memakai istilah "big data".
- [ ] Speedup dilaporkan apa adanya, dengan spesifikasi cluster (core fisik, RAM, jumlah node).
- [ ] Validasi memakai pembagian berurutan waktu (bukan acak) dan uji spasial.
- [ ] Baseline sederhana (naive/ARIMA) dilaporkan; XGBoost tidak otomatis dianggap terbaik.
- [ ] Keterbatasan data (pelaporan kasus tidak seragam, data hilang, jumlah wilayah) ditulis di pembahasan.
