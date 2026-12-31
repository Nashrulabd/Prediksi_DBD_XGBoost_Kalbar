# Prediksi Spasial-Temporal DBD dengan XGBoost Terdistribusi (Spark)

Kerangka penelitian **"Analisis Big Data untuk Prediksi Spasial-Temporal Penyebaran DBD di Kalimantan Barat
Menggunakan XGBoost Berbasis Distributed Computing"**.

> **Status data.** Proyek ini berjalan penuh pada dataset **DengAI** (San Juan & Iquitos, 1.456 minggu) sebagai
> **prototipe**. Itu *bukan* data Kalimantan Barat dan bukan skala big data. Untuk penelitian sebenarnya Anda perlu
> data kasus DBD Kalbar (Dinkes) + data iklim, lalu mengikuti `data/README.md` (cukup ubah `config/config.yaml`).
> Klaim "big data" perlu didukung data grid iklim resolusi tinggi dan uji skalabilitas (lihat bagian *Skalabilitas*).

## Alur penelitian dan file yang mengerjakannya

| # | Tahap | File |
|---|---|---|
| 1-2 | Rumusan masalah, studi literatur | `thesis/` |
| 3 | Pengumpulan data | `data/raw/`, `data/README.md` |
| 4 | Data engineering (gabung, bersihkan, Parquet) | `src/data_ingestion.py`, `src/preprocessing.py` |
| 5 | EDA | `notebooks/01_eda.ipynb` |
| 6 | Feature engineering (lag, rolling, musiman, spatial lag) | `src/features.py`, `notebooks/02_*.ipynb` |
| 7 | Model: baseline, XGBoost lokal, **XGBoost Spark**, tuning | `src/baselines.py`, `src/train_xgb_spark.py`, `src/tune.py`, `notebooks/03_*`, `04_*` |
| 8-9 | Validasi & evaluasi (time split, walk-forward, leave-one-region-out) | `src/evaluate.py` |
| 10 | Interpretasi SHAP | `src/explain.py`, `notebooks/05_*.ipynb` |
| 11 | Visualisasi | `src/visualize.py` |
| 12 | Laporan | `thesis/` |

## Cara menjalankan

Disarankan **Python 3.11 + Java 17** (Spark 3.5 belum mendukung Python 3.13; Java 21 bermasalah dengan Arrow di Spark 3.5).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash scripts/run_all.sh                 # seluruh pipeline lokal
bash scripts/run_all.sh --tune          # + tuning Optuna (40 percobaan)
bash scripts/run_all.sh --skip-spark    # tanpa Spark
python -m pytest -q tests               # uji kebocoran data & kesetaraan pandas = Spark
```

Per tahap: `python -m src.data_ingestion`, `src.preprocessing`, `src.features`, `src.baselines`, `src.evaluate`,
`src.train_xgb_spark --benchmark 1,2,4`, `src.explain`, `src.visualize`.

### Cluster Spark (Docker)

```bash
docker compose up -d --build            # 1 master + 3 worker (UI: http://localhost:8080)
bash scripts/run_all.sh --skip-spark    # buat features.parquet
bash scripts/run_cluster.sh --benchmark 1,2,3
docker compose down
```

## Desain eksperimen (penting untuk validitas)

- **Target**: kasus `horizon` minggu ke depan (default 4, `config.yaml`). Fitur di minggu *t* hanya memakai data sampai *t*.
- **Tanpa kebocoran**: pembagian latih/uji berurutan waktu per wilayah (80/20) dengan *purge* sebanyak `horizon`
  baris di batas latih-uji; 52 minggu pertama dibuang (lag belum lengkap).
- **Baseline**: Naive, Seasonal naive, ARIMA, Ridge, Random Forest, XGBoost lokal.
- **Validasi**: walk-forward CV pada data latih, dan *leave-one-region-out* untuk generalisasi spasial.
- **Metrik**: MAE, RMSE, R², sMAPE; plus waktu training/speedup untuk eksperimen terdistribusi.

## Hasil prototipe pada DengAI (horizon 4 minggu, data uji 269 minggu)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Naive (kasus terakhir) | 11,86 | 20,94 | 0,43 |
| Seasonal naive | 19,89 | 34,43 | -0,53 |
| ARIMA(2,0,1) | 11,58 | 19,92 | 0,49 |
| Ridge | 11,53 | 18,66 | 0,55 |
| Random Forest | 13,87 | 29,86 | -0,15 |
| **XGBoost (lokal, Poisson)** | **9,51** | **15,51** | **0,69** |

Hasil persis ada di `reports/tables/` dan dapat berubah sedikit antar versi pustaka.
Catatan interpretasi yang perlu jujur ditulis di laporan:

1. Fitur terpenting menurut SHAP adalah **kasus terbaru** (`total_cases_lag0`, rata-rata 4 minggu); variabel iklim
   berkontribusi jauh lebih kecil. Model sebagian besar "mengikuti tren kasus".
2. Spatial CV (leave-one-region-out) **buruk** pada DengAI (mis. R² negatif saat menguji San Juan): dua kota ini berbeda
   dan hanya dua wilayah, jadi klaim "generalisasi spasial" tidak dapat dibuat dari data ini. Dengan 14 kabupaten/kota
   Kalbar uji ini baru bermakna.
3. `objective=count:poisson` dipilih karena data berupa cacahan; pada walk-forward CV (data latih saja) MAE rata-rata
   8,8 vs 11,7 untuk `reg:squarederror`. `base_score` diset ke rata-rata target latih karena tanpa itu hasil Poisson
   sangat bergantung versi XGBoost (lihat `src/utils.py`).

## Skalabilitas (jujur soal "distributed")

Data DengAI hanya ±1.000 baris latih, jadi menambah worker **tidak mempercepat** (overhead komunikasi lebih besar daripada
komputasi). Pada uji di mesin 2-core: 1 worker 6,9 dtk, 2 worker 8,2 dtk, 4 worker 12,7 dtk. Ini hasil yang wajar dan
sebaiknya dilaporkan apa adanya. Untuk menunjukkan manfaat terdistribusi:

- gunakan data yang jauh lebih besar (mis. grid harian ERA5/CHIRPS per sel untuk seluruh Kalbar, jutaan baris), dan
- jalankan di cluster dengan core fisik cukup (`scripts/run_cluster.sh`), bukan satu mesin kecil.

Opsi `--scale-factor N` menggandakan data latih **secara sintetis hanya untuk mengukur waktu**; jangan memakainya untuk
mengklaim akurasi. Satu worker pada Spark menghasilkan model yang identik dengan XGBoost lokal (MAE sama persis, 9,514);
dengan lebih banyak worker hasil sedikit berbeda karena histogram digabung antar-partisi, ini normal.

## Batasan yang diketahui

- `build_features_spark()` belum memuat fitur ketetanggaan (spatial lag); fitur itu hanya di versi pandas. Kode akan
  memberi galat jelas bila `neighbors_file` diisi lalu versi Spark dipanggil.
- `config/neighbors_kalbar.yaml` adalah **draf** dan harus diverifikasi dengan peta batas administrasi.
- Pipeline mengasumsikan data mingguan. Untuk data bulanan ubah konstanta 52 (`features.py`) dan nilai `lags`/`horizon`.
- Di `src/train_xgb_spark.py`, fitur dirakit dengan `VectorAssembler` karena `xgboost.spark` hanya menerima daftar kolom
  fitur pada GPU.
- Kombinasi versi teruji: Python 3.11, Java 17, pyspark 3.5.1, xgboost 2.1.4, scikit-learn 1.6.1, pandas 2.2.3.
  `xgboost>=3` membutuhkan pyspark 4; `scikit-learn>=1.7` merusak `save_model` pada xgboost 2.1.
- Pengujian cluster Docker (`docker-compose.yml`) **belum dijalankan** saat proyek ini dibuat (tidak ada Docker di
  lingkungan pembuat); mode lokal Spark sudah diuji. Jika ada galat build/jaringan, periksa tag image
  `apache/spark:3.5.1-python3` dan jumlah core pada `docker-compose.yml`.


## Aplikasi Streamlit (dashboard)

```bash
python -m pip install "streamlit>=1.50"
streamlit run app.py
```

Aplikasi membaca `reports/tables/*.csv`, `data/processed/` dan `models/xgb_local.json`, jadi jalankan dulu
pipeline (`scripts/run_all.sh` atau langkah di atas). Halaman: Beranda, Data dan EDA, Perbandingan model,
Prediksi vs aktual, SHAP, Benchmark Spark, Prediksi data baru (unggah CSV), Peta wilayah (siap data Kalbar;
mode demo memakai data simulasi yang berlabel). Uji otomatis halaman: `python scripts/test_app.py`.
Aplikasi menampilkan catatan bahwa data adalah DengAI, bukan Kalbar; hapus catatan di `app_common.py`
(`CATATAN_DATA`) hanya setelah memakai data Kalbar.
