# BAB III METODOLOGI PENELITIAN

## 3.1 Alur Penelitian
<!-- Sisipkan diagram alur: data -> ingestion -> preprocessing -> feature engineering -> pemodelan -> validasi -> evaluasi -> SHAP. -->

## 3.2 Data
| Data | Sumber | Resolusi | Periode |
|---|---|---|---|
| Kasus DBD | Dinkes ... | kab/kota-minggu | ... |
| Curah hujan | CHIRPS / NASA POWER / BMKG | ... | ... |
| Suhu, kelembapan | ERA5 / NASA POWER / BMKG | ... | ... |
| NDVI | MODIS / Sentinel | ... | ... |
| Batas wilayah | BIG / GADM | - | - |

## 3.3 Pra-pemrosesan (`src/preprocessing.py`)
Konversi satuan (Kelvin ke Celsius), imputasi interpolasi linear per wilayah, batas fisik nilai, validasi kontinuitas waktu.

## 3.4 Rekayasa Fitur (`src/features.py`)
Lag dan rolling mean variabel iklim, lag kasus, fitur musiman (sin/cos), fitur spasial (rata-rata kasus tetangga),
target `H` minggu ke depan. Jelaskan alasan setiap fitur dan bagaimana kebocoran data dicegah.

## 3.5 Pemodelan
- Baseline: Naive, Seasonal naive, ARIMA, Ridge, Random Forest.
- XGBoost: parameter, objective `count:poisson`, tuning Optuna (`src/tune.py`).
- Distributed: arsitektur cluster (master/worker, core, RAM), `xgboost.spark`, jumlah worker yang diuji.

## 3.6 Skema Validasi
Pembagian latih/uji berurutan dengan *purge*, walk-forward CV (`n_splits`), leave-one-region-out.

## 3.7 Metrik Evaluasi
MAE, RMSE, R², sMAPE; waktu training, speedup `S(n) = T(1)/T(n)`, efisiensi `S(n)/n`.

## 3.8 Lingkungan Eksperimen
Spesifikasi perangkat keras, versi perangkat lunak (lihat `requirements.txt`), seed.
