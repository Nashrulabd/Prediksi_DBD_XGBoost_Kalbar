# Data

## Isi saat ini (prototipe)

| File | Keterangan |
|---|---|
| `raw/dengue_features_train.csv` | Fitur iklim/vegetasi mingguan DengAI (San Juan `sj` dan Iquitos `iq`), 1.456 baris |
| `raw/dengue_labels_train.csv` | Jumlah kasus dengue mingguan (`total_cases`) untuk baris yang sama |
| `raw/TEMPLATE_kalbar.csv` | **Contoh format** untuk data Kalimantan Barat (2 baris isian contoh, BUKAN data asli) |

Sumber DengAI: kompetisi *DengAI: Predicting Disease Spread* (DrivenData). Periksa ketentuan lisensi/penggunaannya
dan cantumkan sitasi pada laporan.

`interim/` dan `processed/` berisi keluaran pipeline (Parquet) dan dibuat ulang oleh `scripts/run_all.sh`.

## Beralih ke data Kalimantan Barat

1. Siapkan satu CSV fitur dan satu CSV label dengan kolom seperti `TEMPLATE_kalbar.csv`
   (kolom `city` = nama kabupaten/kota; boleh memisah fitur dan label seperti DengAI, kuncinya `city + year + weekofyear`).
   Jika data Dinkes bulanan, ubah `week` menjadi bulan dan sesuaikan `lags`, `horizon`, dan konstanta 52 pada `features.py`.
2. Ubah `paths.raw_features` dan `paths.raw_labels` di `config/config.yaml`.
3. Kolom iklim yang tidak tersedia: hapus dari `kelvin_to_celsius`, `range_rename`, `climate_vars`, `non_negative_vars`.
4. Aktifkan fitur spasial: `neighbors_file: config/neighbors_kalbar.yaml` (verifikasi dulu ketetanggaannya).
5. Jalankan ulang `bash scripts/run_all.sh`.

Sumber data yang disarankan: kasus DBD dari Dinas Kesehatan (provinsi/kabupaten/kota); curah hujan dari CHIRPS/NASA POWER/BMKG;
suhu & kelembapan dari ERA5/NASA POWER/BMKG; NDVI dari MODIS/Sentinel (Google Earth Engine); batas wilayah dari BIG/GADM.
