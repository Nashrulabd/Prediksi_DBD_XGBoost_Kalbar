# BAB I PENDAHULUAN

## 1.1 Latar Belakang
<!-- Isi: beban DBD di Indonesia dan Kalimantan Barat (cantumkan data & sitasi dari Kemenkes/Dinkes terbaru),
     kaitan iklim (curah hujan, suhu, kelembapan) dan vegetasi dengan populasi nyamuk Aedes, kebutuhan sistem
     peringatan dini, keterbatasan model klasik, peluang machine learning, dan kebutuhan komputasi terdistribusi
     saat data iklim beresolusi tinggi bertambah besar. -->

## 1.2 Rumusan Masalah
1. Bagaimana membangun pipeline big data untuk mengintegrasikan data kasus DBD, iklim, dan lingkungan Kalimantan Barat?
2. Seberapa akurat XGBoost memprediksi jumlah kasus DBD `H` minggu ke depan per kabupaten/kota dibandingkan baseline?
3. Variabel dan lag waktu apa yang paling berpengaruh (SHAP)?
4. Bagaimana kinerja komputasi (waktu training, speedup) XGBoost terdistribusi pada beberapa worker?

## 1.3 Tujuan Penelitian
<!-- Satu tujuan untuk setiap rumusan masalah di atas. -->

## 1.4 Batasan Masalah
- Wilayah: 14 kabupaten/kota Kalimantan Barat; periode data: ...
- Target prediksi: jumlah kasus per minggu (horizon `H` minggu).
- Algoritma utama: XGBoost; platform terdistribusi: Apache Spark (`xgboost.spark`).

## 1.5 Manfaat Penelitian
<!-- Akademik, praktis (Dinkes), dan teknis. -->

## 1.6 Sistematika Penulisan
