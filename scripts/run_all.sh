#!/usr/bin/env bash
# Menjalankan seluruh pipeline secara lokal (tanpa Docker).
# Pemakaian:  bash scripts/run_all.sh [--tune] [--skip-arima] [--skip-spark]
set -euo pipefail
cd "$(dirname "$0")/.."

TUNE=0; ARIMA=""; SPARK=1
for a in "$@"; do
  case "$a" in
    --tune) TUNE=1 ;;
    --skip-arima) ARIMA="--skip-arima" ;;
    --skip-spark) SPARK=0 ;;
  esac
done

export PYSPARK_PYTHON="${PYSPARK_PYTHON:-$(which python)}"

echo "== 1/9 Ingestion ==";            python -m src.data_ingestion
echo "== 2/9 Preprocessing ==";        python -m src.preprocessing
echo "== 3/9 Feature engineering ==";  python -m src.features
if [ "$TUNE" = "1" ]; then
  echo "== 4/9 Tuning (Optuna) ==";    python -m src.tune --trials 40
fi
echo "== 5/9 Baselines + XGBoost lokal =="; python -m src.baselines $ARIMA
echo "== 6/9 Validasi (walk-forward & spasial) =="; python -m src.evaluate
if [ "$SPARK" = "1" ]; then
  echo "== 7/9 XGBoost terdistribusi (Spark) =="; python -m src.train_xgb_spark --benchmark 1,2,4
fi
echo "== 8/9 SHAP ==";                 python -m src.explain
echo "== 9/9 Grafik ==";               python -m src.visualize
echo "Selesai. Lihat reports/tables dan reports/figures."
