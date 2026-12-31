#!/usr/bin/env bash
# Menjalankan training XGBoost terdistribusi di cluster docker-compose.
# Prasyarat: docker compose up -d --build   dan data/processed/features.parquet sudah ada
#            (jalankan dulu: bash scripts/run_all.sh --skip-spark).
#
# Contoh:
#   bash scripts/run_cluster.sh --benchmark 1,2,3
#   bash scripts/run_cluster.sh --benchmark 1,2,3 --scale-factor 200   # uji skalabilitas
set -euo pipefail
cd "$(dirname "$0")/.."

docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --driver-java-options "-Dio.netty.tryReflectionSetAccessible=true" \
  --conf spark.executor.extraJavaOptions="-Dio.netty.tryReflectionSetAccessible=true" \
  --conf spark.executor.memory=2g \
  --conf spark.cores.max=6 \
  /workspace/src/train_xgb_spark.py --master spark://spark-master:7077 "$@"
