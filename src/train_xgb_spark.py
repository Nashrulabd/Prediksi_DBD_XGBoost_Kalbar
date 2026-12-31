"""Tahap 7: pelatihan XGBoost terdistribusi dengan xgboost.spark (SparkXGBRegressor).

Contoh:
  # lokal (Spark local mode, simulasi worker = task paralel)
  python -m src.train_xgb_spark --workers 2

  # benchmark speedup 1,2,4 worker
  python -m src.train_xgb_spark --benchmark 1,2,4

  # uji skalabilitas: gandakan data latih 200x (HANYA untuk ukur waktu)
  python -m src.train_xgb_spark --benchmark 1,2,4 --scale-factor 200

  # cluster docker-compose
  spark-submit --master spark://spark-master:7077 src/train_xgb_spark.py --benchmark 1,2,4

Keluaran:
  reports/tables/benchmark_workers.csv
  reports/tables/predictions_xgb_spark.csv
  models/xgb_spark/
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import regression_metrics  # noqa: E402
from src.utils import ensure_dir, get_xgb_params, load_config, load_feature_columns, resolve  # noqa: E402


def get_spark(cfg: dict, master: str | None = None):
    import os

    from pyspark.sql import SparkSession

    # Worker Python = interpreter yang sama dengan driver (mencegah mismatch versi/paket).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    # Flag JVM untuk Arrow di Java 17/21. Pada mode lokal JVM driver baru dibuat di sini,
    # sehingga flag harus lewat PYSPARK_SUBMIT_ARGS (pada spark-submit gunakan --driver-java-options).
    os.environ.setdefault(
        "PYSPARK_SUBMIT_ARGS",
        '--driver-java-options "-Dio.netty.tryReflectionSetAccessible=true" pyspark-shell',
    )

    s = cfg["spark"]
    builder = (
        SparkSession.builder.appName(s["app_name"])
        .config("spark.sql.shuffle.partitions", s["shuffle_partitions"])
        .config("spark.executor.memory", s["executor_memory"])
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        # Arrow + Java 17/21 membutuhkan flag ini (tanpa itu muncul error sun.misc.Unsafe)
        .config("spark.driver.extraJavaOptions", "-Dio.netty.tryReflectionSetAccessible=true")
        .config("spark.executor.extraJavaOptions", "-Dio.netty.tryReflectionSetAccessible=true")
        .config("spark.ui.showConsoleProgress", "false")
    )
    m = master or s["master"]
    if m:
        builder = builder.master(m)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def fit_once(train_sdf, feature_cols: list[str], params: dict, workers: int, seed: int):
    from pyspark.ml.feature import VectorAssembler
    from xgboost.spark import SparkXGBRegressor

    # xgboost.spark hanya menerima daftar kolom untuk GPU, jadi di CPU fitur dirakit menjadi satu vektor.
    # handleInvalid="keep" mempertahankan NaN (dianggap missing oleh XGBoost).
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="keep")
    est = SparkXGBRegressor(
        features_col="features",
        label_col="target",
        prediction_col="prediction",
        num_workers=workers,
        device="cpu",
        missing=float("nan"),
        random_state=seed,
        **params,
    )
    train_sdf = assembler.transform(train_sdf).select("features", "target").repartition(workers).cache()
    train_sdf.count()  # materialisasi cache agar waktu fit tidak memuat I/O
    t0 = time.perf_counter()
    model = est.fit(train_sdf)
    elapsed = time.perf_counter() - t0
    train_sdf.unpersist()
    return model, elapsed, assembler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--master", default=None, help="mis. local[4] atau spark://spark-master:7077")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--benchmark", default=None, help="daftar jumlah worker, mis. 1,2,4")
    ap.add_argument("--scale-factor", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cols = load_feature_columns(cfg)
    seed = cfg["seed"]
    scale = args.scale_factor or cfg["benchmark"]["scale_factor"]
    worker_list = (
        [int(x) for x in args.benchmark.split(",")] if args.benchmark else [args.workers]
    )

    from pyspark.sql import functions as F

    spark = get_spark(cfg, args.master)
    sdf = spark.read.parquet(str(resolve(cfg["paths"]["processed"])))
    sdf = sdf.na.fill(float("nan"), subset=cols)  # null -> NaN (XGBoost menganggapnya missing)
    for col in cols + ["target"]:
        sdf = sdf.withColumn(col, F.col(col).cast("double"))

    train = sdf.filter(F.col("split") == "train")
    test = sdf.filter(F.col("split") == "test")
    if scale > 1:
        base = train
        for _ in range(scale - 1):
            train = train.union(base)
        print(f"[spark] data latih digandakan {scale}x (sintetis, hanya untuk uji skalabilitas)")
    n_train = train.count()
    params = get_xgb_params(cfg, train.agg(F.avg('target')).first()[0])
    print(f"[spark] master={spark.sparkContext.master} | n_latih={n_train} | n_uji={test.count()} "
          f"| n_fitur={len(cols)}")

    rows, last_model, last_pred = [], None, None
    for w in worker_list:
        model, secs, assembler = fit_once(train.select(*cols, "target"), cols, params, w, seed)
        pdf = (
            model.transform(assembler.transform(test)).select(cfg["columns"]["region"], cfg["columns"]["date"], "target", "prediction")
            .toPandas().sort_values([cfg["columns"]["region"], cfg["columns"]["date"]])
        )
        pdf["prediction"] = pdf["prediction"].clip(lower=0)
        m = regression_metrics(pdf["target"], pdf["prediction"])
        rows.append({"workers": w, "n_train": n_train, "fit_seconds": round(secs, 3), **m})
        print(f"[spark] workers={w}  fit={secs:.2f}s  MAE={m['MAE']:.3f}  RMSE={m['RMSE']:.3f}  R2={m['R2']:.3f}")
        last_model, last_pred = model, pdf

    bench = pd.DataFrame(rows)
    base_t = bench.loc[bench.workers == bench.workers.min(), "fit_seconds"].iloc[0]
    bench["speedup"] = (base_t / bench["fit_seconds"]).round(3)
    bench["efficiency"] = (bench["speedup"] / (bench["workers"] / bench["workers"].min())).round(3)

    tab = ensure_dir(cfg["paths"]["tables"])
    bench.to_csv(tab / "benchmark_workers.csv", index=False)
    last_pred.rename(columns={cfg["columns"]["region"]: "region", cfg["columns"]["date"]: "date",
                              "target": "y_true", "prediction": "XGBoost (Spark)"}
                     ).to_csv(tab / "predictions_xgb_spark.csv", index=False)
    try:
        last_model.write().overwrite().save(str(ensure_dir(cfg["paths"]["models"]) / "xgb_spark"))
    except Exception as exc:  # penyimpanan model bersifat opsional
        print(f"[spark] model tidak disimpan: {exc}")

    print(bench.to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()
