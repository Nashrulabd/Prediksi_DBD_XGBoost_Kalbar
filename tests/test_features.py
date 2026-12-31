"""Uji dasar: tidak ada kebocoran data & implementasi pandas == PySpark.

Jalankan:  python -m pytest -q tests   (atau: python tests/test_features.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import build_features, build_features_spark, get_feature_columns  # noqa: E402
from src.utils import load_config, resolve  # noqa: E402


def _data():
    cfg = load_config()
    return cfg, pd.read_parquet(resolve(cfg["paths"]["interim"]))


def test_target_is_future_cases():
    cfg, clean = _data()
    c, h = cfg["columns"], cfg["horizon"]
    feats = build_features(clean, cfg)
    r = feats[c["region"]].iloc[0]
    series = clean[clean[c["region"]] == r].set_index(c["date"])[c["target"]]
    row = feats[feats[c["region"]] == r].iloc[10]
    dates = list(series.index)
    expected = series.iloc[dates.index(row[c["date"]]) + h]
    assert row["target"] == expected


def test_split_is_chronological_with_purge():
    cfg, clean = _data()
    c, h = cfg["columns"], cfg["horizon"]
    feats = build_features(clean, cfg)
    for _, g in feats.groupby(c["region"]):
        g = g.sort_values(c["date"])
        s = g["split"].tolist()
        assert s == sorted(s, key={"train": 0, "purged": 1, "test": 2}.get)
        assert s.count("purged") == h
        last_train = g[g.split == "train"][c["date"]].max()
        first_test = g[g.split == "test"][c["date"]].min()
        assert last_train < first_test


def test_no_target_column_in_features():
    cfg, clean = _data()
    feats = build_features(clean, cfg)
    cols = get_feature_columns(feats, cfg)
    assert "target" not in cols and cfg["columns"]["target"] not in cols and "split" not in cols


def test_pandas_equals_spark():
    from pyspark.sql import SparkSession

    cfg, clean = _data()
    c = cfg["columns"]
    pdf = build_features(clean, cfg)
    spark = SparkSession.builder.master("local[2]").appName("test").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    sdf = spark.createDataFrame(clean.assign(**{c["date"]: clean[c["date"]].dt.date}))
    out = build_features_spark(sdf, cfg).toPandas()
    spark.stop()

    out[c["date"]] = pd.to_datetime(out[c["date"]])
    keys = [c["region"], c["date"]]
    a = pdf.sort_values(keys).reset_index(drop=True)
    b = out.sort_values(keys).reset_index(drop=True)
    assert len(a) == len(b)
    assert (a["split"] == b["split"]).all()
    for col in get_feature_columns(a, cfg) + ["target"]:
        np.testing.assert_allclose(a[col].astype(float), b[col].astype(float), rtol=1e-6, atol=1e-6,
                                   err_msg=col, equal_nan=True)


if __name__ == "__main__":
    test_target_is_future_cases()
    test_split_is_chronological_with_purge()
    test_no_target_column_in_features()
    test_pandas_equals_spark()
    print("semua uji lulus")
