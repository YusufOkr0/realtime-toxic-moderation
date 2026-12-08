"""MLlib Pipeline eğitimi (Spark).

1. Eğitim parçası %85 fit / %15 doğrulama olarak ayrılır.
2. Özellik aşamaları (temizlik + kelime / harf 4-gram TF-IDF) fit kümesinde bir kez öğrenilir.
3. Logistic Regression birkaç regParam değeriyle eğitilir; doğrulamada PR-AUC'si en yüksek olan seçilir.
4. Karar eşiği doğrulamada F1'i en yüksek yapan değer olarak seçilir ve modele yazılır.
5. Özellik aşamaları + seçilen model tek bir PipelineModel olarak kaydedilir.

Test (hold-out) kümesine burada hiç dokunulmaz; o, training/evaluate.py'nin işi.

    docker compose run --rm trainer python training/train.py
"""
import json
import os
import time

import numpy as np
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from training.common import SEED, SPLITS_DIR, TARGET, get_spark
from training.pipeline import classifier, feature_stages

MODEL_DIR = "models/toxic_pipeline"
META_PATH = "models/model_meta.json"
REG_PARAMS = [1e-6, 3e-6, 1e-5]   # ablasyonda en iyisi 3e-6 çıktı (reports/ablation.md)


def best_f1_threshold(y: np.ndarray, p: np.ndarray):
    """0.05..0.95 arasındaki eşiklerden F1'i en yüksek olanı döndürür."""
    best = (0.5, -1.0)
    for t in np.arange(0.05, 0.96, 0.01):
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        precision = tp / max(pred.sum(), 1)
        recall = tp / max((y == 1).sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if f1 > best[1]:
            best = (round(float(t), 2), float(f1))
    return best


def main():
    spark = get_spark("toxic-train")
    t0 = time.time()

    train = spark.read.parquet(os.path.join(SPLITS_DIR, "train"))
    fit_df, val_df = train.randomSplit([0.85, 0.15], seed=SEED)

    pos_rate = fit_df.agg(F.avg(TARGET)).first()[0]

    print(f"fit: {fit_df.count():,} satır, doğrulama: {val_df.count():,} satır, pozitif oran: {pos_rate:.4f}")

    features = Pipeline(stages=feature_stages()).fit(fit_df)
    fit_feat = features.transform(fit_df).select("features", TARGET).cache()
    val_feat = features.transform(val_df).select("features", TARGET).cache()
    n_features = fit_feat.first()["features"].size
    print(f"özellik vektörü boyutu: {n_features:,}")

    pr_auc = BinaryClassificationEvaluator(labelCol=TARGET, metricName="areaUnderPR")
    search = []
    best_model, best_score = None, -1.0
    for reg in REG_PARAMS:
        model = classifier(reg).fit(fit_feat)
        score = pr_auc.evaluate(model.transform(val_feat))
        search.append({"regParam": reg, "val_pr_auc": round(score, 4)})
        print(f"regParam={reg:<5} doğrulama PR-AUC={score:.4f}")
        if score > best_score:
            best_model, best_score = model, score

    val_pred = (
        best_model.transform(val_feat)
        .select(F.col(TARGET).alias("y"), vector_to_array("probability")[1].alias("p"))
        .toPandas()
    )
    threshold, val_f1 = best_f1_threshold(val_pred["y"].to_numpy(), val_pred["p"].to_numpy())
    best_model.setThreshold(threshold)
    print(f"seçilen regParam={best_model.getRegParam()}, eşik={threshold} (doğrulama F1={val_f1:.4f})")

    model = PipelineModel(stages=features.stages + [best_model])
    model.write().overwrite().save(MODEL_DIR)

    meta = {
        "model_dir": MODEL_DIR,
        "spark_version": spark.version,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_seconds": round(time.time() - t0),
        "fit_rows": fit_feat.count(),
        "validation_rows": val_feat.count(),
        "positive_rate": round(pos_rate, 4),
        "n_features": n_features,
        "reg_param_search": search,
        "reg_param": best_model.getRegParam(),
        "threshold": threshold,
        "validation_f1": round(val_f1, 4),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    spark.stop()


if __name__ == "__main__":
    main()
