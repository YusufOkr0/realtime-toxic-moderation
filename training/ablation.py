"""Pipeline adımlarının tek tek denenmesi (ablasyon), yalnızca doğrulama kümesinde.

Her adım bir öncekinin kazananının üstüne tek bir değişiklik yapar. Değişiklik, doğrulama PR-AUC'si
belirlenen eşikten fazla artırıyorsa (ya da sadeleştirmeyse ve belirgin düşürmüyorsa) tutulur.
Test (hold-out) kümesine dokunulmaz.
Çıktılar: reports/ablation.md, reports/ablation.json

    docker compose run --rm trainer python training/ablation.py
"""
import json
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (
    IDF, CountVectorizer, HashingTF, NGram, Normalizer, RegexTokenizer, SQLTransformer, VectorAssembler,
)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from training.common import REPORTS_DIR, SEED, SPLITS_DIR, TARGET, get_spark
from training.pipeline import CLEAN_SQL
from training.train import best_f1_threshold

# İlk modelin temizlik adımı (karşılaştırma için): lower() URL aramasından sonra, caps_ratio kısaltmalarda 1.
OLD_CLEAN_SQL = r"""
SELECT *,
  lower(regexp_replace(regexp_replace(regexp_replace(comment_text, '[\\r\\n]+', ' '),
    'https?://\\S+|www\\.\\S+', ' urltoken '), '\\b\\d{1,3}(\\.\\d{1,3}){3}\\b', ' iptoken ')) AS clean_text,
  length(regexp_replace(comment_text, '[^A-Z]', ''))
    / greatest(length(regexp_replace(comment_text, '[^A-Za-z]', '')), 1) AS caps_ratio
FROM __THIS__
"""
CHAR_SQL = "SELECT *, substring(clean_text, 1, 800) AS char_text FROM __THIS__"

GRID_RAW = [1e-4, 1e-3, 1e-2, 1e-1]               # normalize edilmemiş TF-IDF için
GRID_NORM = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4]         # L2 normalize edilmiş vektörler için

BASE = dict(sql="old", std=True, norm=False, bigrams=True, weights=True, binary=False,
            chars=False, caps=True, grid=[0.1])

# (ad, değişiklik, tutma kuralı: doğrulama PR-AUC farkı bu değerden büyük/eşitse değişiklik kalır)
STEPS = [
    ("B0 ilk model", {}, None),
    ("R1 standardization=False", dict(std=False, grid=GRID_RAW), None),
    ("R2 temizlik düzeltmesi + L2 Normalizer + bigram yok",
     dict(sql="new", norm=True, bigrams=False, grid=GRID_NORM), None),
    ("R3 sınıf ağırlığı yok", dict(weights=False), -0.005),
    ("R4 binary TF (var/yok)", dict(binary=True), 0.0),
    ("R5 + harf 4-gram", dict(chars=True), 0.01),
    ("R6 + kelime bigram", dict(bigrams=True), 0.01),
    ("R7 caps_ratio yok", dict(caps=False), -0.002),
]


def text_block(stages, tokens, name, cfg, vocab, min_df):
    stages += [
        CountVectorizer(inputCol=tokens, outputCol=f"{name}_tf", vocabSize=vocab, minDF=min_df,
                        binary=cfg["binary"]),
        IDF(inputCol=f"{name}_tf", outputCol=f"{name}_tfidf"),
    ]
    if not cfg["norm"]:
        return f"{name}_tfidf"
    stages.append(Normalizer(inputCol=f"{name}_tfidf", outputCol=f"{name}_vec", p=2.0))
    return f"{name}_vec"


def build_features(cfg):
    stages = [SQLTransformer(statement=CLEAN_SQL if cfg["sql"] == "new" else OLD_CLEAN_SQL),
              RegexTokenizer(inputCol="clean_text", outputCol="tokens", pattern="[^a-z0-9]+")]
    vectors = [text_block(stages, "tokens", "word", cfg, 50_000, 3)]
    if cfg["bigrams"]:
        stages.append(NGram(n=2, inputCol="tokens", outputCol="bigrams"))
        vectors.append(text_block(stages, "bigrams", "bigram", cfg, 50_000, 5))
    if cfg["chars"]:
        stages += [
            SQLTransformer(statement=CHAR_SQL),
            RegexTokenizer(inputCol="char_text", outputCol="chars", pattern=".", gaps=False),
            NGram(n=4, inputCol="chars", outputCol="char_ngrams"),
            HashingTF(inputCol="char_ngrams", outputCol="char_tf", numFeatures=1 << 16, binary=True),
            IDF(inputCol="char_tf", outputCol="char_tfidf", minDocFreq=5),
            Normalizer(inputCol="char_tfidf", outputCol="char_vec", p=2.0),
        ]
        vectors.append("char_vec")
    if cfg["caps"]:
        vectors.append("caps_ratio")
    stages.append(VectorAssembler(inputCols=vectors, outputCol="features"))
    return Pipeline(stages=stages)


def run(cfg, fit_df, val_df):
    t0 = time.time()
    features = build_features(cfg).fit(fit_df)
    fit_feat = features.transform(fit_df).select("features", TARGET, "class_weight").cache()
    val_feat = features.transform(val_df).select("features", TARGET).cache()
    n_features = fit_feat.first()["features"].size

    pr = BinaryClassificationEvaluator(labelCol=TARGET, metricName="areaUnderPR")
    roc = BinaryClassificationEvaluator(labelCol=TARGET, metricName="areaUnderROC")
    grid, best, best_score = [], None, -1.0
    for reg in cfg["grid"]:
        lr = LogisticRegression(featuresCol="features", labelCol=TARGET, regParam=reg, elasticNetParam=0.0,
                                maxIter=100, standardization=cfg["std"])
        if cfg["weights"]:
            lr.setWeightCol("class_weight")
        model = lr.fit(fit_feat)
        score = pr.evaluate(model.transform(val_feat))
        grid.append({"regParam": reg, "val_pr_auc": round(score, 4)})
        print(f"    regParam={reg:<7g} val PR-AUC={score:.4f}  iter={model.summary.totalIterations}", flush=True)
        if score > best_score:
            best, best_score = model, score

    val_pred = best.transform(val_feat).cache()
    p = val_pred.select(F.col(TARGET).alias("y"), vector_to_array("probability")[1].alias("p")).toPandas()
    threshold, f1 = best_f1_threshold(p["y"].to_numpy(), p["p"].to_numpy())
    result = {
        "val_pr_auc": round(best_score, 4),
        "val_roc_auc": round(roc.evaluate(val_pred), 4),
        "fit_pr_auc": round(pr.evaluate(best.transform(fit_feat)), 4),
        "val_f1": round(f1, 4),
        "threshold": threshold,
        "reg_param": best.getRegParam(),
        "reg_at_grid_edge": len(cfg["grid"]) > 1 and best.getRegParam() in (cfg["grid"][0], cfg["grid"][-1]),
        "iterations": best.summary.totalIterations,
        "n_features": n_features,
        "seconds": round(time.time() - t0),
        "grid": grid,
    }
    for df in (fit_feat, val_feat, val_pred):
        df.unpersist()
    return result


def main():
    spark = get_spark("toxic-ablation")
    train = spark.read.parquet(os.path.join(SPLITS_DIR, "train"))
    fit_df, val_df = train.randomSplit([0.85, 0.15], seed=SEED)   # train.py ile aynı bölme
    pos_rate = fit_df.agg(F.avg(TARGET)).first()[0]
    fit_df = fit_df.withColumn(
        "class_weight", F.when(F.col(TARGET) == 1, 0.5 / pos_rate).otherwise(0.5 / (1 - pos_rate))
    ).cache()
    val_df = val_df.cache()
    print(f"fit: {fit_df.count():,}  doğrulama: {val_df.count():,}", flush=True)

    current, current_score, rows = dict(BASE), None, []
    for name, change, keep_if in STEPS:
        cfg = {**current, **change}
        print(f"\n== {name}", flush=True)
        res = run(cfg, fit_df, val_df)
        gain = None if current_score is None else round(res["val_pr_auc"] - current_score, 4)
        kept = keep_if is None or gain >= keep_if
        if kept:
            current, current_score = cfg, res["val_pr_auc"]
        rows.append({"step": name, "change": {k: v for k, v in change.items() if k != "grid"},
                     "gain": gain, "kept": kept, **res})
        print(f"   -> {json.dumps({k: res[k] for k in list(res)[:-1]})}  fark={gain}  "
              f"{'TUTULDU' if kept else 'ALINMADI'}", flush=True)

    with open(os.path.join(REPORTS_DIR, "ablation.json"), "w", encoding="utf-8") as f:
        json.dump({"final_config": current, "steps": rows}, f, indent=2, ensure_ascii=False)

    lines = [
        "# Pipeline Ablasyonu (doğrulama kümesi)",
        "",
        f"Eğitim parçası %85 fit ({fit_df.count():,}) / %15 doğrulama ({val_df.count():,}). "
        "Her adım bir öncekinin kazananına tek değişiklik ekler. Test kümesine dokunulmadı.",
        "",
        "| Adım | Doğr. PR-AUC | Fark | Doğr. ROC-AUC | Fit PR-AUC | F1 (eşik) | regParam | İter. | Özellik | Süre | Karar |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        edge = " ⚠" if r["reg_at_grid_edge"] else ""
        gain = "" if r["gain"] is None else f"{r['gain']:+.4f}"
        lines.append(
            f"| {r['step']} | {r['val_pr_auc']:.4f} | {gain} "
            f"| {r['val_roc_auc']:.4f} | {r['fit_pr_auc']:.4f} | {r['val_f1']:.4f} ({r['threshold']}) "
            f"| {r['reg_param']:g}{edge} | {r['iterations']} | {r['n_features']:,} | {r['seconds']} sn "
            f"| {'tutuldu' if r['kept'] else 'alınmadı'} |"
        )
    lines += ["", "⚠ = en iyi regParam denenen aralığın kenarında.", "",
              "Son yapı: `" + json.dumps({k: v for k, v in current.items() if k != 'grid'}) + "`"]
    with open(os.path.join(REPORTS_DIR, "ablation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    spark.stop()


if __name__ == "__main__":
    main()
