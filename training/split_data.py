"""Veri setini üçe böler (Spark): eğitim %70, test (hold-out) %15, canlı akış %15.

Bölme sınıf oranını korur (stratified): her sınıf kendi içinde, id'nin sabit seed'li hash'ine
göre sıralanır ve sıradaki yüzdelik konumuna göre bir parçaya atanır. Aynı girdiyle her
çalıştırmada aynı sonuç çıkar. Metne dokunulmaz; temizlik MLlib Pipeline'ın içinde yapılır.

Çıktılar: data/splits/{train,test,stream}/ (Parquet) ve reports/splits.md

    docker compose run --rm trainer python training/split_data.py
"""
import os

from pyspark.sql import Window
from pyspark.sql import functions as F

from training.common import REPORTS_DIR, SEED, SPLITS_DIR, TARGET, get_spark, read_raw

SPLITS = [("train", 0.70), ("test", 0.15), ("stream", 0.15)]


def main():
    spark = get_spark("toxic-split")
    df = read_raw(spark)

    rank = F.percent_rank().over(Window.partitionBy(TARGET).orderBy(F.xxhash64("id", F.lit(SEED))))
    split_col, upper = None, 0.0
    for name, share in SPLITS[:-1]:
        upper += share
        cond = F.col("_rank") < upper
        split_col = F.when(cond, name) if split_col is None else split_col.when(cond, name)
    split_col = split_col.otherwise(SPLITS[-1][0])

    df = df.withColumn("_rank", rank).withColumn("split", split_col).drop("_rank").cache()

    rows = []
    for name, _ in SPLITS:
        part = df.filter(F.col("split") == name).drop("split")
        part.coalesce(1).write.mode("overwrite").parquet(os.path.join(SPLITS_DIR, name))
        stats = part.agg(F.count("*").alias("n"), F.sum(TARGET).alias("pos")).first()
        rows.append((name, stats["n"], stats["pos"]))

    total = sum(n for _, n, _ in rows)
    distinct_ids = df.select("id").distinct().count()
    assert distinct_ids == total, "bir yorum birden fazla parçaya düşmüş"

    lines = [
        "# Veri Bölme",
        "",
        f"Kaynak: `data/raw/train.csv` ({total:,} yorum). Sınıf oranı korunarak bölündü (seed = {SEED}).",
        "",
        "| Parça | Kullanım | Yorum | Oran | Toksik | Toksik oranı |",
        "|---|---|---|---|---|---|",
    ]
    usage = {"train": "Model eğitimi (+ eşik seçimi için doğrulama)", "test": "Hold-out değerlendirme",
             "stream": "Kafka ile canlı akış"}
    for name, n, pos in rows:
        lines.append(f"| {name} | {usage[name]} | {n:,} | %{n / total * 100:.1f} | {pos:,} | %{pos / n * 100:.2f} |")
    lines += ["", f"Parçalar arasında ortak yorum yok ({distinct_ids:,} farklı id = {total:,} satır)."]
    report = "\n".join(lines) + "\n"

    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, "splits.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    spark.stop()


if __name__ == "__main__":
    main()
