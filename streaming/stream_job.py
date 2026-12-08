"""Spark Structured Streaming: Kafka'dan yorumları okur, MLlib modeliyle canlı tahmin üretir.

    comments.raw (Kafka) -> JSON ayrıştırma -> PipelineModel.transform -> foreachBatch
                                                                         ├─> PostgreSQL: predictions
                                                                         └─> Kafka: comments.moderation

Model, eğitimde kaydedilen PipelineModel'in aynısıdır: temizlik ve TF-IDF dahil tüm ön işleme
modelin içindedir, burada tekrar yazılmaz.
Spark UI: http://localhost:4040 (Structured Streaming sekmesi: input rate, processing time)
"""
import os

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType, TimestampType

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka-1:9092,kafka-2:9092,kafka-3:9092")
SOURCE_TOPIC = os.getenv("SOURCE_TOPIC", "comments.raw")
MODERATION_TOPIC = os.getenv("MODERATION_TOPIC", "comments.moderation")
MODEL_DIR = os.getenv("MODEL_DIR", "models/toxic_pipeline")
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "/checkpoints/stream_job")
TRIGGER_SECONDS = int(os.getenv("TRIGGER_SECONDS", "1"))
MAX_OFFSETS_PER_TRIGGER = int(os.getenv("MAX_OFFSETS_PER_TRIGGER", "500"))

PG_URL = f"jdbc:postgresql://{os.getenv('PG_HOST', 'postgres')}:5432/{os.getenv('PG_DB', 'toxic')}"
PG_PROPS = {
    "user": os.getenv("PG_USER", "toxic"),
    "password": os.getenv("PG_PASSWORD", "toxic"),
    "driver": "org.postgresql.Driver",
}

# Producer'ın (ve canlı yayın arayüzünün) gönderdiği JSON mesajının şeması
MESSAGE_SCHEMA = StructType([
    StructField("comment_id", StringType()),
    StructField("text", StringType()),
    StructField("event_time", TimestampType()),
    StructField("source", StringType()),
    StructField("true_label", IntegerType()),
])


def build_spark() -> SparkSession:
    spark = (
        SparkSession.builder.appName("toxic-stream")
        .master(os.getenv("SPARK_MASTER", "local[2]"))
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.jars.packages", os.environ["SPARK_PACKAGES"])
        .config("spark.jars.ivy", os.getenv("SPARK_IVY_DIR", "/opt/ivy"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "3")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def main():
    spark = build_spark()
    model = PipelineModel.load(MODEL_DIR)
    print(f"model yüklendi: {MODEL_DIR}", flush=True)

    comments = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", SOURCE_TOPIC)
        .option("startingOffsets", "earliest")          # ilk açılışta topic'teki her şey; sonra checkpoint'ten devam
        .option("maxOffsetsPerTrigger", MAX_OFFSETS_PER_TRIGGER)
        .load()
        .select(F.from_json(F.col("value").cast("string"), MESSAGE_SCHEMA).alias("m"))
        .select("m.*")
        .where(F.col("comment_id").isNotNull() & F.col("text").isNotNull())  # bozuk mesajları atla
        .withColumnRenamed("text", "comment_text")       # modelin beklediği girdi sütunu
    )

    def process_batch(batch: DataFrame, batch_id: int):
        preds = (
            model.transform(batch)
            .select(
                "comment_id",
                F.coalesce("source", F.lit("dataset")).alias("source"),
                "event_time",
                F.current_timestamp().alias("processed_at"),
                F.substring("comment_text", 1, 280).alias("text_preview"),
                vector_to_array("probability")[1].alias("probability"),
                F.col("prediction").cast("int").alias("prediction"),
                "true_label",
                F.lit(batch_id).cast("long").alias("batch_id"),
            )
            .persist()
        )
        n = preds.count()
        if n == 0:
            preds.unpersist()
            return

        # 1) Sonuç kaydı: dashboard bu tablodan okur
        preds.write.jdbc(PG_URL, "predictions", mode="append", properties=PG_PROPS)

        # 2) Moderasyon kararları: canlı yayın arayüzü bu topic'i dinleyip toksik mesajı siler
        (
            preds.select(
                F.col("comment_id").alias("key"),
                F.to_json(F.struct("comment_id", "prediction", "probability", "processed_at")).alias("value"),
            )
            .write.format("kafka")
            .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
            .option("topic", MODERATION_TOPIC)
            .save()
        )

        toxic = preds.where("prediction = 1").count()
        print(f"\n--- Batch {batch_id}: {n} yorum, {toxic} toksik ---", flush=True)
        preds.select(
            F.substring(F.regexp_replace("text_preview", r"\s+", " "), 1, 60).alias("comment"),
            F.round("probability", 3).alias("probability"), "prediction", "true_label",
        ).show(5, truncate=False)
        preds.unpersist()

    query = (
        comments.writeStream.queryName("toxic_moderation")
        .foreachBatch(process_batch)
        .option("checkpointLocation", CHECKPOINT_DIR)
        .trigger(processingTime=f"{TRIGGER_SECONDS} seconds")
        .start()
    )
    print(f"akış başladı: {SOURCE_TOPIC} -> predictions + {MODERATION_TOPIC} (trigger {TRIGGER_SECONDS} sn)", flush=True)
    query.awaitTermination()


if __name__ == "__main__":
    main()
