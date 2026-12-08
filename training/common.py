"""Eğitim tarafındaki betiklerin ortak parçaları: yollar, etiketler, Spark oturumu, ham veri okuma."""
import os

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

RAW_CSV = "data/raw/train.csv"
SPLITS_DIR = "data/splits"
REPORTS_DIR = "reports"
SEED = 42

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
TARGET = "is_toxic"

# Etiketler önce metin olarak okunur, sonra int'e çevrilir: CSV yanlış ayrıştırılırsa
# (ör. çok satırlı yorumlar) bozulan satırlar null olur ve EDA'daki kalite kontrolünde görünür.
RAW_SCHEMA = StructType(
    [StructField("id", StringType()), StructField("comment_text", StringType())]
    + [StructField(c, StringType()) for c in LABELS]
)


def get_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "2g"))
        .config("spark.sql.shuffle.partitions", "8")  # küçük veri: 200 varsayılan bölüm gereksiz yük
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def read_raw(spark: SparkSession) -> DataFrame:
    """Ham Kaggle CSV'sini okur ve hedef etiketi ekler: 6 etiketten herhangi biri 1 ise is_toxic = 1."""
    df = spark.read.csv(RAW_CSV, schema=RAW_SCHEMA, header=True, multiLine=True, escape='"')
    df = df.select("id", "comment_text", *[F.col(c).cast("int").alias(c) for c in LABELS])
    return df.withColumn(TARGET, F.greatest(*LABELS))
