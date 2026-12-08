# Eğitim ve canlı akış için ORTAK Spark imajı.
# Model aynı Spark sürümüyle kaydedilip aynı sürümle yüklenir.
FROM apache/spark:4.3.0-scala2.13-java21-python3-ubuntu

USER root

# Temel imajda Python 3.10 var; paket sürümleri buna uygun seçildi.
RUN pip3 install --no-cache-dir \
        numpy==2.2.* \
        pandas==2.3.* \
        pyarrow==22.* \
        matplotlib==3.10.* \
 && ln -sf /usr/bin/python3 /usr/bin/python \
 && ln -s /opt/spark/python/lib/py4j-*-src.zip /opt/spark/python/lib/py4j-src.zip

ENV PYTHONPATH=/app:/opt/spark/python:/opt/spark/python/lib/py4j-src.zip \
    PYSPARK_PYTHON=python3 \
    PYTHONUNBUFFERED=1 \
    TZ=UTC \
    PATH="/opt/spark/bin:${PATH}"

# Canlı akış için bağlayıcılar: Kafka kaynağı/hedefi ve PostgreSQL JDBC sürücüsü.
# İmaj kurulurken bir kez indirilir (/opt/ivy); container her açılışta internetten indirmez.
ENV SPARK_PACKAGES="org.apache.spark:spark-sql-kafka-0-10_2.13:4.3.0,org.postgresql:postgresql:42.7.4" \
    SPARK_IVY_DIR=/opt/ivy
RUN printf 'from pyspark.sql import SparkSession\nSparkSession.builder.getOrCreate().stop()\n' > /tmp/warm.py \
 && spark-submit --conf spark.jars.ivy=$SPARK_IVY_DIR --packages "$SPARK_PACKAGES" /tmp/warm.py \
 && ls $SPARK_IVY_DIR/jars

WORKDIR /app
