"""Canlı akış simülasyonu: stream parçasındaki yorumları Kafka'ya ayarlanabilir hızda gönderir.

Her yorum bir JSON mesajı olur; anahtar (key) comment_id'dir, böylece mesajlar 3 partition'a dağılır.

    {"comment_id": "...", "text": "...", "event_time": "2026-12-07T10:15:02.123Z",
     "source": "dataset", "true_label": 0}

true_label modele verilmez; yalnızca dashboard'da canlı doğruluğu göstermek için taşınır.

Ortam değişkenleri:
    KAFKA_BOOTSTRAP  Kafka sunucuları           (varsayılan: kafka-1:9092,kafka-2:9092,kafka-3:9092)
    TOPIC            hedef topic                (varsayılan: comments.raw)
    STREAM_PATH      stream parçası (Parquet)   (varsayılan: /data/stream)
    RATE             saniyedeki mesaj sayısı    (varsayılan: 3)
    LIMIT            gönderilecek en fazla mesaj, 0 = hepsi (varsayılan: 0)
"""
import json
import os
import random
import signal
import time
from datetime import datetime, timezone

import pyarrow.parquet as pq
from confluent_kafka import Producer

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka-1:9092,kafka-2:9092,kafka-3:9092")
TOPIC = os.getenv("TOPIC", "comments.raw")
STREAM_PATH = os.getenv("STREAM_PATH", "/data/stream")
RATE = float(os.getenv("RATE", "3"))
LIMIT = int(os.getenv("LIMIT", "0"))

running = True


def stop(*_):
    global running
    running = False


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def main():
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    rows = pq.read_table(STREAM_PATH, columns=["id", "comment_text", "is_toxic"]).to_pylist()
    random.Random(42).shuffle(rows)  # platforma rastgele sırayla düşen yorumlar
    if LIMIT > 0:
        rows = rows[:LIMIT]
    print(f"{len(rows):,} yorum -> {TOPIC} @ {RATE} mesaj/sn ({BOOTSTRAP})", flush=True)

    errors = []
    producer = Producer({
        "bootstrap.servers": BOOTSTRAP,
        "acks": "all",                 # mesaj, partition'ın tüm güncel kopyalarına yazılınca onaylanır
        "enable.idempotence": True,    # yeniden denemede aynı mesaj iki kez yazılmaz
        "linger.ms": 5,
    })

    def on_delivery(err, _msg):
        if err is not None:
            errors.append(err)

    interval = 1.0 / RATE
    next_send = time.monotonic()
    sent = 0
    for row in rows:
        if not running:
            break
        message = {
            "comment_id": row["id"],
            "text": row["comment_text"],
            "event_time": now_iso(),
            "source": "dataset",
            "true_label": int(row["is_toxic"]),
        }
        producer.produce(TOPIC, key=row["id"], value=json.dumps(message, ensure_ascii=False), on_delivery=on_delivery)
        producer.poll(0)
        sent += 1
        if sent % 100 == 0:
            print(f"gönderilen: {sent:,}  hata: {len(errors)}", flush=True)

        next_send += interval  # sabit hız: bekleme süresi kaymayı telafi eder
        time.sleep(max(0.0, next_send - time.monotonic()))

    producer.flush(10)
    print(f"bitti: {sent:,} mesaj gönderildi, {len(errors)} hata", flush=True)
    if errors:
        print("ilk hata:", errors[0], flush=True)


if __name__ == "__main__":
    main()
