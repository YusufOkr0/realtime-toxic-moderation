"""Canlı yayın arayüzünün backend'i (FastAPI).

Tarayıcı Kafka'ya doğrudan bağlanamadığı için arada bu servis durur:
  - comments.raw        -> yeni yorumu WebSocket ile tüm izleyicilere iletir (sohbette görünür)
  - comments.moderation -> Spark'ın kararını iletir; toksik bulunan mesaj sohbetten silinir
  - POST /api/comments  -> izleyicinin yazdığı mesajı comments.raw'a gönderir (Spark aynı yoldan değerlendirir)

    uvicorn app:app --host 0.0.0.0 --port 8000   ->  http://localhost:8080
"""
import asyncio
import json
import os
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from confluent_kafka import Consumer, Producer
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka-1:9092,kafka-2:9092,kafka-3:9092")
RAW_TOPIC = os.getenv("RAW_TOPIC", "comments.raw")
MODERATION_TOPIC = os.getenv("MODERATION_TOPIC", "comments.moderation")
CHAT_MAX_CHARS = 220  # sohbette gösterilecek en fazla karakter (Spark yorumun tamamını değerlendirir)

clients: set[WebSocket] = set()
producer = Producer({"bootstrap.servers": BOOTSTRAP, "acks": "all", "enable.idempotence": True})


def chat_text(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= CHAT_MAX_CHARS else text[:CHAT_MAX_CHARS].rstrip() + "…"


async def broadcast(event: dict):
    message = json.dumps(event, ensure_ascii=False)
    for ws in list(clients):
        try:
            await ws.send_text(message)
        except Exception:
            clients.discard(ws)


def consume(loop: asyncio.AbstractEventLoop, stop: threading.Event):
    """Kafka'yı dinler ve gelen her olayı WebSocket yayınına aktarır (ayrı bir thread'de çalışır).

    Offset kaydedilmez: arayüz her açılışta yalnızca o andan sonraki yorumları gösterir.
    """
    consumer = Consumer({
        "bootstrap.servers": BOOTSTRAP,
        "group.id": "live-ui",
        "auto.offset.reset": "latest",
        "enable.auto.commit": False,
    })
    consumer.subscribe([RAW_TOPIC, MODERATION_TOPIC])
    while not stop.is_set():
        msg = consumer.poll(0.5)
        if msg is None or msg.error():
            continue
        try:
            data = json.loads(msg.value())
        except ValueError:
            continue
        if msg.topic() == RAW_TOPIC:
            event = {
                "type": "comment",
                "comment_id": data.get("comment_id"),
                "text": chat_text(data.get("text") or ""),
                "source": data.get("source", "dataset"),
                "author": data.get("author"),
            }
        else:
            event = {
                "type": "moderation",
                "comment_id": data.get("comment_id"),
                "prediction": data.get("prediction"),
                "probability": data.get("probability"),
            }
        asyncio.run_coroutine_threadsafe(broadcast(event), loop)
    consumer.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    stop = threading.Event()
    thread = threading.Thread(target=consume, args=(asyncio.get_running_loop(), stop), daemon=True)
    thread.start()
    yield
    stop.set()
    thread.join(timeout=5)
    producer.flush(5)


app = FastAPI(title="Canlı yayın - moderasyon arayüzü", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/media", StaticFiles(directory="media", check_dir=False), name="media")  # isteğe bağlı stream.mp4


@app.get("/")
def index():
    return FileResponse("static/index.html")


class NewComment(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    author: str = Field(default="Misafir", min_length=1, max_length=24)


@app.post("/api/comments")
def post_comment(comment: NewComment):
    """İzleyicinin mesajı, veri setindeki yorumlarla aynı formatta comments.raw'a gider."""
    comment_id = f"user-{uuid.uuid4().hex[:12]}"
    message = {
        "comment_id": comment_id,
        "text": comment.text.strip(),
        "event_time": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "source": "user",
        "author": comment.author.strip(),
        "true_label": None,
    }
    producer.produce(RAW_TOPIC, key=comment_id, value=json.dumps(message, ensure_ascii=False))
    if producer.flush(5) > 0:
        raise HTTPException(status_code=503, detail="Mesaj Kafka'ya gönderilemedi")
    return {"comment_id": comment_id}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    await broadcast({"type": "viewers", "count": len(clients)})
    try:
        while True:
            await ws.receive_text()  # istemciden mesaj beklenmez; bağlantı açık kaldıkça bekler
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)
        await broadcast({"type": "viewers", "count": len(clients)})
