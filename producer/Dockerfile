FROM python:3.12-slim

RUN pip install --no-cache-dir confluent-kafka==2.* pyarrow==22.*

WORKDIR /app
COPY producer.py .

ENV PYTHONUNBUFFERED=1
CMD ["python", "producer.py"]
