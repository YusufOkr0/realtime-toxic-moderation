FROM python:3.12-slim

RUN pip install --no-cache-dir "fastapi==0.*" "uvicorn[standard]==0.*" "confluent-kafka==2.*"

WORKDIR /app
COPY app.py .
COPY static ./static

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
