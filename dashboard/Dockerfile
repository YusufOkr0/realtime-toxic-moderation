FROM python:3.12-slim

RUN pip install --no-cache-dir "streamlit==1.*" "pandas==2.*" "psycopg[binary]==3.*"

WORKDIR /app
COPY app.py .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
