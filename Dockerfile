FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    PORT=10000

WORKDIR /app

# Instal dependensi Python
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Salin seluruh kode, data, dan aset dashboard
COPY . .

# Latih & bangun models/final_classical.joblib di dalam image jika belum tersedia
RUN mkdir -p models && \
    if [ ! -f models/final_classical.joblib ]; then python3 scripts/09_train_final_model.py; fi

EXPOSE 10000

CMD ["sh", "-c", "uvicorn web_dashboard.api:app --host 0.0.0.0 --port ${PORT:-10000}"]
