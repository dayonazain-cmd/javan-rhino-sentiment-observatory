FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    PORT=7860

WORKDIR /app

# Instal dependensi Python
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Salin seluruh kode, data, dan aset dashboard
COPY . .

EXPOSE 7860

# Gunakan port dinamis (7860 untuk Hugging Face Spaces, $PORT untuk Render)
CMD ["sh", "-c", "uvicorn web_dashboard.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
