FROM python:3.11-slim

WORKDIR /app

# Install curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# SQLite fallback DB lives here (overridden by DATABASE_URL for Postgres)
ENV CHECKPOINT_DB=/data/checkpoints.db

EXPOSE 8090

HEALTHCHECK --interval=20s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -sf http://localhost:8090/api/health || exit 1

CMD ["python", "server.py"]
