# Ultra-lightweight Cloud Run Service image for the Google ADK 2.0 Bhakti Agent.
# Contains ZERO local ML model weights (<=512 MiB RAM, scale-to-zero).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

COPY pyproject.toml README.md ./
COPY profile_embed ./profile_embed
COPY bhakti_agent ./bhakti_agent
COPY pipelines ./pipelines

RUN pip install --no-cache-dir .

EXPOSE 8080

# Serves both ADK REST API endpoints and the ADK Web UI on Cloud Run
CMD ["sh", "-c", "adk web --host 0.0.0.0 --port ${PORT:-8080} /app"]
