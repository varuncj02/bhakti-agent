# Ultra-lightweight Cloud Run Service image for the Google ADK 2.0 Bhakti Agent.
# Installs dependencies in a cached layer before copying source code (<=512 MiB RAM, scale-to-zero).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

COPY pyproject.toml README.md ./
RUN mkdir -p profile_embed bhakti_agent bhakti_eval pipelines && \
    touch profile_embed/__init__.py bhakti_agent/__init__.py bhakti_eval/__init__.py pipelines/__init__.py && \
    pip install --no-cache-dir .

COPY profile_embed ./profile_embed
COPY bhakti_agent ./bhakti_agent
COPY pipelines ./pipelines
RUN pip install --no-cache-dir --no-deps . && rm -rf /app/bhakti_eval

EXPOSE 8080

CMD ["sh", "-c", "adk web --host 0.0.0.0 --port ${PORT:-8080} /app"]
