# API server image. Put pretrained model in saved_models/latest/ (hydra.pt + tokenizer), then build.
# Run: docker compose up api   or   docker run -p 8050:8050 hydra-backend
# GET /models returns [latest, previous]; POST /detect with model_name latest|previous.
# For training with NVIDIA GPU use host or: docker compose run --rm train (see Dockerfile.train).

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config/    config/
COPY model/     model/
COPY data/      data/
COPY training/  training/
COPY inference/ inference/
COPY approach3/ approach3/
COPY api/       api/
COPY dashboard/ dashboard/

# Mount or copy saved_models at runtime (docker-compose mounts ./saved_models)
RUN mkdir -p /app/saved_models /app/uploads /app/downloaded_models /app/datasets

ENV BACKEND_ONLY=1
ENV HOST=0.0.0.0
ENV PORT=8050

EXPOSE 8050

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8050/health')" || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8050"]
