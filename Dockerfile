# Stage 1: download the models and build the search index
FROM python:3.12-slim AS build
WORKDIR /app
COPY requirements.txt requirements-models.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-models.txt
COPY app/__init__.py app/config.py app/
COPY scripts scripts
RUN python -m scripts.download_models
COPY app app
COPY data data
RUN python -m app.ingest

# Stage 2: only what the running app needs
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY data/docs data/docs
COPY evals evals
COPY --from=build /app/models models
COPY --from=build /app/data/index data/index
RUN useradd --system --no-create-home rag
USER rag
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD ["python", "-c", "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 8000)}/healthz')"]
# Hosts such as Render set PORT
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
