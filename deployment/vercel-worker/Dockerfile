# Build from repository root:
#   docker build --platform linux/amd64 -f deployment/vercel-worker/Dockerfile -t trustra-worker:staging .
FROM --platform=linux/amd64 python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_ARTIFACT_PATH=/app/artifacts/trustra_model.joblib

WORKDIR /app

COPY deployment/vercel-worker/requirements.worker.txt /app/requirements.worker.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r /app/requirements.worker.txt

COPY src /app/src
COPY alembic.ini /app/alembic.ini
COPY migrations /app/migrations
COPY artifacts/trustra_model.joblib /app/artifacts/trustra_model.joblib

# Verify active model SHA-256 and non-root execution
RUN python -c "import hashlib; h=hashlib.sha256(open('/app/artifacts/trustra_model.joblib','rb').read()).hexdigest(); assert h=='ebe4cbfad298adf30245e8e230605fac24436549a2c15f95883e833a8b7a0546', h" \
    && useradd --create-home --shell /usr/sbin/nologin trustra \
    && chown -R trustra:trustra /app

USER trustra

STOPSIGNAL SIGTERM

CMD ["python", "-m", "src.worker.analysis_worker"]
