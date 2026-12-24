FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY apps ./apps
COPY src ./src
COPY alembic.ini ./alembic.ini
COPY migrations ./migrations

RUN useradd \
        --create-home \
        --shell /usr/sbin/nologin \
        trustra \
    && mkdir -p /app/artifacts \
    && chown -R trustra:trustra /app

USER trustra

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import json, urllib.request; response = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); raise SystemExit(0 if json.load(response).get('status') == 'ok' else 1)"

CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
