FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ENGRAM_DB=/data/engram.db

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[server]"

RUN useradd --create-home --uid 10001 engram \
    && mkdir -p /data \
    && chown -R engram:engram /data
USER engram

VOLUME ["/data"]
EXPOSE 8000

CMD ["uvicorn", "--factory", "engram.api:create_app_from_env", "--host", "0.0.0.0", "--port", "8000"]
