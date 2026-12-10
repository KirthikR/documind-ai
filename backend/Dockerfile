FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/app/data-cloudflare \
    TIKTOKEN_CACHE_DIR=/app/.tiktoken

WORKDIR /app

# Install dependencies first for layer caching.
COPY pyproject.toml ./
COPY app/__init__.py app/__init__.py
RUN pip install .
# Pre-fetch the tokenizer encoding so the container never downloads it at runtime.
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY app ./app
RUN pip install --no-deps . \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data /app/data-cloudflare \
    && chown -R appuser:appuser /app/data /app/data-cloudflare

USER appuser
EXPOSE 8000

CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
