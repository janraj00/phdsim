FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY apps/ ./apps/
COPY tests/ ./tests/

EXPOSE 8768

CMD ["python3", "apps/scout-studio/serve.py", "--host", "0.0.0.0", "--port", "8768"]
