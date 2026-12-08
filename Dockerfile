FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
COPY apps/ ./apps/
COPY tests/ ./tests/

EXPOSE 8770 8771 8772

CMD ["python3", "apps/scout-live/serve.py", "--host", "0.0.0.0", "--port", "8770"]
