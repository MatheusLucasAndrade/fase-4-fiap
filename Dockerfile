FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MODEL_DIR=/app/models

WORKDIR /app

RUN pip install --no-cache-dir poetry

COPY pyproject.toml poetry.lock ./

RUN poetry config virtualenvs.create false \
    && poetry install \
        --no-interaction \
        --no-ansi \
        --only main \
        --extras ml \
        --no-root

COPY src ./src
COPY main.py ./main.py

EXPOSE 8000

CMD ["python", "main.py"]