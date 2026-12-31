FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements-sync.txt ./
RUN python -m pip install --no-cache-dir -r requirements-sync.txt

COPY main.py ./
COPY src/ ./src/

# Only --export needs a writable directory.
RUN mkdir articles && chown 10001:10001 articles
USER 10001:10001

ENTRYPOINT ["python", "main.py"]
