FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY static/ ./static/
COPY scripts/ ./scripts/
COPY run.py ./run.py

ENV APP_HOST=0.0.0.0
ENV APP_PORT=8000
ENV DATA_DIR=/app/data

EXPOSE 8000

CMD ["python", "run.py"]
