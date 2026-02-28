FROM python:3.11-slim

WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -U pip && pip install -r requirements.txt

COPY app ./app

EXPOSE 8001
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8001", "--log-level", "info", "--access-log"]
