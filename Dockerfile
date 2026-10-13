FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    MULTIMODEL_PROJECT_ROOT=/app \
    SERVER_SECRET_KEY=multimodel-dev-secret \
    SOCKETIO_CORS_ORIGINS=* \
    SESSION_COOKIE_SECURE=0 \
    SECURITY_HEADERS_ENABLED=1 \
    REGION_MAPPER_REQUEST=fast_l2cs \
    BACKEND_DEVICE_ENABLED=0

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r /app/requirements.txt

COPY . /app
RUN mkdir -p /app/data/logs /app/data/calibrations

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).read()"

CMD ["sh", "-c", "gunicorn --worker-class gthread --workers 1 --threads ${GUNICORN_THREADS:-8} --bind 0.0.0.0:${PORT:-8000} --chdir code/app_with_analysis app:app --timeout ${GUNICORN_TIMEOUT:-300} --access-logfile - --error-logfile -"]
