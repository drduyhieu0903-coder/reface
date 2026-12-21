# syntax=docker/dockerfile:1
# CPU API image. The React application is built separately by apps/Dockerfile.
# Bookworm glibc 2.36 supports the binary wheels (PyMeshLab needs glibc >=2.35).
# Build directly with --platform linux/amd64; Compose sets this automatically.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libgl1 libglib2.0-0 libgomp1 libegl1 libgles2 libopengl0 \
    libsm6 libice6 libfontconfig1 libfreetype6 libusb-1.0-0 libtbb12 libportaudio2 \
    libcom-err2 libgpg-error0 libidn2-0 libp11-kit0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY api/requirements.txt /tmp/requirements.txt
RUN pip install --only-binary=:all: -r /tmp/requirements.txt

# Models are downloaded and validated once at build time, not on every job.
COPY docker/download_models.py /tmp/download_models.py
RUN python /tmp/download_models.py /opt/models
COPY api/ /app/api/

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data/api /home/app/.cache/colmap \
    && for engine in cpu gpu; do \
         mkdir -p /app/api/engines/$engine/models; \
         ln -sf /opt/models/bisenet_face_parsing.onnx /app/api/engines/$engine/models/bisenet_face_parsing.onnx; \
         ln -sf /opt/models/depth_anything_v2_vits_int8.onnx /app/api/engines/$engine/models/depth_anything_v2_vits_int8.onnx; \
         ln -sf /opt/models/face_landmarker.task /app/api/engines/$engine/face_landmarker.task; \
       done \
    && ln -sf /opt/models/*-vocab_tree_*.bin /home/app/.cache/colmap/ \
    && chown -R app:app /app /home/app/.cache

USER app
ENV API_DATA_DIR=/app/data/api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
