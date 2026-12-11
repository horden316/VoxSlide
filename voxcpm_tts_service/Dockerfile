FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/huggingface \
    XDG_CACHE_HOME=/models/cache

# libsndfile1 backs soundfile's MP3 writer; ffmpeg provides the libav* shared
# libraries that torchcodec (a voxcpm dependency) dlopens at import time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 ffmpeg curl git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# torch's CUDA wheels are several GB. docker-compose.yml feeds this from
# VOXCPM_PIP_INDEX_URL so a host with a slow route to files.pythonhosted.org can
# point at a mirror without editing this file. Changing the value changes this
# layer's cache key, so it re-runs the whole install.
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN pip install --no-cache-dir -i ${PIP_INDEX_URL} -r requirements.txt

COPY server.py .
EXPOSE 7864

# The 2B VoxCPM2 checkpoint needs ~8GB VRAM per worker, so keep workers at 1
# unless the GPU has real room to spare.
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port 7864 --workers ${VOXCPM_TTS_WORKERS:-1}"]
