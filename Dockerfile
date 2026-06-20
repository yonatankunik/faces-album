FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Runtime libs: libgomp (onnxruntime), libglib + libgl (opencv-headless).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# insightface depends on full opencv-python (needs X/GUI libs). Force the
# headless build so the container needs no GUI libraries (libxcb, libGL…).
RUN pip install -r requirements.txt \
    && pip uninstall -y opencv-python opencv-python-headless \
    && pip install --no-cache-dir opencv-python-headless

# Pre-bake the buffalo_l model into the image (~280MB) so the first request
# does NOT trigger a download at runtime.
RUN python -c "from insightface.app import FaceAnalysis; \
a=FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider']); \
a.prepare(ctx_id=-1, det_size=(640,640))"

COPY config.py db.py face_engine.py index_photos.py app.py ./
COPY static ./static

EXPOSE 8000
# Single worker: one model in RAM (~1.5GB). Threadpool handles concurrent IO.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
