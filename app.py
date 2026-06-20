"""Stage 2 — live search API.

Run (local):  uvicorn app:app --reload   → http://127.0.0.1:8000/
Photos are served by basename resolved against config.PHOTOS_DIRS on THIS
machine, so the DB (which only needs filename↔embedding) is portable between
the indexing machine and the server.
"""
from __future__ import annotations

import base64
import os
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask

import config
import db
import face_engine

app = FastAPI(title="Event Face Tagging")

# Loaded once at startup; restart the server after re-indexing.
_filenames: list[str] = []
_embeddings: np.ndarray = np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)
_photo_paths: dict[str, Path] = {}   # basename -> absolute path on this machine


def _load_index() -> None:
    global _filenames, _embeddings, _photo_paths
    _filenames, _embeddings = db.load_all_faces()
    # Build basename -> path map by scanning the photo folders (machine-local).
    _photo_paths = {}
    for folder in config.PHOTOS_DIRS:
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS:
                _photo_paths.setdefault(p.name, p)
    print(f"Loaded {_embeddings.shape[0]} embeddings across "
          f"{len(set(_filenames))} images; {len(_photo_paths)} files on disk.")


@app.on_event("startup")
def _startup() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.THUMB_DIR.mkdir(parents=True, exist_ok=True)
    if config.SAVE_SELFIES:
        config.SELFIE_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db()
    _load_index()


@app.get("/stats")
def stats() -> dict:
    return {**db.stats(), "threshold": config.FACE_SIMILARITY_THRESHOLD}


def _match_embedding(query: np.ndarray) -> dict:
    """Cosine match one query embedding against the index → matches dict."""
    if _embeddings.shape[0] == 0:
        return {"matches": [], "message": "index_empty"}
    q = np.asarray(query, dtype=np.float32)
    n = np.linalg.norm(q)
    if n > 0:
        q = q / n                                  # normalize (client-sent embeddings)
    sims = _embeddings @ q                          # cosine == dot (L2-normed)

    best: dict[str, float] = {}
    for fname, s in zip(_filenames, sims):
        if s > best.get(fname, -1.0):
            best[fname] = float(s)

    matches = [
        {"filename": f, "score": round(s, 4), "url": f"/photos/{f}"}
        for f, s in best.items() if s >= config.FACE_SIMILARITY_THRESHOLD
    ]
    matches.sort(key=lambda m: m["score"], reverse=True)
    return {"matches": matches, "count": len(matches),
            "threshold": config.FACE_SIMILARITY_THRESHOLD}


def _crop_dataurl(img: np.ndarray, bbox) -> str:
    """Crop a detected face (padded) and return a small base64 JPEG data URL."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    pad = int(0.25 * max(x2 - x1, y2 - y1))
    crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    if crop.size == 0:
        crop = img
    crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _bbox_area(f) -> float:
    x1, y1, x2, y2 = f.bbox
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


def _process_selfie(data: bytes) -> dict:
    """Decode + detect. Keep only prominent foreground faces. One → match,
    multiple → return options to pick."""
    img = face_engine.decode_image_bytes(data)
    if img is None:
        return {"error": "decode"}
    faces = [f for f in face_engine.detect_faces(img)
             if f.det_score >= config.SELFIE_MIN_DET_SCORE]
    if not faces:
        return {"matches": [], "message": "no_face_in_selfie"}

    # Drop background bystanders: keep faces large relative to the biggest one.
    max_area = max(_bbox_area(f) for f in faces)
    faces = [f for f in faces
             if max_area > 0 and _bbox_area(f) >= config.SELFIE_FACE_AREA_RATIO * max_area]
    faces.sort(key=_bbox_area, reverse=True)          # largest (closest) first
    faces = faces[:config.SELFIE_MAX_FACES]

    if len(faces) == 1:
        return _match_embedding(faces[0].normed_embedding)

    options = [
        {"crop": _crop_dataurl(img, f.bbox),
         "embedding": [round(float(x), 6) for x in f.normed_embedding]}
        for f in faces
    ]
    return {"multi": True, "faces": options}


@app.post("/match-selfie")
async def match_selfie(file: UploadFile = File(...)) -> JSONResponse:
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty upload")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large")

    if config.SAVE_SELFIES:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        ext = (file.filename or "selfie.jpg").rsplit(".", 1)[-1].lower()
        if ext not in ("jpg", "jpeg", "png"):
            ext = "jpg"
        (config.SELFIE_DIR / f"{ts}.{ext}").write_bytes(data)

    result = await run_in_threadpool(_process_selfie, data)
    if result.get("error") == "decode":
        raise HTTPException(400, "Could not decode image")
    return JSONResponse(result)


class EmbeddingRequest(BaseModel):
    embedding: list[float]


@app.post("/match-embedding")
async def match_embedding(req: EmbeddingRequest) -> JSONResponse:
    if len(req.embedding) != config.EMBEDDING_DIM:
        raise HTTPException(400, "Bad embedding length")
    result = await run_in_threadpool(_match_embedding,
                                     np.asarray(req.embedding, dtype=np.float32))
    return JSONResponse(result)


def _resolve(filename: str) -> Path:
    path = _photo_paths.get(os.path.basename(filename))
    if path is None or not path.exists():
        raise HTTPException(404, "Photo not found")
    return path


@app.get("/photos/{filename}")
def serve_photo(filename: str) -> FileResponse:
    return FileResponse(_resolve(filename))


@app.get("/download/{filename}")
def download_photo(filename: str) -> FileResponse:
    return FileResponse(_resolve(filename), filename=os.path.basename(filename))


@app.get("/download-zip")
def download_zip(files: str = Query(...)) -> FileResponse:
    """Bundle the requested photos into one ZIP (stored, no recompression).

    Used as a fallback when the browser can't share files natively, or when the
    selection is large. JPEGs are already compressed, so ZIP_STORED keeps it fast.
    """
    names = [os.path.basename(f) for f in files.split(",") if f][:2000]
    items = [(n, _photo_paths[n]) for n in dict.fromkeys(names) if n in _photo_paths]
    if not items:
        raise HTTPException(404, "No photos found")
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False, dir=config.DATA_DIR)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for name, path in items:
                z.write(path, name)
    finally:
        tmp.close()
    return FileResponse(
        tmp.name, filename="photos.zip", media_type="application/zip",
        background=BackgroundTask(os.remove, tmp.name),
    )


@app.get("/thumb/{filename}")
def serve_thumb(filename: str) -> FileResponse:
    base = os.path.basename(filename)
    src = _resolve(base)
    tpath = config.THUMB_DIR / base
    if not tpath.exists() or tpath.stat().st_mtime < src.stat().st_mtime:
        img = cv2.imread(str(src))
        if img is None:
            raise HTTPException(404, "Photo not found")
        h, w = img.shape[:2]
        scale = config.THUMB_MAX_EDGE / max(h, w)
        if scale < 1:
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(tpath), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return FileResponse(tpath)


# Static UI at "/" (mounted last so it doesn't shadow API routes).
app.mount("/", StaticFiles(directory=str(config.ROOT / "static"), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
