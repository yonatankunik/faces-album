"""Thin wrapper around InsightFace.

The model is loaded lazily once per process (singleton). The first call ever
downloads the buffalo_l model pack (~280MB) from GitHub releases.
"""
from __future__ import annotations

import numpy as np

import config

_app = None  # type: ignore  # cached FaceAnalysis instance


def _get_app():
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name=config.MODEL_NAME,
            providers=["CPUExecutionProvider"],
        )
        # ctx_id < 0 => CPU
        app.prepare(ctx_id=-1, det_size=config.DET_SIZE)
        _app = app
    return _app


def detect_faces(img_bgr: np.ndarray) -> list:
    """Return InsightFace Face objects (each has .normed_embedding, .bbox, .det_score)."""
    return _get_app().get(img_bgr)


def read_image(path) -> np.ndarray | None:
    """Read an image file into a BGR numpy array, or None on failure."""
    import cv2

    img = cv2.imread(str(path))
    return img


def decode_image_bytes(data: bytes) -> np.ndarray | None:
    """Decode raw image bytes (e.g. an uploaded selfie) into a BGR array."""
    import cv2

    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)
