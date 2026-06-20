"""Central configuration for the event face-tagging system.

Env overrides (used in the container / on the server):
  PHOTOS_DIRS  os.pathsep-separated folders of event photos (e.g. "/photos")
  DATA_DIR     where faces.db, thumbnails and selfies live (e.g. "/app/data")
  SAVE_SELFIES "1" to persist uploaded selfies (debug/tuning), else discarded
"""
import os
from pathlib import Path

# Project root (this file's directory)
ROOT = Path(__file__).resolve().parent

# Folders containing event photos to index. Override with the PHOTOS_DIRS env
# var (os.pathsep-separated) or just drop your photos into ./album. List several
# folders here if your album is split into multiple batches.
_env_photos = os.environ.get("PHOTOS_DIRS")
PHOTOS_DIRS = (
    [Path(p) for p in _env_photos.split(os.pathsep) if p]
    if _env_photos else
    [ROOT / "album"]
)

# Data directory: database + thumbnails + saved selfies
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
DB_PATH = DATA_DIR / "faces.db"
SELFIE_DIR = DATA_DIR / "selfies"
THUMB_DIR = DATA_DIR / "thumbs"

# Persist uploaded selfies? On (1) for local tuning, off in production by default.
SAVE_SELFIES = os.environ.get("SAVE_SELFIES", "1") == "1"

# Reject uploads larger than this (bytes).
MAX_UPLOAD_BYTES = 12 * 1024 * 1024  # 12 MB

# Thumbnail longest edge (px) for the results gallery / film strip.
THUMB_MAX_EDGE = 400

# --- Multi-face selfie chooser ---
# Only offer faces that are confident AND prominent (foreground), so background
# bystanders are ignored.
SELFIE_MIN_DET_SCORE = 0.6          # higher bar than indexing
SELFIE_FACE_AREA_RATIO = 0.18       # keep faces >= this fraction of the largest face's area
SELFIE_MAX_FACES = 6                # cap chooser options

# --- Face recognition tunables ---
# InsightFace model pack (buffalo_l = retinaface det + arcface r100 recognition)
MODEL_NAME = "buffalo_l"
# Detector input size; larger = better on small faces in group shots, slower.
DET_SIZE = (640, 640)

# Drop detections weaker than this at index time (blurry / tiny faces).
MIN_DET_SCORE = 0.5

# Cosine-similarity threshold for declaring "same person".
# Tuned on a real event album: true matches (including hard profiles) scored
# >= ~0.37, while a different person topped out at ~0.31 — a clean separation
# gap, so 0.40 captures hard poses with a safe margin. Raise toward 0.45 if you
# see false positives; lower toward 0.37 if guests report missing photos.
# Use tune_threshold.py to eyeball the right cutoff for your own album.
FACE_SIMILARITY_THRESHOLD = 0.40

# Image file extensions to index.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Embedding dimensionality produced by buffalo_l recognition model.
EMBEDDING_DIM = 512
