"""SQLite storage for face embeddings.

One row per detected face. Embeddings are stored as raw float32 bytes
(EMBEDDING_DIM * 4 bytes) for compact, fast bulk loading into a numpy matrix.
"""
import sqlite3
from pathlib import Path

import numpy as np

import config


def connect() -> sqlite3.Connection:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS faces (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                path          TEXT NOT NULL,   -- absolute path on disk
                filename      TEXT NOT NULL,   -- basename, used for serving
                embedding     BLOB NOT NULL,   -- float32 * EMBEDDING_DIM
                bbox          TEXT NOT NULL,   -- "x1,y1,x2,y2"
                det_score     REAL NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_path ON faces(path)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_filename ON faces(filename)")
        conn.commit()


def get_indexed_paths() -> set[str]:
    """Absolute paths already present in the DB (for incremental indexing)."""
    with connect() as conn:
        rows = conn.execute("SELECT DISTINCT path FROM faces").fetchall()
    return {r["path"] for r in rows}


def insert_faces(records: list[dict]) -> None:
    """records: list of {path, filename, embedding(np.ndarray), bbox(tuple), det_score}"""
    with connect() as conn:
        conn.executemany(
            "INSERT INTO faces (path, filename, embedding, bbox, det_score) "
            "VALUES (:path, :filename, :embedding, :bbox, :det_score)",
            [
                {
                    "path": r["path"],
                    "filename": r["filename"],
                    "embedding": np.asarray(r["embedding"], dtype=np.float32).tobytes(),
                    "bbox": ",".join(f"{v:.1f}" for v in r["bbox"]),
                    "det_score": float(r["det_score"]),
                }
                for r in records
            ],
        )
        conn.commit()


def load_all_faces() -> tuple[list[str], np.ndarray]:
    """Load every face for matching.

    Returns (filenames, embeddings) where embeddings is an (N, EMBEDDING_DIM)
    float32 matrix aligned with filenames.
    """
    with connect() as conn:
        rows = conn.execute("SELECT filename, embedding FROM faces").fetchall()
    if not rows:
        return [], np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)
    filenames = [r["filename"] for r in rows]
    embeddings = np.stack(
        [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
    )
    return filenames, embeddings


def resolve_path(filename: str) -> Path | None:
    """Map a served basename back to its absolute path on disk."""
    with connect() as conn:
        row = conn.execute(
            "SELECT path FROM faces WHERE filename = ? LIMIT 1", (filename,)
        ).fetchone()
    return Path(row["path"]) if row else None


def stats() -> dict:
    with connect() as conn:
        faces = conn.execute("SELECT COUNT(*) c FROM faces").fetchone()["c"]
        images = conn.execute(
            "SELECT COUNT(DISTINCT path) c FROM faces"
        ).fetchone()["c"]
    return {"faces": faces, "images_with_faces": images}
