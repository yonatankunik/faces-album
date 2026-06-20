"""Threshold tuning helper.

Given a query selfie, compute cosine similarity to every indexed face and:
  1. print a similarity histogram (per-face),
  2. write a montage of the top-N matched FACE CROPS, each labelled with its
     score, so you can visually find where identity flips → choose a threshold.

Usage:
    python tune_threshold.py <selfie.jpg> [top_n]
Output:
    data/tuning/montage.jpg
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np

import config
import face_engine


def load_faces_full() -> tuple[list[str], list[tuple], np.ndarray]:
    """Return (paths, bboxes, embeddings) for every indexed face."""
    conn = sqlite3.connect(config.DB_PATH)
    rows = conn.execute("SELECT path, bbox, embedding FROM faces").fetchall()
    conn.close()
    paths = [r[0] for r in rows]
    bboxes = [tuple(float(v) for v in r[1].split(",")) for r in rows]
    embs = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
    return paths, bboxes, embs


def query_embedding(selfie_path: str) -> np.ndarray:
    img = face_engine.read_image(selfie_path)
    if img is None:
        sys.exit(f"Could not read {selfie_path}")
    faces = face_engine.detect_faces(img)
    if not faces:
        sys.exit("No face detected in selfie")
    f = max(faces, key=lambda x: x.det_score)
    return np.asarray(f.normed_embedding, dtype=np.float32)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    selfie = sys.argv[1]
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 120

    q = query_embedding(selfie)
    paths, bboxes, embs = load_faces_full()
    sims = embs @ q

    # Histogram
    print("\nPer-face similarity histogram:")
    edges = np.arange(0.2, 1.01, 0.05)
    hist, _ = np.histogram(sims, bins=edges)
    for lo, c in zip(edges[:-1], hist):
        print(f"  {lo:.2f}-{lo+0.05:.2f}: {'#' * min(c, 80)} {c}")

    # Top-N face crops montage
    order = np.argsort(-sims)[:top_n]
    cell = 112
    cols = 10
    rows = (len(order) + cols - 1) // cols
    pad_label = 22
    canvas = np.full(((cell + pad_label) * rows, cell * cols, 3), 30, np.uint8)

    for i, idx in enumerate(order):
        img = cv2.imread(paths[idx])
        if img is None:
            continue
        x1, y1, x2, y2 = (int(v) for v in bboxes[idx])
        pad = int(0.2 * (x2 - x1))
        crop = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (cell, cell))
        r, c = divmod(i, cols)
        y0 = r * (cell + pad_label)
        x0 = c * cell
        canvas[y0:y0 + cell, x0:x0 + cell] = crop
        cv2.putText(canvas, f"{sims[idx]:.3f}", (x0 + 3, y0 + cell + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

    out_dir = config.DATA_DIR / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "montage.jpg"
    cv2.imwrite(str(out), canvas)
    print(f"\nWrote montage of top {len(order)} matches -> {out}")
    print(f"Score range shown: {sims[order[0]]:.3f} .. {sims[order[-1]]:.3f}")


if __name__ == "__main__":
    main()
