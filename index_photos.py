"""Stage 1 — batch indexing.

Walks every configured photo folder, runs face detection + embedding on each
image, and stores one row per face in SQLite. Incremental: images already in
the DB are skipped, so adding pt2/pt3 later only processes new files.

Run:  python index_photos.py
"""
from __future__ import annotations

import sys
import time

import config
import db
import face_engine


def gather_images() -> list:
    paths = []
    for folder in config.PHOTOS_DIRS:
        if not folder.exists():
            print(f"  ! folder not found, skipping: {folder}")
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS:
                paths.append(p)
    return paths


def main() -> int:
    db.init_db()
    already = db.get_indexed_paths()
    all_images = gather_images()
    todo = [p for p in all_images if str(p) not in already]

    print(f"Found {len(all_images)} images; {len(already)} already indexed; "
          f"{len(todo)} to process.")
    if not todo:
        print("Nothing to do.")
        print("DB stats:", db.stats())
        return 0

    # Report counters
    n_read_fail = 0
    n_no_faces = 0
    n_faces_kept = 0
    n_faces_dropped = 0  # below MIN_DET_SCORE
    t0 = time.time()

    print("Loading InsightFace (first run downloads buffalo_l ~280MB)...")
    face_engine.detect_faces  # noqa: ensure import ok

    for i, path in enumerate(todo, 1):
        img = face_engine.read_image(path)
        if img is None:
            n_read_fail += 1
            print(f"[{i}/{len(todo)}] READ FAIL: {path.name}")
            continue

        faces = face_engine.detect_faces(img)
        records = []
        for f in faces:
            if f.det_score < config.MIN_DET_SCORE:
                n_faces_dropped += 1
                continue
            records.append({
                "path": str(path),
                "filename": path.name,
                "embedding": f.normed_embedding,
                "bbox": tuple(float(v) for v in f.bbox),
                "det_score": float(f.det_score),
            })

        if records:
            db.insert_faces(records)
            n_faces_kept += len(records)
        else:
            n_no_faces += 1

        if i % 25 == 0 or i == len(todo):
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed else 0
            eta = (len(todo) - i) / rate if rate else 0
            print(f"[{i}/{len(todo)}] faces_kept={n_faces_kept} "
                  f"dropped={n_faces_dropped} no_faces={n_no_faces} "
                  f"read_fail={n_read_fail} | {rate:.1f} img/s ETA {eta:.0f}s")

    elapsed = time.time() - t0
    print("\n=== QUALITY REPORT ===")
    print(f"Processed images:       {len(todo)}")
    print(f"  with faces:           {len(todo) - n_no_faces - n_read_fail}")
    print(f"  with NO faces:        {n_no_faces}")
    print(f"  failed to read:       {n_read_fail}")
    print(f"Faces kept (>= {config.MIN_DET_SCORE}):  {n_faces_kept}")
    print(f"Faces dropped (weak):   {n_faces_dropped}")
    print(f"Time:                   {elapsed:.0f}s")
    print("DB stats:", db.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
