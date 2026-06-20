<h1 align="center">📸 faces-album</h1>

<p align="center">
  <b>Self-hosted face search for an event photo album.</b><br>
  A guest takes a selfie in the browser and instantly gets every photo they appear in —
  no app, no account, mobile-first.
</p>

<p align="center">
  <a href="#-quick-start-local">Quick start</a> ·
  <a href="#-deploy-to-a-server-https">Deploy</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-configuration">Configuration</a> ·
  <a href="#-translating--rtl-eg-hebrew">Translating / RTL</a>
</p>

---

Point it at a folder of photos (a wedding, a conference, a party, a club night).
It detects every face once, up front. Then each guest opens the link, snaps or
pastes a selfie, and gets back a clean gallery of just the photos they're in —
view in a carousel, pinch-to-zoom, and save the whole set to their phone gallery
in one tap.

### Features
- 🔍 **Selfie → your photos.** ArcFace embeddings + cosine similarity. Works on
  hard poses and profiles.
- 👥 **Group selfies.** If the selfie has several people, it shows the prominent
  faces and lets the guest pick (and switch) which one to search for.
- 🖼️ **Polished gallery.** Uniform grid, full-screen carousel with a film strip,
  swipe, pinch / double-tap zoom, keyboard arrows.
- 💾 **Save to gallery.** Native share sheet on mobile (multi-select), automatic
  ZIP fallback on desktop.
- ⚡ **Fast & cheap.** CPU-only. Server-side thumbnails keep bandwidth low. Runs
  comfortably on a 2 vCPU / 4 GB VPS.
- 🔒 **Private by default.** No accounts. Guests' selfies are never stored
  (`SAVE_SELFIES=0`). Source photos are mounted read-only.
- 🌍 **Easy to rebrand & translate.** Single-file UI; ships in English/LTR, simple
  to switch to Hebrew or any RTL language.

> Everything runs on **your** server, under **your** domain. Photos never leave
> your infrastructure.

---

## 🧰 Requirements
- Python **3.12+** (3.14 works too), **or** Docker.
- ~2 GB RAM for the model. First run downloads the InsightFace `buffalo_l` pack
  (~280 MB).

---

## 🚀 Quick start (local)

```bash
git clone https://github.com/yonatankunik/faces-album.git
cd faces-album

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Put your event photos here:
cp -r /path/to/your/photos/* album/

# 2. Detect & index every face (incremental — re-runnable):
.venv/bin/python index_photos.py

# 3. Run the app:
.venv/bin/python -m uvicorn app:app --port 8000
# open http://127.0.0.1:8000
```

Add more photos later? Drop them into `album/` and run `index_photos.py` again —
already-indexed files are skipped. Restart the app to load the new faces.

### With Docker
```bash
cp -r /path/to/your/photos/* album/
echo "DOMAIN=localhost" > .env
docker compose up -d --build
docker compose run --rm app python index_photos.py   # index inside the container
docker compose restart app
# open http://localhost  (Caddy proxies to the app)
```

---

## 🌐 Deploy to a server (HTTPS)

A full, copy-paste runbook (domain, DNS, Docker, automatic TLS via Caddy) is in
**[DEPLOY.md](DEPLOY.md)**. The short version:

1. Buy a domain, create a small Ubuntu VPS, point an `A` record at it.
2. `rsync` the project + your `album/` to the server.
3. `echo "DOMAIN=photos.example.com" > .env && docker compose up -d --build`.
4. Index (or copy your local `faces.db`), restart, done. Caddy gets a TLS cert
   automatically.

The face database (`data/faces.db`) is **portable**: photos are served by
filename, so you can index on your laptop and just copy `faces.db` + the photos
to the server — no re-indexing needed.

---

## 🧠 How it works

```
Photos ──▶ index_photos.py ──▶ faces.db        (one row per face: embedding + bbox)
                                  │
Guest selfie ──▶ /match-selfie ──▶ detect faces ──▶ cosine vs. all embeddings
                                  │                       │
                                  └─ multiple faces? ─────┘
                                     return crops to pick      ▼
                                                         matches ≥ threshold ──▶ gallery
```

- **`face_engine.py`** — thin wrapper around InsightFace `buffalo_l`
  (RetinaFace detection + ArcFace r100 recognition), CPU via ONNX Runtime.
- **`index_photos.py`** — walks `album/`, stores one 512-d L2-normalized
  embedding per detected face in SQLite. Incremental.
- **`app.py`** — FastAPI server: selfie matching, the photo/thumbnail/zip
  endpoints, and the static UI. CPU work runs in a threadpool.
- **`static/index.html`** — the entire guest UI (no build step).
- **`db.py` / `config.py`** — storage and all tunables.
- **`tune_threshold.py`** — dev tool: builds a montage of top matches by score so
  you can eyeball the right similarity cutoff for your album.

---

## ⚙️ Configuration

Tunables live in **[config.py](config.py)** and can be overridden by environment
variables (used by `docker-compose.yml`):

| Setting | Default | What it does |
|---|---|---|
| `PHOTOS_DIRS` | `./album` | Folder(s) of event photos to index. Env: os-pathsep-separated list. |
| `DATA_DIR` | `./data` | Where `faces.db`, thumbnails and selfies live. |
| `SAVE_SELFIES` | `0` in compose | Persist uploaded selfies (debug only). Keep `0` in production. |
| `FACE_SIMILARITY_THRESHOLD` | `0.40` | Higher = stricter (fewer false matches); lower = more lenient. |
| `MIN_DET_SCORE` | `0.5` | Drop blurry/tiny faces at index time. |
| `SELFIE_MIN_DET_SCORE` / `SELFIE_FACE_AREA_RATIO` | `0.6` / `0.18` | Which faces in a group selfie are offered to the guest. |
| `MAX_UPLOAD_BYTES` | 12 MB | Reject larger selfie uploads. |
| `THUMB_MAX_EDGE` | 400 px | Gallery/film-strip thumbnail size. |

**Tuning the threshold:** run `python tune_threshold.py <a-selfie.jpg>`. It prints
a similarity histogram and writes `data/tuning/montage.jpg` — the top matches
labelled with their scores. Find where the identity visibly changes and set
`FACE_SIMILARITY_THRESHOLD` just below it.

---

## 🌍 Translating / RTL (e.g. Hebrew)

The UI is a single file, **[static/index.html](static/index.html)**, in English /
LTR by default. To localize:

1. **Direction & language:** change the root tag to e.g.
   `<html lang="he" dir="rtl">`. The layout is direction-aware and mirrors
   automatically.
2. **Text:** translate the visible strings — the `<title>`, the `.masthead`
   block (event title, date, subtitle), the finder headings/buttons, the
   `#status` / chooser / gallery messages in the `<script>`, and the loupe
   button labels.
3. **Fonts (optional):** the default Google Fonts (`Playfair Display`, `Inter`)
   cover Latin. For Hebrew, swap the `<link>` for fonts with Hebrew glyphs, e.g.
   `Frank Ruhl Libre` (serif) and `Assistant` (sans), and update `--serif` /
   `--sans` in `:root`.
4. **Carousel arrows:** the `‹` / `›` characters are bidi-mirrored. If you switch
   to RTL and the arrows look inverted, add `direction: ltr;` to the `.lb-nav`
   rule (or simply swap the two glyphs).

Because `static/` is volume-mounted in Docker, UI/translation edits only need a
re-sync — no image rebuild.

---

## 🔐 Privacy & security
- No accounts, no tracking. Guests' selfies are processed in memory and
  discarded (`SAVE_SELFIES=0`).
- Source photos are mounted **read-only**.
- Photos are served by sanitized basename (no path traversal).
- Upload size is capped at the app and at Caddy.

You are responsible for the photos you index and for complying with the privacy
laws that apply to you (e.g. obtaining consent to process attendees' images).

---

## 📦 Tech stack
FastAPI · Uvicorn · InsightFace (ArcFace `buffalo_l`) · ONNX Runtime · OpenCV ·
NumPy · SQLite · Docker · Caddy.

## 📄 License
[MIT](LICENSE). Face models are provided by
[InsightFace](https://github.com/deepinsight/insightface) under their own license
terms — review them before commercial use.
