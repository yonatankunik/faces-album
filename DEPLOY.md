# Deploy — any small VPS + Caddy (automatic HTTPS)

What you do by hand: buy a domain, spin up a server, point DNS, copy files, run.
Everything else (Docker, the model, TLS certificates) is automatic.

> `faces.db` is **portable** — photos are served by *filename* resolved against
> the photos folder on the server, not by absolute path. So you can index on your
> laptop and just copy `faces.db` + the photos to the server. No re-indexing
> required (though you can also index on the server, see step 6).

A 2 vCPU / 4 GB box (e.g. Hetzner CX22, DigitalOcean, Linode, Scaleway, etc.) is
plenty for one event album.

---

## 1. Buy a domain (~$10/year)
Any registrar (Cloudflare Registrar at cost, Porkbun, Namecheap…). The examples
below use `photos.example.com` (a subdomain), but an apex domain works too.

## 2. Create a server
- Image: **Ubuntu 24.04**
- Size: **2 vCPU / 4 GB / ~40 GB disk**
- Add your SSH public key (`cat ~/.ssh/id_ed25519.pub`)
- Note the server's public IP (e.g. `203.0.113.10`).

## 3. Point DNS to the server
Add an **A record** at your registrar:
```
Type=A   Name=photos   Value=<SERVER_IP>   TTL=Auto   (DNS only — no proxy)
```
> On Cloudflare, turn the proxy **off** (grey cloud), otherwise Caddy's TLS
> challenge fails.

## 4. Install Docker on the server
```bash
ssh root@<SERVER_IP>
curl -fsSL https://get.docker.com | sh
# if a firewall (ufw) is active:
ufw allow 22 && ufw allow 80 && ufw allow 443 && ufw --force enable
```

## 5. Copy the project to the server
From your local machine, inside the project folder:
```bash
# App code (without data / album / .venv — see .dockerignore)
rsync -av --exclude .venv --exclude data --exclude album \
  ./ root@<SERVER_IP>:/opt/faces-album/

# The event photos → ./album on the server
rsync -av album/ root@<SERVER_IP>:/opt/faces-album/album/

# (optional) the pre-built face DB, if you indexed locally
rsync -av data/faces.db root@<SERVER_IP>:/opt/faces-album/data/faces.db
```

## 6. Configure the domain and start
On the server:
```bash
cd /opt/faces-album
echo "DOMAIN=photos.example.com" > .env
docker compose up -d --build
```
- First build downloads the model (~280 MB) and installs deps — a few minutes.
- Caddy issues a TLS certificate automatically once DNS resolves correctly.

If you did **not** copy a pre-built `faces.db`, index on the server now:
```bash
docker compose run --rm app python index_photos.py
docker compose restart app          # reload the index into memory
```

## 7. Test
Open `https://photos.example.com` on your phone. Take a selfie → results →
carousel → save.
```bash
docker compose logs -f app    # app logs
docker compose logs -f caddy  # check here if TLS doesn't come up
```

---

## Maintenance
```bash
docker compose restart                                # restart
docker compose down                                   # stop
docker compose pull && docker compose up -d --build   # update

# Add more photos later: rsync them into ./album, then re-index incrementally
# (already-indexed files are skipped) and restart so the new faces load:
docker compose run --rm app python index_photos.py
docker compose restart app
```

## After the event
```bash
docker compose down
```
Then delete the server at your provider (billing stops). The domain stays yours
for the year.

## Built-in privacy / safety
- `SAVE_SELFIES=0` — guests' selfies are never written to disk.
- Upload cap: 12 MB (app) + 15 MB (Caddy).
- Source photos are mounted read-only (`:ro`).
