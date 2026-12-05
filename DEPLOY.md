# Putting ATLAS on the web, for free

ATLAS is a Python (FastAPI) server, so it needs a Docker host — static hosts and
Cloudflare-based site hosting cannot run it. Two genuinely free routes exist, and
they trade off differently. Pick one:

| Route | Cost | RAM | Memory survives? | Sign-up |
| --- | --- | --- | --- | --- |
| Render free Docker web service | $0 | 0.1 CPU / 512 MB | **No** — disk is wiped on every redeploy, restart and idle sleep | GitHub account, no card |
| Oracle Cloud "Always Free" VM | $0 | 4 OCPU / 24 GB (Ampere A1) | **Yes** — attach a block volume at `/data` | Card for identity verification |

The free Render instance is the fastest way to *show* ATLAS online, but it does not
keep a memory: the service sleeps after 15 minutes without traffic, and the
filesystem is ephemeral, so objects, evidence and the learned identity model are
lost whenever it redeploys, restarts or wakes. Treat it as a demo, not as the
persistent memory the project is about. The Oracle VM keeps `/data` on a real disk
and is the free option that matches ATLAS's premise.

The image is deliberately CPU-only and **without torch/ultralytics**, so it fits in
512 MB and stays under ~1 GB. Detection therefore runs on the built-in
background-subtraction baseline (`ATLAS_DETECTOR=classical`) rather than YOLO; the
dashboard labels the detector it is actually using in `/api/status`.

## Option A — Render, free (one click after the first deploy)

1. Push this repository to GitHub (the `data/` and `*.pt` files are gitignored, so
   your recordings and weights are not uploaded).
2. Render → **New → Blueprint** → choose the repository. `render.yaml` is read
   automatically: Docker, `plan: free`, health check `/api/status`.
3. Wait for the build (~3–5 min: bun builds the dashboard, pip installs the
   backend) and open the `onrender.com` URL.
4. The first request after idle takes about a minute while the instance wakes.

Without the blueprint, the manual equivalent is: New → Web Service → runtime
**Docker**, instance type **Free**, health check path `/api/status`, environment
`ATLAS_DATA_DIR=/data`, `ATLAS_DETECTOR=classical`.

Because the memory is ephemeral there, seed it after each cold start — either in
the dashboard (**Rebuild demo memory**) or from a shell on the service:

```bash
python -m atlas.cli seed-demo      # deterministic offline corpus; ~1 min on a
                                   # laptop, several minutes on 0.1 CPU free
```

To keep a real memory on Render you need either a paid instance plus a persistent
disk mounted at `/data`, or an external database — neither is free.

## Option B — Oracle Cloud Always Free (keeps the memory)

1. Create an **Always Free** account and an Ampere A1 (ARM) VM: 4 OCPU / 24 GB is
   inside the always-free allowance, along with 200 GB of block storage.
2. Install Docker, clone the repository, then attach a block volume and mount it at
   `/data` so a container restart does not erase the memory.
3. Run the same image:

   ```bash
   docker build -t atlas .
   docker run -d --name atlas --restart unless-stopped \
     -p 80:8010 -v /data:/data atlas
   ```

4. Open port 80 (and 22) in the instance's security list. For HTTPS, put Caddy in
   front of it or use a free hostname + TLS via Cloudflare Tunnel.

**ATLAS has no authentication.** Anyone who can reach the URL can read the stored
evidence images, ask questions, enroll objects, resolve hypotheses, and POST frames
to a live session. Do not expose it to the open internet if the recordings are
private: keep it on a private network, restrict the firewall to your IP, or put an
auth proxy (for example Cloudflare Access) in front.

## Running the same image locally

```bash
docker build -t atlas .
docker run --rm -p 8010:8010 -v "$PWD/data:/data" atlas
# -> http://127.0.0.1:8010
```

The image binds `0.0.0.0` inside the container (hosts require that); the published
port above is still loopback-only on your machine.

## Verified on this machine (5 Dec 2026)

Docker Desktop 29.5.3, `docker build -t atlas:local .` → **978 MB**, builds in a
few minutes. Running it with `-p 127.0.0.1:8012:8010 -v atlas-test-data:/data`:

- `/api/status` 200 in ~2 s from a cold container, `detector=classical`,
  `embedder=local-appearance-v1`, `vector_backend=faiss`.
- `/` 200 `text/html`, `/assets/index-*.js` 200, and an evidence JPEG under
  `/media/evidence/...` 200 `image/jpeg`.
- Empty volume reports zeros — no fabricated metrics.
- `python -m atlas.cli seed-demo` **inside the container** (`docker exec atlas-test
  ...`) took **54 s** and produced 3 sessions / 7 objects / 80 observations /
  9 events / 37 relations. Expect noticeably longer on Render's 0.1-CPU free tier.
- `docker restart` kept all of it: 3 sessions / 7 objects / 80 observations, so
  `/data` works as a volume. Render's free plan has no volume, which is exactly
  the caveat above.

`PYTHONPATH=/app/backend` is set in the image, so the CLI works without `cd`
(`docker exec atlas python -m atlas.cli storage`).

## Why not the alternatives

- **Freebuff Sites / Cloudflare Workers** run JavaScript/Workers only — no Python
  server, no SQLite file, no background worker.
- **Vercel / Netlify** are serverless static hosts: no long-running FastAPI process,
  no writable disk for SQLite or evidence JPEGs.
- **PythonAnywhere free** serves WSGI only; FastAPI needs ASGI.
- **Hugging Face Spaces** free CPU hardware does not include a persistent disk, and
  Docker Spaces currently require a paid plan (static Spaces are free).
