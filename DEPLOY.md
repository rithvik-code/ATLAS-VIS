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

The image is CPU-only and **without torch/ultralytics**, but it is not blind: it
ships YOLOv8n exported to ONNX (`models/yolov8n.onnx`, ~13 MB) and runs it through
`onnxruntime`. That costs ~10 MB of dependency instead of torch's hundreds and
labels real classes — `person`, `cup`, `chair`, `sink`, `oven`, `refrigerator`,
`laptop` — rather than the classical baseline's generic shapes. Measured in the
built image: 161 MB resident, 160–275 ms per 640 px frame on a normal CPU core.

`ATLAS_YOLO_IMGSZ=480` is set in `render.yaml` because the free instance has 0.1
CPU; expect roughly a frame per second there. The shipped ONNX export uses dynamic
input axes so 480 and 640 both work, and the detector falls back to the model's own
input size if a fixed-shape export is ever used (a mismatch would otherwise fail
every frame with a 500). The dashboard always reports the
detector actually in use in `/api/status`, so a deployment that silently fell
back to `classical` is visible instead of hidden.

## Option A — Render, free (one click after the first deploy)

1. Push this repository to GitHub (the `data/` and `*.pt` files are gitignored, so
   your recordings and weights are not uploaded).
2. Render → **New → Blueprint** → choose the repository. `render.yaml` is read
   automatically: Docker, `plan: free`, health check `/api/health`, YOLO-on-ONNX
   detection at 480 px.
3. Wait for the build (~3–5 min: bun builds the dashboard, pip installs the
   backend) and open the `onrender.com` URL.
4. The first request after idle takes about a minute while the instance wakes.

Without the blueprint, the manual equivalent is: New → Web Service → runtime
**Docker**, instance type **Free**, health check path `/api/health`, environment
`ATLAS_DATA_DIR=/data`, `ATLAS_DETECTOR=classical`.

Because the memory is ephemeral there, seed it after each cold start. Free web
services have **no shell** (no SSH, no dashboard shell), so use the dashboard's
**Rebuild demo memory** button instead. It calls `POST /api/ingest/demo`, which
queues a background job and returns immediately; refresh the Overview a minute or
two later. Seeding is ~1 min on a laptop and several minutes on the 0.1-CPU free
instance, and it replaces the existing demo rows (`overwrite: true`).

That endpoint — like every other route in ATLAS — is unauthenticated: anyone with
the URL can trigger it or read the stored evidence. On the Oracle route you can
run the same seeding from a real shell:

```bash
docker exec atlas python -m atlas.cli seed-demo
```

To keep a real memory on Render you need either a paid instance plus a persistent
disk mounted at `/data`, or an external database — neither is free.

## Option B — charging for access (Stripe)

The gate is off unless it is configured. It is off when either Stripe variable is
missing, so your local `python backend/run.py` never asks you to pay.

1. In Stripe, create a **product** with a **recurring price**; copy the price id
   (`price_...`). Test mode is free and works end to end with card
   `4242 4242 4242 4242`.
2. Copy the **secret key** (`sk_test_...` or `sk_live_...`). Never put it in the
   browser or in git.
3. Set these on the host (Render → Environment, or the container's env):

   | Variable | Value |
   | --- | --- |
   | `ATLAS_STRIPE_SECRET_KEY` | `sk_test_...` |
   | `ATLAS_STRIPE_PRICE_ID` | `price_...` |
   | `ATLAS_PUBLIC_URL` | `https://your-app.onrender.com` — used for Stripe redirects and makes the cookie `Secure` |
   | `ATLAS_PRICE_LABEL` | what the paywall shows, e.g. `$5 / month` |
   | `ATLAS_STRIPE_WEBHOOK_SECRET` | `whsec_...` from the webhook you create next |

4. Add a webhook endpoint in Stripe pointing at
   `https://your-app.onrender.com/api/billing/webhook` with events
   `checkout.session.completed`, `customer.subscription.updated` and
   `customer.subscription.deleted`. Copy its signing secret into
   `ATLAS_STRIPE_WEBHOOK_SECRET` — without it the endpoint refuses every request,
   which is deliberate: an unsigned webhook would let anyone grant themselves
   access.
5. Redeploy. `/api/billing/config` should report `"enabled": true`.

What the gate does: `/api/*` and `/media/*` answer `402` unless the browser holds a
signed cookie for an email with an `active`/`trialing` entitlement whose period has
not ended. The dashboard, its assets and `/api/health` stay public so the paywall
can render and Render can health-check the service. Successful checkouts are
verified against Stripe server-side before the cookie is issued; cancellations are
applied by webhook at the end of the paid period.

Limits worth knowing before charging anyone:

- **It is per-browser, not per-person.** There are no accounts. Clearing cookies,
  switching browsers or losing the device means paying again — there is no
  "restore access" flow, and adding one needs an email provider.
- **Nothing is tied to a person or a team**, so one subscriber can share their
  browser's cookie. This gates a demo; it is not a multi-tenant product.
- **`ATLAS_DATA_DIR` must persist** for entitlements to survive a restart. On
  Render's free plan it does not, so subscriptions are forgotten on every sleep;
  use the Oracle route (or a paid disk) if you intend to charge.
- To see your own gated instance as the owner, subscribe in test mode, or create a
  100%-off coupon and use the promo-code field at checkout. There is no backdoor
  in the code on purpose.
- Price, tax and refunds are yours to handle in Stripe; ATLAS stores only the
  email, subscription id, status and period end.

## Option C — Oracle Cloud Always Free (keeps the memory)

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

Docker Desktop 29.5.3, `docker build -t atlas:local .` → **1.16 GB** (1.02 GB before
the 13 MB ONNX detector plus `onnxruntime`), builds in a few minutes. Running it
with `-p 127.0.0.1:8012:8010 -v atlas-test-data:/data`:

- `/api/status` 200 in ~2 s from a cold container, `detector=yolo-onnx`,
  `embedder=local-appearance-v1`, `vector_backend=faiss`; `/app/models` holds only
  `yolov8n.onnx`.
- A real photo pushed through `/api/live/frame` inside the container returned
  `person` × 4 + `bus` at 0.84–0.89 confidence, 158–274 ms per 640 px frame, and
  stored objects named `Person 1`, `Person 2`, `Bus 1`. Container memory: 70 MB
  idle, 161 MB after inference.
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
(`docker exec atlas python -m atlas.cli storage`). The image carries `stripe`, and
with no billing variables set `/api/billing/status` reports `"enabled": false`, so
the container starts ungated by default.

## Why not the alternatives

- **Freebuff Sites / Cloudflare Workers** run JavaScript/Workers only — no Python
  server, no SQLite file, no background worker.
- **Vercel / Netlify** are serverless static hosts: no long-running FastAPI process,
  no writable disk for SQLite or evidence JPEGs.
- **PythonAnywhere free** serves WSGI only; FastAPI needs ASGI.
- **Hugging Face Spaces** free CPU hardware does not include a persistent disk, and
  Docker Spaces currently require a paid plan (static Spaces are free).
