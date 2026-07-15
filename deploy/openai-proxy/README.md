# Linux / Docker deployment for the OpenAI-compatible proxy

This deployment runs the `gflow-openai` API with branded Google Chrome in a
headed virtual display. It also provides an opt-in, localhost-only noVNC service
for the first Google/Flow login and later session refreshes.

It is intentionally a single-worker deployment. Chromium takes an exclusive
lock on each persistent profile, so multiple processes or replicas must never
share `gflow-openai-proxy-home`.

## Requirements

- An x86-64 Linux host with Docker Engine and Docker Compose v2.
- At least 2 CPU cores, 2-4 GiB RAM, and enough disk for generated media.
- A Google account with working Flow access and the required Pro/Ultra plan.
- SSH access to the host for a local noVNC tunnel during interactive login.
- Outbound HTTPS access to Google, Google APIs, and Playwright's browser CDN
  while building the image.

Google does not ship the required branded Linux Chrome for ARM64. The Compose
file therefore pins `linux/amd64`; emulation and Chromium-only images are not a
supported production path for this reverse-engineered Flow transport.

## 1. Configure and build

From the repository root:

```bash
cd deploy/openai-proxy
cp .env.example .env
chmod 600 .env
```

Edit `.env` and replace `GFLOW_OPENAI_API_KEY`. A suitable value can be made
with:

```bash
openssl rand -hex 32
```

Build the image:

```bash
docker compose build
```

The build installs both Playwright Chromium and branded Google Chrome. The
latter must exist at `/opt/google/chrome/chrome`; gflow's verified profile
strategy cannot be replaced with distro Chromium.

## 2. Perform the first interactive login

Do not run the API while authenticating. Start only the temporary `auth`
service:

```bash
docker compose --profile auth up auth
```

On your workstation, forward the server's loopback-only noVNC port:

```bash
ssh -L 6080:127.0.0.1:6080 your-user@your-server
```

Open this locally:

```text
http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=scale
```

Complete Google login, MFA/CAPTCHA, and continue until the actual Flow editor
and prompt box load. Then close the Chrome window completely. The auth command
verifies the session, writes it to the shared `gflow-openai-proxy-home` volume,
and exits.

noVNC is never published beyond host loopback by this Compose file. Set
`GFLOW_NOVNC_PASSWORD` as an additional safeguard; use the SSH tunnel even when
a password is configured. Stop/remove the auth container after login if it did
not exit on its own:

```bash
docker compose --profile auth down
```

Do not use `down -v`: that deletes the saved Google session and API state.

## 3. Start and verify the API

```bash
docker compose up -d api
docker compose ps
docker compose logs -f api
```

The unauthenticated liveness endpoint intentionally returns only process
health:

```bash
curl --fail http://127.0.0.1:8000/health/live
```

OpenAI-compatible routes require the configured bearer token:

```bash
set -a
. ./.env
set +a

curl --fail http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer ${GFLOW_OPENAI_API_KEY}"
```

The default host bind is `127.0.0.1`. Keep it that way and publish the service
through a TLS reverse proxy. For example, an Nginx location should use long
timeouts and must not retry generation POSTs:

```nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    # Slightly above the default 20-MiB file limit for multipart framing.
    client_max_body_size 22m;
    proxy_read_timeout 900s;
    proxy_send_timeout 900s;
    proxy_next_upstream off;
}
```

Set `GFLOW_OPENAI_PUBLIC_BASE_URL=https://gflow.example.com` when API responses
need externally usable media URLs. Keep the bearer token at the API boundary;
TLS alone does not protect an unauthenticated endpoint.

## Refresh an expired Google session

Chrome's profile is exclusive, so stop the API before reauthentication:

```bash
docker compose stop api
docker compose --profile auth up auth
# Complete Flow login in noVNC and close Chrome.
docker compose --profile auth down
docker compose up -d api
```

`gflow auth status` only proves that a Cookies database exists. It does not
guarantee that Google still accepts the session. Authentication failures from
the API mean the interactive refresh above is required.

## Persistent data and updates

The deployment creates two named volumes:

- `gflow-openai-proxy-home`: Chrome profile, gflow configuration/catalog, and
  `openai_proxy.db`. The proxy database hashes prompts and idempotency keys but
  retains generated-output locations. Treat this entire volume as a credential
  secret.
- `gflow-openai-proxy-output`: downloaded images and videos.

Both services run as UID/GID `10001:10001` with `umask 077`. Empty Docker named
volumes inherit ownership from the image. If an existing imported volume has
the wrong owner, repair it once while both services are stopped:

```bash
docker compose stop
docker run --rm --user 0:0 --entrypoint /bin/sh \
  -v gflow-openai-proxy-home:/data/gflow \
  -v gflow-openai-proxy-output:/data/output \
  gflow-openai-proxy:local \
  -c 'chown -R 10001:10001 /data/gflow /data/output && chmod 0700 /data/gflow /data/output'
```

Rebuilding or replacing the API container preserves both volumes:

```bash
docker compose build --pull
docker compose up -d --force-recreate api
```

Back up the home volume only to encrypted storage. Its cookies can grant access
to more of the Google account than Flow alone. Never copy the profile into an
image, repository, support bundle, or unredacted log.

## Operational limits

- Keep exactly one API worker and one replica per profile. `ipc: host` and a
  1-GiB shared-memory allowance are set for Chromium stability.
- `GFLOW_CLI_HEADLESS=false` is deliberate. Flow's reCAPTCHA/WAF rejects the
  headless path; Xvfb supplies the required headed display continuously.
- Do not configure a reverse proxy or client to automatically retry generation
  POST requests. A timed-out request may already have consumed Flow credits.
  Set OpenAI clients to `max_retries=0` and send a unique `Idempotency-Key` for
  each logical generation; exact replays then resolve to the existing result or
  video job instead of creating another upstream job.
- Multipart `input_reference` images are temporarily stored beside the state
  database while a video is queued/running. Normal completion removes them,
  and startup removes proxy-owned leftovers after an unclean shutdown. The app
  enforces both a streaming whole-body guard and the configured per-file limit;
  keep the reverse-proxy body limit as the outer production boundary.
- Session expiry, Google device checks, data-center IP reputation, and Flow UI
  changes can interrupt service. This unofficial adapter cannot offer the
  stateless scaling or SLA of an official API.
- A stale Chrome process/profile lock after an unclean shutdown must be resolved
  before the same volume is mounted by another instance. Never start `api` and
  `auth` together.

For Playwright's container guidance, see
<https://playwright.dev/python/docs/docker>. For browser/version installation
requirements, see <https://playwright.dev/python/docs/browsers>.
