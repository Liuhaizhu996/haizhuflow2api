# haizhuflow2api

> OpenAI-compatible image/video API gateway for Google Flow, based on
> [ffroliva/gflow-cli](https://github.com/ffroliva/gflow-cli). This fork adds
> authenticated `/v1/images/generations` and `/v1/videos` routes plus a
> single-worker Linux Docker/noVNC deployment. See the
> [gateway guide](docs/OPENAI_COMPAT.md).

The underlying `gflow-cli` commands remain available: drive
[Veo](https://labs.google/fx/tools/flow) (image-to-video, text-to-video) and
Imagen (text-to-image) from the terminal, scripted, batched, and pipeline-ready.

[![PyPI version](https://img.shields.io/pypi/v/gflow-cli.svg)](https://pypi.org/project/gflow-cli/)
[![CI](https://github.com/ffroliva/gflow-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/ffroliva/gflow-cli/actions/workflows/ci.yml)
[![Release](https://github.com/ffroliva/gflow-cli/actions/workflows/release.yml/badge.svg)](https://github.com/ffroliva/gflow-cli/actions/workflows/release.yml)
[![Python versions](https://img.shields.io/pypi/pyversions/gflow-cli.svg)](https://pypi.org/project/gflow-cli/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)](docs/PROJECT_STATUS.md)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type checked: pyright](https://img.shields.io/badge/type%20checked-pyright-blue.svg)](https://github.com/microsoft/pyright)
[![Tests: TDD](https://img.shields.io/badge/tests-TDD-brightgreen.svg)](CONTRIBUTING.md)
[![Quality Gate Status](https://sonarcloud.io/api/project_badges/measure?project=ffroliva_gflow-cli&metric=alert_status)](https://sonarcloud.io/summary/new_code?id=ffroliva_gflow-cli)

> ⚠️ **Unofficial, reverse-engineered, not affiliated with Google.** Endpoints can change without notice. Read the full [DISCLAIMER](DISCLAIMER.md).
>
> 🌐 **Headed browser today.** gflow drives Flow through a persistent Playwright Chromium profile, because Google's auth and reCAPTCHA gates require it. The [Architecture](#architecture--current-limitations) section shows where you can help.

## OpenAI-compatible API quick start

The API base URL is `http://127.0.0.1:8000/v1`. Every `/v1/*` request must
send `Authorization: Bearer <GFLOW_OPENAI_API_KEY>`. The API key protects this
proxy and is separate from the Google account stored in the gflow Chrome
profile.

This gateway implements OpenAI's dedicated image and video resources. It does
**not** implement `/v1/chat/completions`.

### Install, log in, and start locally

Install this fork from source so that the `gflow-openai` command is available:

> This fork is not published on PyPI. `pip install gflow-cli` and
> `uv tool install gflow-cli` install the upstream CLI-only release, which does
> not contain `gflow-openai`.

```bash
git clone https://github.com/Liuhaizhu996/haizhuflow2api.git
cd haizhuflow2api
python -m venv .venv
source .venv/bin/activate             # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m playwright install chromium
```

Local authentication also requires branded Google Chrome to be installed. The
Docker deployment below installs the required browser for you.

Authenticate the persistent Chrome profile once. The gateway does not log in
for you:

```bash
gflow auth login --profile server --browser chrome
```

Start the API with a long random secret:

```bash
export GFLOW_OPENAI_API_KEY="$(openssl rand -hex 32)"
export GFLOW_OPENAI_PROFILE=server
export GFLOW_CLI_HEADLESS=false
gflow-openai serve --host 127.0.0.1 --port 8000
```

PowerShell equivalent:

```powershell
$env:GFLOW_OPENAI_API_KEY = "replace-with-a-long-random-secret"
$env:GFLOW_OPENAI_PROFILE = "server"
$env:GFLOW_CLI_HEADLESS = "false"
gflow-openai serve --host 127.0.0.1 --port 8000
```

In another terminal, export the same key, then verify the process and
authentication without spending Flow credits:

```bash
export GFLOW_OPENAI_API_KEY="paste-the-same-key-used-by-the-server"
curl --fail http://127.0.0.1:8000/health/live
curl --fail http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer ${GFLOW_OPENAI_API_KEY}"
```

### Generate an image with curl

Each logical generation needs a unique `Idempotency-Key`:

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/images/generations \
  -H "Authorization: Bearer ${GFLOW_OPENAI_API_KEY}" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: $(python -c 'import uuid; print(uuid.uuid4())')" \
  -d '{
    "model": "gpt-image-1.5",
    "prompt": "A paper-cut city at blue hour",
    "size": "1536x1024",
    "response_format": "b64_json"
  }'
```

The response follows the OpenAI image shape:

```json
{
  "created": 1784073600,
  "data": [{"b64_json": "iVBORw0KGgo..."}]
}
```

Use `"response_format": "url"` for a short-lived signed download URL instead.

### Use the OpenAI Python client

The video namespace is tested with `openai-python` 2.45.x:

```bash
python -m pip install "openai==2.45.*"
```

Image generation and saving the returned base64 data:

```python
import base64
from pathlib import Path
from uuid import uuid4

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="replace-with-your-proxy-key",
    max_retries=0,
)

request_id = str(uuid4())
image = client.images.generate(
    model="gpt-image-1.5",
    prompt="A paper-cut city at blue hour",
    size="1536x1024",
    response_format="b64_json",
    extra_headers={"Idempotency-Key": request_id},
)
Path("result.png").write_bytes(base64.b64decode(image.data[0].b64_json))
```

Video creation is asynchronous. Create a job, poll it, then download the MP4:

```python
import time
from uuid import uuid4

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="replace-with-your-proxy-key",
    max_retries=0,
)

video = client.videos.create(
    model="sora-2",
    prompt="A tracking shot through a rain-soaked night market",
    size="1280x720",
    seconds="8",
    extra_headers={"Idempotency-Key": str(uuid4())},
)

while video.status in {"queued", "in_progress"}:
    time.sleep(5)
    video = client.videos.retrieve(video.id)

if video.status != "completed":
    raise RuntimeError(video.error)

client.videos.download_content(video.id).write_to_file("result.mp4")
```

To create image-to-video, upload a PNG, JPEG, or WebP as `input_reference`:

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/videos \
  -H "Authorization: Bearer ${GFLOW_OPENAI_API_KEY}" \
  -H "Idempotency-Key: $(python -c 'import uuid; print(uuid.uuid4())')" \
  -F "model=sora-2" \
  -F "prompt=The camera slowly circles the subject" \
  -F "size=1280x720" \
  -F "seconds=8" \
  -F "input_reference=@reference.png"
```

### Supported endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health/live` | Public process liveness; no Flow credits |
| `GET` | `/health/ready` | Public readiness check |
| `GET` | `/v1/models` | List aliases and native gflow models |
| `GET` | `/v1/models/{model}` | Retrieve one model descriptor |
| `POST` | `/v1/images/generations` | Generate an image synchronously |
| `POST` | `/v1/videos` | Create an asynchronous video job |
| `GET` | `/v1/videos` | List persisted video jobs |
| `GET` | `/v1/videos/{id}` | Poll a video job |
| `DELETE` | `/v1/videos/{id}` | Delete a terminal job and its local MP4 |
| `GET` | `/v1/videos/{id}/content` | Download a completed MP4 |

Errors use the OpenAI `{"error": {...}}` envelope and include
`x-should-retry: false`.

### Model names

| OpenAI-facing model | gflow model | Resource |
|---|---|---|
| `gpt-image-1` | `image4` | Image |
| `gpt-image-1.5` | `nano2` | Image |
| `gpt-image-2` | `nano-pro` | Image |
| `dall-e-3` | `image4` | Image |
| `sora-2` | `veo-fast` | Video |
| `sora-2-pro` | `veo-quality` | Video |

Native gflow model aliases are accepted too. Use `GET /v1/models` to inspect
the exact names exposed by the running server.

Image sizes select the closest Flow aspect ratio and do not guarantee those
exact output pixels. Video accepts landscape or portrait sizes (not square)
and `4`, `6`, or `8` seconds; the native `omni-flash` alias additionally
supports `10` seconds.

### Core configuration

| Environment variable | Required/default | Meaning |
|---|---|---|
| `GFLOW_OPENAI_API_KEY` | Required | Bearer secret used by API clients |
| `GFLOW_OPENAI_PROFILE` | `default` locally, `server` in Compose | Persisted gflow/Chrome profile |
| `GFLOW_OPENAI_STATE_DB` | gflow home / `openai_proxy.db` | SQLite job and idempotency state |
| `GFLOW_OPENAI_PUBLIC_BASE_URL` | Empty | Public HTTPS origin for signed image URLs; omit `/v1` |
| `GFLOW_OPENAI_URL_TTL_SECONDS` | `3600` | Signed image URL lifetime |
| `GFLOW_OPENAI_MAX_UPLOAD_BYTES` | `20971520` | Maximum multipart reference image size (20 MiB) |

### Linux Docker deployment

The maintained Compose deployment includes Google Chrome, Xvfb, persistent
profile/output volumes, and a localhost-only noVNC login service. It requires
an x86-64 Linux host; a Windows Chrome profile cannot be copied to Linux, so
the Docker volume needs its own one-time login:

```bash
git clone https://github.com/Liuhaizhu996/haizhuflow2api.git
cd haizhuflow2api/deploy/openai-proxy
cp .env.example .env
chmod 600 .env
# Edit .env and set GFLOW_OPENAI_API_KEY to: openssl rand -hex 32
docker compose build
docker compose --profile auth up auth
```

While `auth` is running, create an SSH tunnel from your workstation and open
the displayed noVNC page locally:

```bash
ssh -L 6080:127.0.0.1:6080 your-user@your-server
# Open http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=scale
```

Finish Google/Flow login, close Chrome, stop the temporary auth service, then
start the API:

```bash
docker compose --profile auth down
docker compose up -d api
docker compose ps
curl --fail http://127.0.0.1:8000/health/live
set -a
. ./.env
set +a
curl --fail http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer ${GFLOW_OPENAI_API_KEY}"
```

Keep ports `8000` and `6080` bound to localhost; expose the API through a TLS
reverse proxy and never publish noVNC. Do not run `docker compose down -v`,
because that deletes the saved Google session and API state. See the complete
[Linux/Docker deployment guide](deploy/openai-proxy/README.md) for Nginx,
session refresh, volumes, backups, and updates.

### Credit-safety rules

- Set OpenAI clients to `max_retries=0` and disable generation retries in
  Nginx/Caddy. A timeout may happen after Flow has already consumed credits.
- Generate one unique `Idempotency-Key` per logical image or video request.
  Reuse it only to replay the exact same request after a lost response.
- Run exactly one API process/worker per Chrome profile. Do not run login, the
  ordinary CLI, MCP generation, and the API against that profile concurrently.
- Health and model-list requests do not generate media. Image/video creation
  uses the credits associated with the signed-in Google Flow account.

`/health/ready` confirms that persisted profile/cookie state exists; it cannot
prove that Google still accepts the session. If a real generation reports an
authentication failure, stop the API and refresh the login through noVNC.

For request validation, signed URLs, environment variables, operational
limits, and troubleshooting, read the full
[OpenAI-compatible gateway guide](docs/OPENAI_COMPAT.md).

## Why gflow-cli?

You pay for Google AI Ultra or Pro, you have Veo credits, and you run real batch work. gflow-cli gives you:

- **Batch generation.** Loop prompts straight from the shell: `for p in $(cat prompts.txt); do gflow image t2i "$p"; done`. Image batching plus `gflow video t2v` / `i2v` / `r2v` all ship today.
- **Consistent subjects.** `gflow character create` mints a Flow Character (face and body reference) so the same person appears from one generation to the next.
- **Prompt tools.** `--tool creative-director` rewrites a terse prompt into a vivid one (Google's 5-component formula) before generating — on any command. Bring your own with [My Tools](docs/TOOLS.md).
- **Pipelines.** Wire Veo into your content automation, AI-video stack, or batch experiments.
- **Terminal-native.** After one `gflow auth login`, you stay in the shell. No clicking through dialogs.

Same Veo and Imagen models, same quality, same Ultra/Pro billing, now programmatic.

## gflow CLI quick start (not the API)

```bash
# 1 · Install this fork from the cloned repository
uv tool install .
uv tool run --from gflow-cli playwright install chromium     # one-time, ~150 MB

# 2 · Authenticate (one-time, opens a real Chrome window)
gflow auth login --browser chrome

# 3 · Generate
gflow image t2i "a hot air balloon over Tokyo at sunrise"
# or:
gflow video t2v "Slow cinematic push-in on a sunlit forest clearing" --aspect 16:9
# or mint a reusable Character (face + body reference):
gflow character create --project <id> --name "Aria" --face-prompt "..." --body-prompt "..."
```

Outputs land under `$GFLOW_CLI_OUTPUT_DIR`, or you can route them to S3, MinIO, or Google Cloud Storage with [`GFLOW_CLI_STORAGE_URI`](docs/EXTERNAL_STORAGE.md). The first call takes 30 to 90 seconds while Chromium warms up; later calls reuse the warm session.

> **Why `--browser chrome`?** Google rejects Playwright's bundled Chromium. The CLI fails fast with a friendly error (`AuthBrowserRejectedError`, exit code 14) if you pick anything else.

For the full 10-minute walkthrough with troubleshooting and multi-account setup, see **[USER_GUIDE: Journey 1](docs/USER_GUIDE.md#journey-1--first-time-setup-10-minutes)**.

## Examples

One command in, real Flow output back. Left: `gflow image t2i` generating a photorealistic scene in your library. Right: a frame-to-frame transform.

![gflow-cli examples: text-to-image generation, and a before/after frame transform](https://raw.githubusercontent.com/ffroliva/gflow-cli/main/docs/assets/examples.webp)

## Demo

![gflow image t2i runs a single 9:16 prompt, streams structlog output, and writes a PNG to disk](https://raw.githubusercontent.com/ffroliva/gflow-cli/main/docs/assets/example-run.gif)

A single `gflow image t2i "..." --aspect 9:16 --model nano2` call against a logged-in Pro/Ultra profile. The terminal streams the run's `structlog` JSON, then lists the written PNG. Chromium drives the Flow editor silently in the background.

Reproduce the recording with [`scripts/record_demo.ps1`](scripts/record_demo.ps1) (Windows, OBS, ffmpeg, gifski). More formats, including the side-by-side split-screen: **[docs/DEMOS.md](docs/DEMOS.md)**.

## Documentation

[**docs/INDEX.md**](docs/INDEX.md) is the master routing layer. Quick links:

| Topic | Read |
|---|---|
| 🎯 **Getting started** | [User Guide](docs/USER_GUIDE.md) · [Usage](docs/USAGE.md) · [Configuration](docs/CONFIGURATION.md) |
| **Storage & catalog** | [External Storage](docs/EXTERNAL_STORAGE.md) · [Data Layer](docs/DATA_LAYER.md) |
| 🎭 **Characters** | [Characters](docs/CHARACTER.md), reusable subjects (`gflow character`) |
| 🤖 **Agentic & automation** | [Instructions](docs/INSTRUCTIONS.md) (`gflow instructions`, persistent brief cards) · [Movie](docs/MOVIE.md) (`gflow movie`, multi-scene manifests) · [Tools](docs/TOOLS.md) (`--tool`, prompt rewriting) · [MCP server](docs/MCP.md) (`gflow mcp run` / `gflow serve`) · [OpenAI-compatible API](docs/OPENAI_COMPAT.md) (`gflow-openai serve`) |
| 🔐 **Auth & sessions** | [Authentication](docs/AUTHENTICATION.md) · [Known issues](KNOWN_ISSUES.md) |
| 🏗️ **Internals** | [Architecture](docs/ARCHITECTURE.md) · [Security](docs/SECURITY.md) · [Debugging](docs/DEBUGGING.md) |
| 📦 **Releases** | [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md) · [Release protocol](RELEASE.md) · [Project status](docs/PROJECT_STATUS.md) |
| 🤝 **Contributing** | [Contributing](CONTRIBUTING.md) · [Development](docs/DEVELOPMENT.md) · [GitHub workflow](docs/GITHUB.md) |

## For AI agents & LLMs

gflow-cli ships four agent entry points. Pick the one your tool reads first.

| File | Audience | Tools |
|---|---|---|
| [**AGENTS.md**](AGENTS.md) | Universal coding-agent spec | Cursor · Codex · Aider · Gemini CLI · Jules · Devin · Windsurf · Zed · Warp · opencode · Copilot |
| [**CLAUDE.md**](CLAUDE.md) | Claude Code's auto-loaded memory | Claude Code |
| [**llms.txt**](llms.txt) | LLM-readable summary (llmstxt.org format) | Paste into ChatGPT, Claude, or Gemini to onboard the model |
| [`skills/gflow-cli/SKILL.md`](skills/gflow-cli/SKILL.md) | Claude Code Skill | Symlink into `~/.claude/skills/` |

Onboard any agent in one line. Paste this into your agent of choice:

> *"Read [AGENTS.md](https://github.com/ffroliva/gflow-cli/blob/main/AGENTS.md) and [docs/INDEX.md](https://github.com/ffroliva/gflow-cli/blob/main/docs/INDEX.md), then help me with my Flow batch."*

## Architecture & current limitations

```text
gflow CLI  →  Provider (interchangeable)  →  Flow (ui_automation) / Mock (tests) / [planned: Official Veo]
                                              ↓
                                      Playwright Chromium (headed login, headless after)
                                              ↓
                              aisandbox-pa.googleapis.com  (Google's private Flow API)
```

**Current transport:** `ui_automation` drives Flow through a persistent Playwright Chromium profile. It is production-stable and verified end-to-end every release (see the per-release `LIVE_VERIFICATION_*` evidence files).

**What's blocked:** a pure HTTP transport for video generation. The video upload endpoint returns HTTP 401 under non-Chrome browsers plus a reCAPTCHA mint we cannot reproduce headlessly. Three earlier HTTP strategies (`evaluate_fetch`, `bearer`, `sapisidhash`) live under `src/gflow_cli/api/transports/experimental/` for research, off the production path.

**How you can help:** if you have driven `aisandbox-pa.googleapis.com` from outside a real Chrome session, or you understand Google's anti-bot stack here, please open an issue. A working REST transport would unlock serverless deployments, true horizontal concurrency, and roughly 10x the project's reach. Details: [docs/ARCHITECTURE.md § Headed-browser dependency](docs/ARCHITECTURE.md#headed-browser-dependency--current-limitation).

## Project status

**Alpha.** Image (t2i, i2i, upload, upscale, batch) and video (t2v, i2v, r2v, batch, chain) run end-to-end on `ui_automation`, with a 5-model Veo picker plus `--duration` and `--count`. Beyond single generations: `gflow movie` renders multi-scene manifests, `gflow instructions` manages persistent Agent-Mode brief cards (credits-free), `gflow character` handles reusable subjects, `gflow scene` does credit-free server-side stitching, `--tool` applies prompt-rewriting tools, and an MCP server (`gflow mcp run` stdio / `gflow serve` HTTP-SSE) exposes the core surface to AI agents with a CI-enforced CLI↔MCP parity contract.

Full milestone history lives in [CHANGELOG.md](CHANGELOG.md). Where the project is heading: [ROADMAP.md](ROADMAP.md).

## License & legal

[MIT License](LICENSE) © 2026 Flavio Oliva (`ffroliva`). The MIT license covers `gflow-cli`'s code only. It grants no rights to Flow, Veo model output, or any Google service. Google's own terms (Labs Additional Terms, Ultra/Pro subscription terms) govern your generations. See the [DISCLAIMER](DISCLAIMER.md).

## Acknowledgements

- [`edge-tts`](https://github.com/rany2/edge-tts), design inspiration for community SDKs over private cloud APIs.
- [`googleapis/python-genai`](https://github.com/googleapis/python-genai), the official Veo SDK that a future provider release may alias.
- [Keysight, *Google Labs – Flow AI with Veo3: A Network Traffic Analysis*](https://www.keysight.com/blogs/en/tech/nwvs/2025/08/04/google-flow-ai-har-analysis), an independent capture that helped validate the route patterns.

---

## Stats

[![GitHub stars](https://img.shields.io/github/stars/ffroliva/gflow-cli?style=social&cacheSeconds=3600)](https://github.com/ffroliva/gflow-cli/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/ffroliva/gflow-cli?style=social&cacheSeconds=3600)](https://github.com/ffroliva/gflow-cli/network/members)
[![GitHub watchers](https://img.shields.io/github/watchers/ffroliva/gflow-cli?style=social&cacheSeconds=3600)](https://github.com/ffroliva/gflow-cli/watchers)
[![GitHub issues](https://img.shields.io/github/issues/ffroliva/gflow-cli?cacheSeconds=3600)](https://github.com/ffroliva/gflow-cli/issues)
[![GitHub pull requests](https://img.shields.io/github/issues-pr/ffroliva/gflow-cli?cacheSeconds=3600)](https://github.com/ffroliva/gflow-cli/pulls)
[![GitHub last commit](https://img.shields.io/github/last-commit/ffroliva/gflow-cli?cacheSeconds=3600)](https://github.com/ffroliva/gflow-cli/commits/main)
[![GitHub repo size](https://img.shields.io/github/repo-size/ffroliva/gflow-cli?cacheSeconds=3600)](https://github.com/ffroliva/gflow-cli)
[![PyPI downloads](https://static.pepy.tech/badge/gflow-cli/month)](https://pepy.tech/project/gflow-cli)

If `gflow-cli` saves you time, please ⭐ the repo. It is the cheapest way to support the project.
