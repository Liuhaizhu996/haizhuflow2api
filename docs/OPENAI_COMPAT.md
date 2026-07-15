# OpenAI-compatible API gateway

`gflow-openai` exposes gflow-cli's image and video generation through the
OpenAI media API shapes. It is a separate service from `gflow serve`, which
remains the MCP HTTP/SSE transport.

The gateway is intended for a trusted, single-tenant deployment. It drives a
real signed-in Google Chrome profile and therefore runs one API process and one
generation worker per profile. It is not an official Google or OpenAI API.

## Supported endpoints

| Method | Endpoint | Behaviour |
|---|---|---|
| `GET` | `/health/live` | Public process liveness check; does not contact Flow |
| `GET` | `/health/ready` | Readiness check |
| `GET` | `/v1/models` | Lists OpenAI aliases and native gflow model names |
| `GET` | `/v1/models/{model}` | Returns one model descriptor |
| `POST` | `/v1/images/generations` | Synchronous image generation |
| `POST` | `/v1/videos` | Creates an asynchronous video job |
| `GET` | `/v1/videos` | Lists persisted video jobs |
| `GET` | `/v1/videos/{id}` | Retrieves video job state |
| `DELETE` | `/v1/videos/{id}` | Deletes a terminal job and its local MP4 |
| `GET` | `/v1/videos/{id}/content` | Streams the completed MP4 |

All `/v1/*` endpoints require `Authorization: Bearer <key>`. Errors use the
OpenAI envelope:

```json
{
  "error": {
    "message": "...",
    "type": "invalid_request_error",
    "param": null,
    "code": "..."
  }
}
```

Error responses include `x-should-retry: false`. Generation is not a safe
operation to duplicate because an upstream Flow job may already have consumed
credits even when the client did not receive its response.

There is deliberately no `/v1/chat/completions` endpoint: image and video
generation have dedicated OpenAI API resources, so returning media through a
chat-only schema would be less compatible with current SDKs.

## Model aliases

| OpenAI-facing model | gflow model |
|---|---|
| `gpt-image-1` | `image4` |
| `gpt-image-1.5` | `nano2` |
| `gpt-image-2` | `nano-pro` |
| `dall-e-3` | `image4` |
| `sora-2` | `veo-fast` |
| `sora-2-pro` | `veo-quality` |

Native gflow image and video aliases are also accepted. Image sizes are mapped
to the closest supported aspect ratio. Videos accept landscape or portrait
sizes and durations supported by the selected Flow model.

## Run locally

Use a long random API key. The key protects the proxy; it is unrelated to the
Google session stored in the gflow profile.

```bash
export GFLOW_OPENAI_API_KEY="$(openssl rand -hex 32)"
export GFLOW_OPENAI_PROFILE=server
export GFLOW_CLI_HEADLESS=false
gflow-openai serve --host 127.0.0.1 --port 8000
```

The gateway does not perform login. Authenticate the same persistent profile
before starting it:

```bash
gflow auth login --profile server --browser chrome
```

Do not run login, the ordinary CLI, MCP generation, and this gateway against
the same profile at the same time. Chrome locks the profile, and concurrent
generation can spend credits more than once.

## Python SDK examples

Images return either base64 data (the default) or a short-lived signed URL:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="replace-with-your-proxy-key",
    max_retries=0,
)

image = client.images.generate(
    model="gpt-image-2",
    prompt="A paper-cut city at blue hour",
    size="1536x1024",
    response_format="b64_json",
    extra_headers={"Idempotency-Key": "image-request-unique-id"},
)
print(image.data[0].b64_json)
```

Video creation is asynchronous. Poll until the job is completed, then download
its content:

```python
import time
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
    extra_headers={"Idempotency-Key": "video-request-unique-id"},
)

while video.status in {"queued", "in_progress"}:
    time.sleep(5)
    video = client.videos.retrieve(video.id)

if video.status == "completed":
    content = client.videos.download_content(video.id)
    content.write_to_file("result.mp4")
else:
    raise RuntimeError(video.error)
```

The content route supports the default/`video` SDK variant. Flow does not
provide the OpenAI `thumbnail` or `spritesheet` variants through this adapter,
so those values return an explicit `400` instead of silently returning an MP4.

The official Python SDK sends video creation as `multipart/form-data` even for
text-only jobs; the gateway accepts that format as well as JSON. Passing an
uploaded PNG, JPEG, or WebP as `input_reference` maps to gflow's image-to-video
mode. The temporary upload is size-limited and removed when the job finishes;
proxy-owned leftovers from an unclean shutdown are removed on the next start.
Caller-supplied `profile`, `mode`, `initial_frame`, `end_frame`, and
`reference_images` fields are rejected because a network client must never be
allowed to select server-local profiles or filesystem paths.

Use a fresh `Idempotency-Key` for every logical generation and reuse that key
only when replaying the exact same body. The gateway stores only the key hash,
returns the original image result or video job for an exact replay, and returns
`409` when a key is reused with different inputs. As a final safeguard, an
OpenAI SDK automatic retry (`x-stainless-retry-count > 0`) without an
idempotency key is rejected before it can spend credits again. Keep
`max_retries=0`, disable reverse-proxy retries, and use a long upstream timeout
for synchronous image requests.

## Linux and Docker Compose

The maintained container setup lives in [`deploy/openai-proxy/`](../deploy/openai-proxy/README.md).
It installs branded Google Chrome, runs the headed browser inside Xvfb, and
persists the signed-in profile, generated files, and gateway job database.

The optional authentication service exposes noVNC on localhost only. Reach it
through an SSH tunnel, sign in once, stop the authentication service, and then
start the API. The Windows Chrome profile cannot be copied to Linux because its
cookies are protected by the operating system; the Linux volume needs its own
one-time login.

## Security and operations

- Put TLS and request-size limits in front of the service when accessed over a
  network. Never publish noVNC directly to the internet.
- Treat both `GFLOW_OPENAI_API_KEY` and `$GFLOW_CLI_HOME/profile_*` as secrets.
- The proxy job database stores prompt and uploaded-reference SHA-256 hashes,
  not their original contents. Generated-output locations remain in the job
  record so content endpoints work; protect the database as sensitive state.
- Mount persistent directories with permissions limited to the container user.
- Run exactly one Uvicorn worker and one replica for each profile.
- Back up the profile and the gateway SQLite database together when the service
  is stopped.
- Flow is a private, reverse-engineered browser/API surface and can change
  without notice. This gateway cannot provide an availability SLA.

The compatible shapes follow OpenAI's current
[image generation guide](https://developers.openai.com/api/docs/guides/image-generation)
and [video generation guide](https://developers.openai.com/api/docs/guides/video-generation).
OpenAI currently marks its hosted Videos API for shutdown on September 24,
2026. This gateway can continue serving the documented shape independently,
but pin the tested `openai-python` 2.45.x client if a later SDK removes the
`client.videos` namespace.
