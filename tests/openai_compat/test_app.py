from __future__ import annotations

import base64
import hashlib
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

import gflow_cli.openai_compat.app as app_module
import gflow_cli.openai_compat.cli as cli_module
from gflow_cli.openai_compat.app import OpenAICompatSettings, create_app
from gflow_cli.openai_compat.backend import BackendError, GeneratedAsset
from gflow_cli.openai_compat.store import JobStore

API_KEY = "test-key-that-is-not-a-real-secret"
AUTH = {"Authorization": f"Bearer {API_KEY}"}


class FakeBackend:
    def __init__(self, image_path: Path, video_path: Path) -> None:
        self.image_path = image_path
        self.video_path = video_path
        self.image_calls: list[dict[str, Any]] = []
        self.video_calls: list[dict[str, Any]] = []
        self.image_error: BackendError | None = None
        self.ready_value = True

    async def ready(self) -> bool:
        return self.ready_value

    async def generate_images(self, **kwargs: Any) -> list[GeneratedAsset]:
        self.image_calls.append(kwargs)
        if self.image_error is not None:
            raise self.image_error
        return [GeneratedAsset(self.image_path) for _ in range(int(kwargs["n"]))]

    async def generate_video(self, **kwargs: Any) -> GeneratedAsset:
        self.video_calls.append(kwargs)
        return GeneratedAsset(self.video_path, media_id="provider-video")


def _backend(tmp_path: Path) -> FakeBackend:
    image = tmp_path / "result.png"
    image.write_bytes(b"image-content")
    video = tmp_path / "result.mp4"
    video.write_bytes(b"video-content")
    return FakeBackend(image, video)


def _client(tmp_path: Path, backend: FakeBackend, **settings: Any) -> TestClient:
    application = create_app(
        OpenAICompatSettings(api_key=API_KEY, **settings),
        backend=backend,
        store=JobStore(tmp_path / "jobs.db"),
    )
    return TestClient(application)


def _wait_for_video(client: TestClient, video_id: str) -> Any:
    current = client.get(f"/v1/videos/{video_id}", headers=AUTH)
    for _ in range(50):
        if current.json()["status"] in {"completed", "failed"}:
            return current
        time.sleep(0.01)
        current = client.get(f"/v1/videos/{video_id}", headers=AUTH)
    return current


def test_health_is_public_and_v1_requires_bearer_token(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    with _client(tmp_path, backend) as client:
        assert client.get("/health/live").json() == {"status": "ok"}
        assert client.get("/health/ready").status_code == 200

        missing = client.get("/v1/models")
        wrong = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
        valid = client.get("/v1/models", headers=AUTH)

    for response in (missing, wrong):
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json()["error"]["type"] == "authentication_error"
    assert valid.status_code == 200


def test_models_include_openai_and_native_aliases(tmp_path: Path) -> None:
    with _client(tmp_path, _backend(tmp_path)) as client:
        response = client.get("/v1/models", headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    ids = {item["id"] for item in body["data"]}
    assert {"gpt-image-1.5", "nano2", "sora-2", "veo-fast"} <= ids
    assert all(item["object"] == "model" for item in body["data"])


def test_image_generation_returns_base64_and_maps_request(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    with _client(tmp_path, backend) as client:
        response = client.post(
            "/v1/images/generations",
            headers=AUTH,
            json={
                "prompt": "paper city",
                "model": "gpt-image-2",
                "size": "1536x1024",
                "n": 2,
                "response_format": "b64_json",
            },
        )

    assert response.status_code == 200
    assert [base64.b64decode(item["b64_json"]) for item in response.json()["data"]] == [
        b"image-content",
        b"image-content",
    ]
    assert backend.image_calls[0]["model"] == "nano-pro"
    assert backend.image_calls[0]["aspect"] == "4:3"
    assert backend.image_calls[0]["n"] == 2


def test_invalid_payload_uses_openai_error_envelope(tmp_path: Path) -> None:
    with _client(tmp_path, _backend(tmp_path)) as client:
        response = client.post(
            "/v1/images/generations",
            headers=AUTH,
            json={"prompt": "x", "size": "not-a-size"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "size"
    assert response.json()["error"]["code"] == "invalid_request_error"


def test_backend_error_uses_openai_error_envelope(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    backend.image_error = BackendError(
        "slow down",
        status_code=429,
        error_type="rate_limit_error",
        code="rate_limit_exceeded",
    )
    with _client(tmp_path, backend) as client:
        response = client.post(
            "/v1/images/generations",
            headers=AUTH,
            json={"prompt": "x"},
        )

    assert response.status_code == 429
    assert response.json() == {
        "error": {
            "message": "slow down",
            "type": "rate_limit_error",
            "param": None,
            "code": "rate_limit_exceeded",
        }
    }


def test_image_url_is_signed_public_and_tamper_protected(tmp_path: Path) -> None:
    with _client(tmp_path, _backend(tmp_path), url_ttl_seconds=120) as client:
        created = client.post(
            "/v1/images/generations",
            headers=AUTH,
            json={"prompt": "x", "response_format": "url"},
        )
        url = created.json()["data"][0]["url"]
        downloaded = client.get(url)

        parts = urlsplit(url)
        query = parse_qs(parts.query)
        signature = query["signature"][0]
        query["signature"] = [signature[:-1] + ("0" if signature[-1] != "0" else "1")]
        tampered_url = urlunsplit(
            (parts.scheme, parts.netloc, parts.path, urlencode(query, doseq=True), parts.fragment)
        )
        tampered = client.get(tampered_url)

    assert created.status_code == 200
    assert API_KEY not in url
    assert str(tmp_path) not in url
    assert downloaded.status_code == 200
    assert downloaded.content == b"image-content"
    assert tampered.status_code == 403
    assert tampered.json()["error"]["code"] == "invalid_signature"


def test_image_url_expires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(tmp_path, _backend(tmp_path), url_ttl_seconds=60) as client:
        created = client.post(
            "/v1/images/generations",
            headers=AUTH,
            json={"prompt": "x", "response_format": "url"},
        )
        url = created.json()["data"][0]["url"]
        expires = int(parse_qs(urlsplit(url).query)["expires"][0])
        monkeypatch.setattr(app_module.time, "time", lambda: expires + 1)
        expired = client.get(url)

    assert expired.status_code == 403
    assert expired.json()["error"]["code"] == "url_expired"


def test_video_job_completes_and_content_can_be_downloaded(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    with _client(tmp_path, backend) as client:
        created = client.post(
            "/v1/videos",
            headers=AUTH,
            json={
                "prompt": "night market",
                "model": "sora-2",
                "size": "1280x720",
                "seconds": "8",
            },
        )
        video_id = created.json()["id"]
        current = created
        for _ in range(50):
            current = client.get(f"/v1/videos/{video_id}", headers=AUTH)
            if current.json()["status"] == "completed":
                break
            time.sleep(0.01)
        content = client.get(f"/v1/videos/{video_id}/content", headers=AUTH)

    assert created.status_code in {200, 202}
    assert current.json()["status"] == "completed"
    assert content.status_code == 200
    assert content.content == b"video-content"
    assert backend.video_calls[0]["model"] == "veo-fast"
    assert backend.video_calls[0]["aspect"] == "16:9"


def test_video_content_rejects_unavailable_sdk_variants(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    with _client(tmp_path, backend) as client:
        created = client.post("/v1/videos", headers=AUTH, json={"prompt": "x"})
        video_id = created.json()["id"]
        completed = _wait_for_video(client, video_id)
        video = client.get(
            f"/v1/videos/{video_id}/content",
            headers=AUTH,
            params={"variant": "video"},
        )
        thumbnail = client.get(
            f"/v1/videos/{video_id}/content",
            headers=AUTH,
            params={"variant": "thumbnail"},
        )

    assert completed.json()["status"] == "completed"
    assert video.status_code == 200
    assert video.content == b"video-content"
    assert thumbnail.status_code == 400
    assert thumbnail.json()["error"]["param"] == "variant"
    assert thumbnail.json()["error"]["code"] == "unsupported_parameter"


def test_square_video_is_rejected_as_size_error(tmp_path: Path) -> None:
    with _client(tmp_path, _backend(tmp_path)) as client:
        response = client.post(
            "/v1/videos",
            headers=AUTH,
            json={"prompt": "x", "size": "1024x1024"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "size"


def test_sdk_multipart_video_is_accepted(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    with _client(tmp_path, backend) as client:
        created = client.post(
            "/v1/videos",
            headers=AUTH,
            files={
                "prompt": (None, "x"),
                "model": (None, "sora-2"),
                "seconds": (None, "8"),
                "size": (None, "1280x720"),
            },
        )
        video_id = created.json()["id"]
        current = created
        for _ in range(50):
            current = client.get(f"/v1/videos/{video_id}", headers=AUTH)
            if current.json()["status"] == "completed":
                break
            time.sleep(0.01)

    assert created.status_code == 200
    assert current.json()["status"] == "completed"
    assert backend.video_calls[0]["seconds"] == 8
    assert backend.video_calls[0]["initial_frame"] is None


def test_multipart_input_reference_maps_to_i2v_and_is_removed(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    with _client(tmp_path, backend) as client:
        created = client.post(
            "/v1/videos",
            headers=AUTH,
            data={"prompt": "animate this"},
            files={"input_reference": ("reference.png", b"image", "image/png")},
        )
        video_id = created.json()["id"]
        current = created
        for _ in range(50):
            current = client.get(f"/v1/videos/{video_id}", headers=AUTH)
            if current.json()["status"] == "completed":
                break
            time.sleep(0.01)

    uploaded_path = Path(backend.video_calls[0]["initial_frame"])
    assert created.status_code == 200
    assert current.json()["status"] == "completed"
    assert backend.video_calls[0]["mode"] == "i2v"
    assert uploaded_path.name.startswith("input_")
    assert not uploaded_path.exists()


def test_multipart_input_reference_honors_size_limit(tmp_path: Path) -> None:
    with _client(tmp_path, _backend(tmp_path), max_upload_bytes=4) as client:
        response = client.post(
            "/v1/videos",
            headers=AUTH,
            data={"prompt": "x"},
            files={"input_reference": ("reference.png", b"12345", "image/png")},
        )

    assert response.status_code == 413
    assert response.json()["error"]["param"] == "input_reference"
    assert response.json()["error"]["code"] == "file_too_large"


def test_multipart_body_is_rejected_from_content_length_before_parsing(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    body = b"--boundary--\r\n"
    with _client(tmp_path, backend, max_upload_bytes=4) as client:
        response = client.post(
            "/v1/videos",
            headers={
                **AUTH,
                "Content-Type": "multipart/form-data; boundary=boundary",
                "Content-Length": str(2 * 1024 * 1024 + 5),
            },
            content=body,
        )

    assert response.status_code == 413
    assert response.headers["x-should-retry"] == "false"
    assert response.json()["error"]["param"] == "input_reference"
    assert response.json()["error"]["code"] == "file_too_large"
    assert backend.video_calls == []


def test_image_idempotency_replays_exact_response_and_rejects_conflict(
    tmp_path: Path,
) -> None:
    backend = _backend(tmp_path)
    headers = {**AUTH, "Idempotency-Key": "image-request-1"}
    payload = {
        "prompt": "a paper harbor",
        "model": "gpt-image-1.5",
        "response_format": "b64_json",
    }

    with _client(tmp_path, backend) as client:
        first = client.post("/v1/images/generations", headers=headers, json=payload)
        replay = client.post("/v1/images/generations", headers=headers, json=payload)
        conflict = client.post(
            "/v1/images/generations",
            headers=headers,
            json={**payload, "prompt": "a different harbor"},
        )

    assert first.status_code == 200
    assert replay.status_code == 200
    assert replay.json() == first.json()
    assert len(backend.image_calls) == 1
    assert conflict.status_code == 409
    assert conflict.headers["x-should-retry"] == "false"
    assert conflict.json()["error"]["code"] == "idempotency_key_conflict"
    assert len(backend.image_calls) == 1


def test_video_idempotency_reuses_job_without_second_generation(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    headers = {**AUTH, "Idempotency-Key": "video-request-1"}
    payload = {
        "prompt": "a train crossing the desert",
        "model": "sora-2",
        "size": "1280x720",
        "seconds": "4",
    }

    with _client(tmp_path, backend) as client:
        first = client.post("/v1/videos", headers=headers, json=payload)
        first_id = first.json()["id"]
        completed = _wait_for_video(client, first_id)
        replay = client.post("/v1/videos", headers=headers, json=payload)

    assert first.status_code == 200
    assert completed.json()["status"] == "completed"
    assert replay.status_code == 200
    assert replay.json()["id"] == first_id
    assert replay.json()["status"] == "completed"
    assert len(backend.video_calls) == 1


@pytest.mark.parametrize(
    ("endpoint", "payload", "call_attribute"),
    [
        ("/v1/images/generations", {"prompt": "retry image"}, "image_calls"),
        ("/v1/videos", {"prompt": "retry video"}, "video_calls"),
    ],
)
def test_automatic_generation_retry_without_idempotency_key_is_blocked(
    tmp_path: Path,
    endpoint: str,
    payload: dict[str, str],
    call_attribute: str,
) -> None:
    backend = _backend(tmp_path)
    headers = {**AUTH, "x-stainless-retry-count": "1"}

    with _client(tmp_path, backend) as client:
        response = client.post(endpoint, headers=headers, json=payload)

    assert response.status_code == 409
    assert response.headers["x-should-retry"] == "false"
    assert response.json()["error"]["code"] == "automatic_retry_blocked"
    assert getattr(backend, call_attribute) == []


def test_stored_requests_hash_sensitive_generation_inputs(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    store = JobStore(tmp_path / "jobs.db")
    application = create_app(
        OpenAICompatSettings(api_key=API_KEY, profile="private-server-profile"),
        backend=backend,
        store=store,
    )
    image_prompt = "confidential image prompt"
    video_prompt = "confidential video prompt"
    image_headers = {**AUTH, "Idempotency-Key": "redacted-image"}
    video_headers = {**AUTH, "Idempotency-Key": "redacted-video"}

    with TestClient(application) as client:
        image_response = client.post(
            "/v1/images/generations",
            headers=image_headers,
            json={"prompt": image_prompt},
        )
        video_response = client.post(
            "/v1/videos",
            headers=video_headers,
            data={"prompt": video_prompt},
            files={"input_reference": ("private.png", b"private-image", "image/png")},
        )
        video_id = video_response.json()["id"]
        completed = _wait_for_video(client, video_id)

        image_record = store.list(kind="image")[0]
        video_record = store.get(video_id)
        assert video_record is not None
        uploaded_path = Path(backend.video_calls[0]["initial_frame"])

        assert image_response.status_code == 200
        assert completed.json()["status"] == "completed"
        assert (
            image_record.request["prompt_sha256"]
            == hashlib.sha256(image_prompt.encode()).hexdigest()
        )
        assert (
            video_record.request["prompt_sha256"]
            == hashlib.sha256(video_prompt.encode()).hexdigest()
        )
        assert (
            video_record.request["input_reference_sha256"]
            == hashlib.sha256(b"private-image").hexdigest()
        )
        for request_data, raw_prompt in (
            (image_record.request, image_prompt),
            (video_record.request, video_prompt),
        ):
            serialized = repr(request_data)
            assert raw_prompt not in serialized
            assert "private-server-profile" not in serialized
            assert str(uploaded_path) not in serialized
            assert "profile" not in request_data
            assert "prompt" not in request_data
            assert "initial_frame" not in request_data


@pytest.mark.parametrize("field", ["profile", "initial_frame"])
def test_video_rejects_caller_selected_profile_and_local_paths(
    tmp_path: Path,
    field: str,
) -> None:
    backend = _backend(tmp_path)

    with _client(tmp_path, backend) as client:
        response = client.post(
            "/v1/videos",
            headers=AUTH,
            json={"prompt": "x", field: "C:/server/private-file.png"},
        )

    assert response.status_code == 400
    assert response.headers["x-should-retry"] == "false"
    assert response.json()["error"]["param"] == field
    assert response.json()["error"]["code"] == "unsafe_parameter"
    assert backend.video_calls == []


def test_deleting_completed_video_removes_asset_and_record(tmp_path: Path) -> None:
    backend = _backend(tmp_path)

    with _client(tmp_path, backend) as client:
        created = client.post("/v1/videos", headers=AUTH, json={"prompt": "delete me"})
        video_id = created.json()["id"]
        completed = _wait_for_video(client, video_id)
        deleted = client.delete(f"/v1/videos/{video_id}", headers=AUTH)
        retrieved = client.get(f"/v1/videos/{video_id}", headers=AUTH)

    assert completed.json()["status"] == "completed"
    assert deleted.status_code == 200
    assert deleted.json() == {"id": video_id, "object": "video.deleted", "deleted": True}
    assert not backend.video_path.exists()
    assert retrieved.status_code == 404
    assert retrieved.json()["error"]["code"] == "video_not_found"


def test_startup_removes_only_proxy_owned_stale_uploads(tmp_path: Path) -> None:
    upload_dir = tmp_path / "openai_uploads"
    upload_dir.mkdir()
    abandoned = upload_dir / "input_abandoned.png"
    wrong_suffix = upload_dir / "input_keep.txt"
    unrelated = upload_dir / "user-reference.png"
    abandoned.write_bytes(b"stale")
    wrong_suffix.write_bytes(b"keep")
    unrelated.write_bytes(b"keep")

    with _client(tmp_path, _backend(tmp_path)) as client:
        assert client.get("/health/live").status_code == 200
        assert not abandoned.exists()
        assert wrong_suffix.exists()
        assert unrelated.exists()


def test_cli_serve_requires_api_key() -> None:
    result = CliRunner().invoke(
        cli_module.main,
        ["serve"],
        env={"GFLOW_OPENAI_API_KEY": "   "},
    )

    assert result.exit_code != 0
    assert "GFLOW_OPENAI_API_KEY" in result.output


def test_cli_serve_uses_documented_environment_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}
    state_db = tmp_path / "state.db"

    monkeypatch.setattr(
        cli_module,
        "GFlowBackend",
        lambda profile: captured.setdefault("backend_profile", profile),
    )
    monkeypatch.setattr(
        cli_module,
        "JobStore",
        lambda path: captured.setdefault("store_path", path),
    )

    def fake_create_app(settings: OpenAICompatSettings, **kwargs: Any) -> object:
        captured["settings"] = settings
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(cli_module, "create_app", fake_create_app)
    monkeypatch.setattr(
        cli_module.uvicorn,
        "run",
        lambda application, **kwargs: captured.update(application=application, uvicorn=kwargs),
    )

    result = CliRunner().invoke(
        cli_module.main,
        ["serve"],
        env={
            "GFLOW_OPENAI_API_KEY": API_KEY,
            "GFLOW_OPENAI_PROFILE": "server",
            "GFLOW_OPENAI_STATE_DB": str(state_db),
        },
    )

    assert result.exit_code == 0, result.output
    assert captured["backend_profile"] == "server"
    assert captured["store_path"] == state_db
    settings = captured["settings"]
    assert isinstance(settings, OpenAICompatSettings)
    assert settings.profile == "server"
    assert captured["uvicorn"] == {"host": "127.0.0.1", "port": 8000, "workers": 1}
