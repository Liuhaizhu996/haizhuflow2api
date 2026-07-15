from __future__ import annotations

import pytest
from pydantic import ValidationError

from gflow_cli.openai_compat.schemas import (
    ErrorEnvelope,
    ImageGenerationRequest,
    OpenAIError,
    VideoGenerationRequest,
    VideoResource,
    image_size_to_aspect,
    resolve_image_model,
    resolve_video_model,
    video_size_to_aspect,
)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-image-1", "image4"),
        ("gpt-image-1.5", "nano2"),
        ("gpt-image-2", "nano-pro"),
        ("dall-e-3", "image4"),
        ("image4", "image4"),
        ("nano2", "nano2"),
        ("nano-pro", "nano-pro"),
    ],
)
def test_resolve_image_model(model: str, expected: str) -> None:
    assert resolve_image_model(model) == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("sora-2", "veo-fast"),
        ("sora-2-pro", "veo-quality"),
        ("omni-flash", "omni-flash"),
        ("veo-lite", "veo-lite"),
        ("veo-fast", "veo-fast"),
        ("veo-quality", "veo-quality"),
        ("veo-lite-lp", "veo-lite-lp"),
    ],
)
def test_resolve_video_model(model: str, expected: str) -> None:
    assert resolve_video_model(model) == expected


def test_unknown_models_fail_closed() -> None:
    with pytest.raises(ValueError, match="Unsupported image model"):
        resolve_image_model("future-image")
    with pytest.raises(ValueError, match="Unsupported video model"):
        resolve_video_model("future-video")


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ("1024x1024", "1:1"),
        ("1792x1024", "16:9"),
        ("1024x1792", "9:16"),
        ("1536x1024", "4:3"),
        ("1024x1536", "3:4"),
        ("16:9", "16:9"),
    ],
)
def test_image_size_to_nearest_supported_aspect(size: str, expected: str) -> None:
    assert image_size_to_aspect(size) == expected


@pytest.mark.parametrize(
    ("size", "expected"),
    [("1280x720", "16:9"), ("720x1280", "9:16"), ("16:9", "16:9")],
)
def test_video_size_to_orientation(size: str, expected: str) -> None:
    assert video_size_to_aspect(size) == expected


@pytest.mark.parametrize("size", ["1024x1024", "1:1", "auto", "0x720", "abc"])
def test_video_size_rejects_square_or_invalid_values(size: str) -> None:
    with pytest.raises(ValueError):
        video_size_to_aspect(size)


def test_image_request_defaults_and_extensions() -> None:
    request = ImageGenerationRequest(
        prompt="A lighthouse in winter",
        project="project-id",
        ui_mode="classic",
    )

    assert request.model == "gpt-image-1.5"
    assert request.n == 1
    assert request.size == "1024x1024"
    assert request.response_format == "b64_json"
    assert request.project == "project-id"
    assert request.ui_mode == "classic"
    assert request.gflow_model == "nano2"
    assert request.gflow_aspect == "1:1"


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": "ok", "n": 0},
        {"prompt": "ok", "n": 5},
        {"prompt": "ok", "model": "unknown"},
        {"prompt": "ok", "size": "auto"},
        {"prompt": "ok", "response_format": "bytes"},
    ],
)
def test_image_request_rejects_invalid_inputs(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ImageGenerationRequest.model_validate(payload)


def test_video_request_defaults_and_extensions() -> None:
    request = VideoGenerationRequest(
        prompt="Camera pushes through the fog",
        project="project-id",
    )

    assert request.model == "sora-2"
    assert request.seconds == 4
    assert request.size == "720x1280"
    assert request.quality == "standard"
    assert request.mode == "t2v"
    assert request.gflow_model == "veo-fast"
    assert request.gflow_aspect == "9:16"


def test_video_request_validates_mode_specific_references() -> None:
    image_to_video = VideoGenerationRequest(
        prompt="Animate it",
        mode="i2v",
        initial_frame="/data/reference.png",
    )
    reference_to_video = VideoGenerationRequest(
        prompt="Use these ingredients",
        mode="r2v",
        reference_images=["/data/one.png"],
    )

    assert image_to_video.initial_frame == "/data/reference.png"
    assert reference_to_video.reference_images == ["/data/one.png"]

    with pytest.raises(ValidationError, match="i2v mode requires"):
        VideoGenerationRequest(prompt="x", mode="i2v")
    with pytest.raises(ValidationError, match="r2v mode requires"):
        VideoGenerationRequest(prompt="x", mode="r2v")
    with pytest.raises(ValidationError, match="t2v mode does not accept"):
        VideoGenerationRequest(prompt="x", initial_frame="/data/reference.png")


@pytest.mark.parametrize("seconds", [4, 6, 8])
def test_video_request_accepts_supported_seconds(seconds: int) -> None:
    request = VideoGenerationRequest.model_validate({"prompt": "A quiet lake", "seconds": seconds})
    assert request.seconds == seconds


@pytest.mark.parametrize(("raw", "expected"), [("4", 4), ("6", 6), ("8", 8), ("10", 10)])
def test_video_request_normalizes_sdk_string_seconds(raw: str, expected: int) -> None:
    model = "omni-flash" if raw == "10" else "sora-2"
    request = VideoGenerationRequest.model_validate(
        {"prompt": "A quiet lake", "model": model, "seconds": raw}
    )
    assert request.seconds == expected


def test_video_request_allows_ten_seconds_only_for_omni() -> None:
    request = VideoGenerationRequest(prompt="A quiet lake", model="omni-flash", seconds=10)
    assert request.seconds == 10

    with pytest.raises(ValidationError, match="10 seconds is only supported"):
        VideoGenerationRequest(prompt="A quiet lake", model="sora-2", seconds=10)


@pytest.mark.parametrize("seconds", [0, 5, 9, 11])
def test_video_request_rejects_unsupported_seconds(seconds: int) -> None:
    with pytest.raises(ValidationError):
        VideoGenerationRequest.model_validate({"prompt": "A quiet lake", "seconds": seconds})


def test_video_resource_and_standard_error_envelope() -> None:
    error = OpenAIError(
        message="Generation failed",
        type="upstream_error",
        param=None,
        code="flow_failed",
    )
    resource = VideoResource(
        id="video_123",
        model="sora-2",
        status="failed",
        progress=42,
        created_at=1_700_000_000,
        size="1280x720",
        seconds="8",
        quality="standard",
        error=error,
    )
    envelope = ErrorEnvelope(error=error)

    assert resource.object == "video"
    assert resource.seconds == "8"
    assert resource.error is error
    assert envelope.model_dump() == {
        "error": {
            "message": "Generation failed",
            "type": "upstream_error",
            "param": None,
            "code": "flow_failed",
        }
    }


def test_video_resource_rejects_invalid_seconds_and_progress() -> None:
    base: dict[str, object] = {
        "id": "video_123",
        "model": "sora-2",
        "status": "queued",
        "created_at": 1_700_000_000,
        "size": "1280x720",
        "quality": "standard",
    }
    with pytest.raises(ValidationError):
        VideoResource.model_validate({**base, "progress": 101, "seconds": "8"})
    with pytest.raises(ValidationError):
        VideoResource.model_validate({**base, "progress": 0, "seconds": "12"})
    with pytest.raises(ValidationError, match="10 seconds is only supported"):
        VideoResource.model_validate({**base, "progress": 0, "seconds": "10"})

    omni = VideoResource.model_validate(
        {**base, "model": "omni-flash", "progress": 0, "seconds": "10"}
    )
    assert omni.seconds == "10"
