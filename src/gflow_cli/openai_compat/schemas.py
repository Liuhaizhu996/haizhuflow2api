"""OpenAI-compatible request and response schemas for the proxy boundary.

The models intentionally preserve the OpenAI-facing model and size strings.  The
``gflow_model`` and ``gflow_aspect`` properties expose the validated values expected by
the existing gflow worker without leaking that translation into HTTP handlers.
"""

from __future__ import annotations

import math
import re
from types import MappingProxyType
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ImageResponseFormat = Literal["url", "b64_json"]
VideoQuality = Literal["standard", "high"]
VideoStatus = Literal["queued", "in_progress", "completed", "failed"]
VideoMode = Literal["t2v", "i2v", "r2v"]
UiMode = Literal["auto", "classic", "agentic"]

_IMAGE_MODEL_MAP = MappingProxyType(
    {
        "gpt-image-1": "image4",
        "gpt-image-1.5": "nano2",
        "gpt-image-2": "nano-pro",
        "dall-e-3": "image4",
        "image4": "image4",
        "nano2": "nano2",
        "nano-pro": "nano-pro",
    }
)
_VIDEO_MODEL_MAP = MappingProxyType(
    {
        "sora-2": "veo-fast",
        "sora-2-pro": "veo-quality",
        "omni-flash": "omni-flash",
        "veo-lite": "veo-lite",
        "veo-fast": "veo-fast",
        "veo-quality": "veo-quality",
        "veo-lite-lp": "veo-lite-lp",
    }
)

IMAGE_MODEL_IDS: tuple[str, ...] = tuple(_IMAGE_MODEL_MAP)
VIDEO_MODEL_IDS: tuple[str, ...] = tuple(_VIDEO_MODEL_MAP)

_IMAGE_ASPECTS: tuple[tuple[str, float], ...] = (
    ("1:1", 1.0),
    ("16:9", 16 / 9),
    ("9:16", 9 / 16),
    ("4:3", 4 / 3),
    ("3:4", 3 / 4),
)
_SIZE_RE = re.compile(r"^(?P<width>[1-9]\d*)[xX](?P<height>[1-9]\d*)$")
_RATIO_RE = re.compile(r"^(?P<width>[1-9]\d*):(?P<height>[1-9]\d*)$")


def resolve_image_model(model: str) -> str:
    """Translate an OpenAI image model id to a gflow CLI model alias."""
    normalized = model.strip()
    try:
        return _IMAGE_MODEL_MAP[normalized]
    except KeyError:
        supported = ", ".join(IMAGE_MODEL_IDS)
        raise ValueError(f"Unsupported image model {model!r}; choose from: {supported}") from None


def resolve_video_model(model: str) -> str:
    """Translate an OpenAI video model id to a gflow CLI model alias."""
    normalized = model.strip()
    try:
        return _VIDEO_MODEL_MAP[normalized]
    except KeyError:
        supported = ", ".join(VIDEO_MODEL_IDS)
        raise ValueError(f"Unsupported video model {model!r}; choose from: {supported}") from None


def _parse_ratio(size: str) -> float:
    normalized = size.strip()
    match = _SIZE_RE.fullmatch(normalized) or _RATIO_RE.fullmatch(normalized)
    if match is None:
        raise ValueError(f"Invalid size {size!r}; expected WIDTHxHEIGHT or a positive W:H ratio")
    width = int(match.group("width"))
    height = int(match.group("height"))
    return width / height


def image_size_to_aspect(size: str) -> str:
    """Map an OpenAI pixel size to the nearest aspect supported by gflow images."""
    ratio = _parse_ratio(size)
    # Log distance treats reciprocal portrait/landscape ratios symmetrically.
    return min(_IMAGE_ASPECTS, key=lambda item: abs(math.log(ratio / item[1])))[0]


def video_size_to_aspect(size: str) -> str:
    """Map an OpenAI video size to orientation; square video is unsupported."""
    ratio = _parse_ratio(size)
    if math.isclose(ratio, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Square video sizes are unsupported; use a landscape or portrait size")
    return "16:9" if ratio > 1 else "9:16"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImageGenerationRequest(_StrictModel):
    """OpenAI ``POST /v1/images/generations`` request plus gflow extensions."""

    prompt: str
    model: str = "gpt-image-1.5"
    n: int = Field(default=1, ge=1, le=4)
    size: str = "1024x1024"
    response_format: ImageResponseFormat = "b64_json"
    project: str | None = None
    ui_mode: UiMode | None = None

    @field_validator("prompt")
    @classmethod
    def _prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value

    @field_validator("model")
    @classmethod
    def _model_must_be_supported(cls, value: str) -> str:
        resolve_image_model(value)
        return value.strip()

    @field_validator("size")
    @classmethod
    def _size_must_be_supported(cls, value: str) -> str:
        image_size_to_aspect(value)
        return value.strip()

    @property
    def gflow_model(self) -> str:
        return resolve_image_model(self.model)

    @property
    def gflow_aspect(self) -> str:
        return image_size_to_aspect(self.size)


class VideoGenerationRequest(_StrictModel):
    """OpenAI ``POST /v1/videos`` request plus gflow media/profile extensions."""

    prompt: str
    model: str = "sora-2"
    seconds: Literal[4, 6, 8, 10] = 4
    size: str = "720x1280"
    quality: VideoQuality = "standard"
    project: str | None = None
    mode: VideoMode = "t2v"
    initial_frame: str | None = None
    end_frame: str | None = None
    reference_images: list[str] = Field(default_factory=list)

    @field_validator("prompt")
    @classmethod
    def _prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value

    @field_validator("model")
    @classmethod
    def _model_must_be_supported(cls, value: str) -> str:
        resolve_video_model(value)
        return value.strip()

    @field_validator("seconds", mode="before")
    @classmethod
    def _normalize_sdk_string_seconds(cls, value: object) -> object:
        if isinstance(value, str) and value in {"4", "6", "8", "10"}:
            return int(value)
        return value

    @field_validator("size")
    @classmethod
    def _size_must_be_supported(cls, value: str) -> str:
        video_size_to_aspect(value)
        return value.strip()

    @model_validator(mode="after")
    def _validate_video_combination(self) -> Self:
        if self.seconds == 10 and self.gflow_model != "omni-flash":
            raise ValueError("10 seconds is only supported by the omni-flash model")
        if self.mode == "i2v":
            if not self.initial_frame:
                raise ValueError("i2v mode requires initial_frame")
            if self.reference_images:
                raise ValueError("i2v mode does not accept reference_images")
        elif self.mode == "r2v":
            if not self.reference_images:
                raise ValueError("r2v mode requires reference_images")
            if self.initial_frame or self.end_frame:
                raise ValueError("r2v mode does not accept initial_frame or end_frame")
        elif self.initial_frame or self.end_frame or self.reference_images:
            raise ValueError("t2v mode does not accept image references")
        return self

    @property
    def gflow_model(self) -> str:
        return resolve_video_model(self.model)

    @property
    def gflow_aspect(self) -> str:
        return video_size_to_aspect(self.size)


class OpenAIError(_StrictModel):
    """The standard error object nested below the top-level ``error`` key."""

    message: str
    type: str
    param: str | None = None
    code: str | None = None


class ErrorEnvelope(_StrictModel):
    """Standard OpenAI-compatible error response body."""

    error: OpenAIError


class VideoResource(_StrictModel):
    """OpenAI-compatible asynchronous video resource."""

    id: str
    object: Literal["video"] = "video"
    model: str
    status: VideoStatus
    progress: int = Field(ge=0, le=100)
    created_at: int
    size: str
    seconds: Literal["4", "6", "8", "10"]
    quality: VideoQuality
    error: OpenAIError | None = None

    @field_validator("model")
    @classmethod
    def _model_must_be_supported(cls, value: str) -> str:
        resolve_video_model(value)
        return value.strip()

    @field_validator("size")
    @classmethod
    def _size_must_be_supported(cls, value: str) -> str:
        video_size_to_aspect(value)
        return value.strip()

    @model_validator(mode="after")
    def _ten_seconds_requires_omni(self) -> Self:
        if self.seconds == "10" and resolve_video_model(self.model) != "omni-flash":
            raise ValueError("10 seconds is only supported by the omni-flash model")
        return self


OpenAIErrorEnvelope = ErrorEnvelope


__all__ = [
    "IMAGE_MODEL_IDS",
    "VIDEO_MODEL_IDS",
    "ErrorEnvelope",
    "ImageGenerationRequest",
    "ImageResponseFormat",
    "OpenAIError",
    "OpenAIErrorEnvelope",
    "UiMode",
    "VideoGenerationRequest",
    "VideoMode",
    "VideoQuality",
    "VideoResource",
    "VideoStatus",
    "image_size_to_aspect",
    "resolve_image_model",
    "resolve_video_model",
    "video_size_to_aspect",
]
