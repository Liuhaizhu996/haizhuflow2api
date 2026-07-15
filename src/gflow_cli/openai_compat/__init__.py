"""OpenAI-compatible proxy contracts and persistence."""

from gflow_cli.openai_compat.schemas import (
    IMAGE_MODEL_IDS,
    VIDEO_MODEL_IDS,
    ErrorEnvelope,
    ImageGenerationRequest,
    OpenAIError,
    OpenAIErrorEnvelope,
    VideoGenerationRequest,
    VideoResource,
    image_size_to_aspect,
    resolve_image_model,
    resolve_video_model,
    video_size_to_aspect,
)
from gflow_cli.openai_compat.store import JobRecord, JobStore

__all__ = [
    "IMAGE_MODEL_IDS",
    "VIDEO_MODEL_IDS",
    "ErrorEnvelope",
    "ImageGenerationRequest",
    "JobRecord",
    "JobStore",
    "OpenAIError",
    "OpenAIErrorEnvelope",
    "VideoGenerationRequest",
    "VideoResource",
    "image_size_to_aspect",
    "resolve_image_model",
    "resolve_video_model",
    "video_size_to_aspect",
]
