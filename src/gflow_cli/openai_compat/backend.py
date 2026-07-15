"""In-process adapter from the OpenAI-compatible API to gflow tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from gflow_cli import auth, profile_store
from gflow_cli.mcp.tools import gflow_generate_image, gflow_generate_video


@dataclass(frozen=True, slots=True)
class GeneratedAsset:
    """A generated media file and the provider's optional media identifier."""

    path: Path
    media_id: str | None = None


class BackendError(RuntimeError):
    """A provider failure translated into an HTTP/OpenAI error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        error_type: str = "api_error",
        code: str = "gflow_backend_error",
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.param = param


class GFlowBackend:
    """Call gflow's existing async tools directly in the API process."""

    def __init__(self, profile: str = "default") -> None:
        self.profile = profile

    async def ready(self) -> bool:
        """Return whether the selected profile has a persisted browser session."""
        try:
            requested = None if self.profile == "default" else self.profile
            resolved = profile_store.resolve_profile(requested)
        except (profile_store.NoDefaultProfileError, profile_store.NoProfilesError):
            return False
        session = auth.status(resolved)
        return bool(session["exists"] and session["cookies_present"])

    async def generate_images(
        self,
        *,
        prompt: str,
        model: str,
        aspect: str,
        n: int,
        profile: str | None = None,
        project: str | None = None,
        reference_images: list[str] | None = None,
        ui_mode: str | None = None,
    ) -> list[GeneratedAsset]:
        """Generate ``n`` images serially, one provider call per image."""
        assets: list[GeneratedAsset] = []
        for _ in range(n):
            result = await gflow_generate_image(
                prompt=prompt,
                model=model,
                aspect=aspect,
                count=1,
                profile=profile or self.profile,
                project=project,
                reference_images=reference_images,
                ui_mode=ui_mode,
            )
            assets.append(_asset_from_result(result, media_kind="image"))
        return assets

    async def generate_video(
        self,
        *,
        prompt: str,
        model: str,
        aspect: str,
        seconds: int,
        profile: str | None = None,
        project: str | None = None,
        mode: str = "t2v",
        initial_frame: str | None = None,
        end_frame: str | None = None,
        reference_images: list[str] | None = None,
    ) -> GeneratedAsset:
        """Generate one video and return its validated local output path."""
        result = await gflow_generate_video(
            prompt=prompt,
            mode=mode,
            aspect=aspect,
            initial_frame=initial_frame,
            end_frame=end_frame,
            reference_images=reference_images,
            model=model,
            duration=seconds,
            count=1,
            profile=profile or self.profile,
            project=project,
        )
        return _asset_from_result(result, media_kind="video")


def _asset_from_result(result: dict[str, Any], *, media_kind: str) -> GeneratedAsset:
    status = result.get("status")
    if status != "completed":
        raise _error_from_result(result)

    files = result.get("files")
    if not isinstance(files, list) or not files or not isinstance(files[0], str):
        raise BackendError(
            f"gflow completed without a {media_kind} output file",
            code="invalid_backend_response",
        )
    path = Path(files[0]).resolve()
    if not path.is_file():
        raise BackendError(
            f"gflow returned a missing {media_kind} output file",
            code="missing_output_file",
        )
    raw_media_id = result.get("flow_media_id")
    media_id = raw_media_id if isinstance(raw_media_id, str) else None
    return GeneratedAsset(path=path, media_id=media_id)


def _error_from_result(result: dict[str, Any]) -> BackendError:
    status = result.get("status")
    raw_error = result.get("error")
    if status == "rate_limited":
        message = raw_error if isinstance(raw_error, str) else "gflow rate limit exceeded"
        return BackendError(
            message,
            status_code=429,
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
        )

    if isinstance(raw_error, dict):
        error_data = cast("dict[str, Any]", raw_error)
        raw_status = error_data.get("status")
        status_code = raw_status if isinstance(raw_status, int) and 400 <= raw_status < 600 else 502
        detail = error_data.get("detail")
        title = error_data.get("title")
        message = detail if isinstance(detail, str) else title
        if not isinstance(message, str):
            message = "gflow generation failed"
        error_type = "invalid_request_error" if status_code < 500 else "api_error"
        return BackendError(
            message,
            status_code=status_code,
            error_type=error_type,
            code="gflow_backend_error",
        )

    message = raw_error if isinstance(raw_error, str) else "gflow generation failed"
    return BackendError(message)


__all__ = ["BackendError", "GeneratedAsset", "GFlowBackend"]
