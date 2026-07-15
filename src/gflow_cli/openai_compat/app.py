"""FastAPI application exposing gflow through an OpenAI-compatible API."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import structlog
from fastapi import APIRouter, Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError
from starlette.datastructures import Headers, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gflow_cli.openai_compat.backend import BackendError, GeneratedAsset, GFlowBackend
from gflow_cli.openai_compat.schemas import (
    IMAGE_MODEL_IDS,
    VIDEO_MODEL_IDS,
    ImageGenerationRequest,
    VideoGenerationRequest,
    VideoResource,
    image_size_to_aspect,
    resolve_image_model,
    resolve_video_model,
    video_size_to_aspect,
)
from gflow_cli.openai_compat.store import JobRecord, JobStore

logger = structlog.get_logger()

_MULTIPART_OVERHEAD_BYTES = 2 * 1024 * 1024
_MULTIPART_FIELD_BYTES = 64 * 1024


class _RequestBodyTooLargeError(OSError):
    """Internal signal raised before Starlette can spool an oversized body."""


class _MultipartBodyLimitMiddleware:
    """Bound video multipart bodies even when transfer encoding is chunked."""

    def __init__(self, app: ASGIApp, *, max_upload_bytes: int) -> None:
        self.app = app
        self.max_upload_bytes = max_upload_bytes
        self.max_body_bytes = max_upload_bytes + _MULTIPART_OVERHEAD_BYTES

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        if (
            scope.get("method") != "POST"
            or scope.get("path") != "/v1/videos"
            or not headers.get("content-type", "").lower().startswith("multipart/form-data")
        ):
            await self.app(scope, receive, send)
            return

        raw_content_length = headers.get("content-length")
        if raw_content_length is not None:
            try:
                content_length = int(raw_content_length)
            except ValueError:
                content_length = -1
            if content_length < 0:
                response = _invalid_content_length_response()
                await response(scope, receive, send)
                return
            if content_length > self.max_body_bytes:
                response = _multipart_too_large_response(self.max_upload_bytes)
                await response(scope, receive, send)
                return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                body = cast("bytes", message.get("body", b""))
                received += len(body)
                if received > self.max_body_bytes:
                    raise _RequestBodyTooLargeError
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _RequestBodyTooLargeError:
            response = _multipart_too_large_response(self.max_upload_bytes)
            await response(scope, receive, send)


class GenerationBackend(Protocol):
    async def ready(self) -> bool: ...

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
    ) -> list[GeneratedAsset]: ...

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
    ) -> GeneratedAsset: ...


@dataclass(frozen=True, slots=True)
class OpenAICompatSettings:
    """Runtime settings supplied by the CLI or an embedding application."""

    api_key: str
    profile: str = "default"
    public_base_url: str | None = None
    url_ttl_seconds: int = 3600
    max_upload_bytes: int = 20 * 1024 * 1024

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("api_key must not be empty")
        if self.url_ttl_seconds <= 0:
            raise ValueError("url_ttl_seconds must be positive")
        if self.max_upload_bytes <= 0:
            raise ValueError("max_upload_bytes must be positive")


class OpenAIHTTPError(Exception):
    """An error response with OpenAI's standard envelope."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.param = param
        self.code = code
        self.headers = headers


def _multipart_too_large_response(max_upload_bytes: int) -> JSONResponse:
    return JSONResponse(
        status_code=413,
        headers={"x-should-retry": "false"},
        content={
            "error": {
                "message": f"input_reference exceeds the {max_upload_bytes}-byte limit.",
                "type": "invalid_request_error",
                "param": "input_reference",
                "code": "file_too_large",
            }
        },
    )


def _invalid_content_length_response() -> JSONResponse:
    return JSONResponse(
        status_code=400,
        headers={"x-should-retry": "false"},
        content={
            "error": {
                "message": "Content-Length must be a non-negative integer.",
                "type": "invalid_request_error",
                "param": "Content-Length",
                "code": "invalid_header",
            }
        },
    )


_MODEL_IDS = tuple(dict.fromkeys((*IMAGE_MODEL_IDS, *VIDEO_MODEL_IDS)))


def create_app(
    settings: OpenAICompatSettings,
    backend: GenerationBackend | None = None,
    store: JobStore | None = None,
) -> FastAPI:
    """Build an isolated proxy application with injectable dependencies."""
    if backend is None:
        backend = GFlowBackend(settings.profile)
    if store is None:
        raise ValueError("store is required")

    started_at = int(time.time())

    video_tasks: dict[str, asyncio.Task[None]] = {}
    generation_lock = asyncio.Lock()
    idempotency_lock = asyncio.Lock()
    upload_dir = store.path.parent / "openai_uploads"

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        stale_uploads = _cleanup_stale_uploads(upload_dir)
        if stale_uploads:
            logger.info("openai_compat.stale_uploads_removed", count=stale_uploads)
        interrupted = store.mark_interrupted()
        if interrupted:
            logger.info("openai_compat.jobs_recovered", count=interrupted)
        yield
        tasks = list(video_tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        store.close()

    app = FastAPI(
        title="gflow OpenAI-compatible API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        _MultipartBodyLimitMiddleware,
        max_upload_bytes=settings.max_upload_bytes,
    )
    app.state.settings = settings
    app.state.backend = backend
    app.state.store = store
    app.state.video_tasks = video_tasks

    def error_response(error: OpenAIHTTPError) -> JSONResponse:
        return JSONResponse(
            status_code=error.status_code,
            headers={**(error.headers or {}), "x-should-retry": "false"},
            content={
                "error": {
                    "message": error.message,
                    "type": error.error_type,
                    "param": error.param,
                    "code": error.code,
                }
            },
        )

    @app.exception_handler(OpenAIHTTPError)
    async def _handle_openai_error(_request: Request, exc: OpenAIHTTPError) -> JSONResponse:
        return error_response(exc)

    @app.exception_handler(BackendError)
    async def _handle_backend_error(_request: Request, exc: BackendError) -> JSONResponse:
        return error_response(
            OpenAIHTTPError(
                exc.status_code,
                str(exc),
                error_type=exc.error_type,
                param=exc.param,
                code=exc.code,
            )
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = cast("list[dict[str, Any]]", exc.errors())
        first = errors[0] if errors else {}
        message: object = first.get("msg", "Invalid request")
        location = cast("tuple[str | int, ...]", first.get("loc", ()))
        param_parts = [str(part) for part in location if part not in {"body", "query", "path"}]
        param = ".".join(param_parts) or None
        return error_response(
            OpenAIHTTPError(
                400,
                str(message),
                param=param,
                code="invalid_request_error",
            )
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return error_response(
            OpenAIHTTPError(
                exc.status_code,
                exc.detail,
                code="not_found" if exc.status_code == 404 else "http_error",
            )
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "openai_compat.unhandled_error",
            path=request.url.path,
            exception_type=type(exc).__name__,
        )
        return error_response(
            OpenAIHTTPError(
                500,
                "An internal server error occurred.",
                error_type="api_error",
                code="internal_error",
            )
        )

    def valid_authorization(request: Request) -> bool:
        authorization = request.headers.get("authorization", "")
        scheme, separator, token = authorization.partition(" ")
        presented = token.strip() if separator and scheme.lower() == "bearer" else ""
        return hmac.compare_digest(presented.encode("utf-8"), settings.api_key.encode("utf-8"))

    def authentication_error() -> OpenAIHTTPError:
        return OpenAIHTTPError(
            401,
            "Invalid authentication credentials.",
            error_type="authentication_error",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    async def authorize(request: Request) -> None:
        if not valid_authorization(request):
            raise authentication_error()

    @app.get("/health/live")
    async def _health_live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def _health_ready() -> JSONResponse:
        try:
            ready = await backend.ready()
        except Exception as exc:
            logger.warning("openai_compat.readiness_failed", exception_type=type(exc).__name__)
            ready = False
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ready" if ready else "not_ready"},
        )

    api = APIRouter(prefix="/v1", dependencies=[Depends(authorize)])

    def model_object(model_id: str) -> dict[str, Any]:
        return {
            "id": model_id,
            "object": "model",
            "created": started_at,
            "owned_by": "gflow-cli",
        }

    @api.get("/models")
    async def _list_models() -> dict[str, Any]:
        return {"object": "list", "data": [model_object(model_id) for model_id in _MODEL_IDS]}

    @api.get("/models/{model_id}")
    async def _retrieve_model(model_id: str) -> dict[str, Any]:
        if model_id not in _MODEL_IDS:
            raise OpenAIHTTPError(
                404,
                f"The model '{model_id}' does not exist.",
                param="model",
                code="model_not_found",
            )
        return model_object(model_id)

    @api.post("/images/generations")
    async def _generate_images(payload: ImageGenerationRequest, request: Request) -> dict[str, Any]:
        idempotency_key_hash, request_hash = _idempotency_context(
            request,
            payload.model_dump(mode="json"),
        )
        try:
            provider_model = resolve_image_model(payload.model)
        except ValueError as exc:
            raise OpenAIHTTPError(400, str(exc), param="model", code="invalid_value") from exc
        try:
            aspect = image_size_to_aspect(payload.size)
        except ValueError as exc:
            raise OpenAIHTTPError(400, str(exc), param="size", code="invalid_value") from exc

        record: JobRecord | None = None
        existing: JobRecord | None = None
        if idempotency_key_hash is not None:
            async with idempotency_lock:
                existing = store.find_by_idempotency_key(
                    kind="image",
                    key_hash=idempotency_key_hash,
                )
                if existing is None:
                    record = store.create(
                        kind="image",
                        model=payload.model,
                        request=_stored_image_request(
                            payload,
                            idempotency_key_hash=idempotency_key_hash,
                            request_hash=request_hash,
                        ),
                    )
                    record = store.update(record.id, status="in_progress")
            if existing is not None:
                _assert_matching_idempotency(existing, request_hash)
                return _stored_image_response(
                    existing,
                    response_format=payload.response_format,
                    request=request,
                    settings=settings,
                )

        try:
            async with generation_lock:
                assets = await backend.generate_images(
                    prompt=payload.prompt,
                    model=provider_model,
                    aspect=aspect,
                    n=payload.n,
                    profile=None,
                    project=payload.project,
                    reference_images=None,
                    ui_mode=payload.ui_mode,
                )
        except BackendError as exc:
            if record is not None:
                store.update(record.id, status="failed", error=_backend_error_object(exc))
            raise
        except Exception:
            if record is not None:
                store.update(record.id, status="failed", error=_internal_error_object())
            raise

        if record is not None:
            record = store.update(
                record.id,
                status="completed",
                result={"files": [str(asset.path) for asset in assets]},
            )
            return _stored_image_response(
                record,
                response_format=payload.response_format,
                request=request,
                settings=settings,
            )

        created = int(time.time())
        if payload.response_format == "b64_json":
            data = [
                {"b64_json": base64.b64encode(asset.path.read_bytes()).decode("ascii")}
                for asset in assets
            ]
            return {"created": created, "data": data}

        record = store.create(
            kind="image",
            model=payload.model,
            request=_stored_image_request(
                payload,
                idempotency_key_hash=None,
                request_hash=request_hash,
            ),
        )
        record = store.update(
            record.id,
            status="completed",
            progress=100,
            result={"files": [str(asset.path) for asset in assets]},
        )
        return _stored_image_response(
            record,
            response_format=payload.response_format,
            request=request,
            settings=settings,
        )

    @app.get("/v1/images/{job_id}/content")
    async def _image_content(
        job_id: str,
        index: int = Query(ge=0),
        expires: int = Query(ge=0),
        signature: str = Query(pattern=r"^[0-9a-fA-F]{64}$"),
    ) -> FileResponse:
        expected = _image_signature(
            job_id=job_id,
            index=index,
            expires=expires,
            api_key=settings.api_key,
        )
        if not hmac.compare_digest(signature.encode(), expected.encode()):
            raise OpenAIHTTPError(
                403,
                "The signed image URL is invalid.",
                error_type="authentication_error",
                code="invalid_signature",
            )
        if expires < int(time.time()):
            raise OpenAIHTTPError(
                403,
                "The signed image URL has expired.",
                error_type="authentication_error",
                code="url_expired",
            )
        record = store.get(job_id)
        if record is None or record.kind != "image":
            raise _job_not_found(job_id)
        result = record.result or {}
        raw_files = result.get("files")
        files = cast("list[object]", raw_files) if isinstance(raw_files, list) else []
        raw_path = files[index] if index < len(files) else None
        if not isinstance(raw_path, str):
            raise OpenAIHTTPError(
                404,
                "The requested image output does not exist.",
                param="index",
                code="output_not_found",
            )
        path = Path(raw_path)
        if not path.is_file():
            raise OpenAIHTTPError(
                404,
                "The requested image output is no longer available.",
                code="output_not_found",
            )
        return FileResponse(path)

    @api.post("/videos", response_model=VideoResource)
    async def _create_video(request: Request) -> VideoResource:
        payload, uploaded_input, input_reference_hash = await _parse_video_request(
            request,
            upload_dir=upload_dir,
            max_upload_bytes=settings.max_upload_bytes,
        )
        record: JobRecord | None = None
        try:
            canonical_request = _canonical_video_request(
                payload,
                input_reference_hash=input_reference_hash,
            )
            idempotency_key_hash, request_hash = _idempotency_context(
                request,
                canonical_request,
            )
            provider_model = resolve_video_model(payload.model)
            aspect = video_size_to_aspect(payload.size)
            existing: JobRecord | None = None
            if idempotency_key_hash is not None:
                async with idempotency_lock:
                    existing = store.find_by_idempotency_key(
                        kind="video",
                        key_hash=idempotency_key_hash,
                    )
                    if existing is None:
                        record = store.create(
                            kind="video",
                            model=payload.model,
                            request=_stored_video_request(
                                payload,
                                input_reference_hash=input_reference_hash,
                                idempotency_key_hash=idempotency_key_hash,
                                request_hash=request_hash,
                            ),
                        )
            else:
                record = store.create(
                    kind="video",
                    model=payload.model,
                    request=_stored_video_request(
                        payload,
                        input_reference_hash=input_reference_hash,
                        idempotency_key_hash=None,
                        request_hash=request_hash,
                    ),
                )

            if existing is not None:
                _assert_matching_idempotency(existing, request_hash)
                _remove_uploaded_input(uploaded_input)
                return _video_resource(existing)
        except Exception:
            _remove_uploaded_input(uploaded_input)
            raise
        if record is None:
            _remove_uploaded_input(uploaded_input)
            raise RuntimeError("video job creation did not produce a record")

        async def run_video() -> None:
            try:
                async with generation_lock:
                    store.update(record.id, status="in_progress", progress=10)
                    asset = await backend.generate_video(
                        prompt=payload.prompt,
                        model=provider_model,
                        aspect=aspect,
                        seconds=payload.seconds,
                        profile=None,
                        project=payload.project,
                        mode=payload.mode,
                        initial_frame=payload.initial_frame,
                        end_frame=payload.end_frame,
                        reference_images=payload.reference_images,
                    )
                store.update(
                    record.id,
                    status="completed",
                    progress=100,
                    result={"path": str(asset.path), "media_id": asset.media_id},
                )
            except asyncio.CancelledError:
                raise
            except BackendError as exc:
                store.update(
                    record.id,
                    status="failed",
                    error=_backend_error_object(exc),
                )
            except Exception as exc:
                logger.exception(
                    "openai_compat.video_job_failed",
                    job_id=record.id,
                    exception_type=type(exc).__name__,
                )
                store.update(
                    record.id,
                    status="failed",
                    error=_internal_error_object(message="Video generation failed."),
                )
            finally:
                _remove_uploaded_input(uploaded_input)

        task = asyncio.create_task(run_video(), name=f"gflow-video-{record.id}")
        video_tasks[record.id] = task
        task.add_done_callback(lambda _task, job_id=record.id: video_tasks.pop(job_id, None))
        return _video_resource(record)

    @api.get("/videos")
    async def _list_videos(
        limit: int = Query(20, ge=1, le=100),
        order: Literal["asc", "desc"] = "desc",
        after: str | None = None,
    ) -> dict[str, Any]:
        records, has_more = store.page(
            kind="video",
            limit=limit,
            order=order,
            after=after,
        )
        data = [_video_resource(item).model_dump(mode="json") for item in records]
        return {
            "object": "list",
            "data": data,
            "first_id": records[0].id if records else None,
            "last_id": records[-1].id if records else None,
            "has_more": has_more,
        }

    @api.get("/videos/{video_id}", response_model=VideoResource)
    async def _retrieve_video(video_id: str) -> VideoResource:
        return _video_resource(_get_video(store, video_id))

    @api.delete("/videos/{video_id}")
    async def _delete_video(video_id: str) -> dict[str, Any]:
        record = _get_video(store, video_id)
        if record.status not in {"completed", "failed"}:
            raise OpenAIHTTPError(
                409,
                "Only completed or failed videos can be deleted.",
                code="video_not_terminal",
            )
        if record.status == "completed":
            result = record.result or {}
            raw_path = result.get("path")
            if isinstance(raw_path, str):
                try:
                    Path(raw_path).unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning(
                        "openai_compat.video_delete_failed",
                        job_id=video_id,
                        exception_type=type(exc).__name__,
                    )
                    raise OpenAIHTTPError(
                        500,
                        "The stored video file could not be deleted.",
                        error_type="api_error",
                        code="asset_delete_failed",
                    ) from exc
        store.delete(video_id)
        return {"id": video_id, "object": "video.deleted", "deleted": True}

    @api.get("/videos/{video_id}/content")
    async def _video_content(
        video_id: str,
        variant: str | None = Query(default=None),
    ) -> FileResponse:
        if variant not in {None, "video"}:
            raise OpenAIHTTPError(
                400,
                "Only the video content variant is available.",
                param="variant",
                code="unsupported_parameter",
            )
        record = _get_video(store, video_id)
        if record.status != "completed":
            raise OpenAIHTTPError(
                409,
                "Video content is only available after generation completes.",
                code="video_not_completed",
            )
        result = record.result or {}
        raw_path = result.get("path")
        if not isinstance(raw_path, str) or not Path(raw_path).is_file():
            raise OpenAIHTTPError(
                404,
                "The video output is no longer available.",
                code="output_not_found",
            )
        path = Path(raw_path)
        return FileResponse(path, media_type="video/mp4", filename=path.name)

    # FastAPI registers these nested callables through decorators at runtime;
    # keeping an explicit reference also makes that use visible to static analysis.
    _ = (
        _handle_openai_error,
        _handle_backend_error,
        _handle_validation_error,
        _handle_http_error,
        _handle_unexpected_error,
        _health_live,
        _health_ready,
        _list_models,
        _retrieve_model,
        _generate_images,
        _image_content,
        _create_video,
        _list_videos,
        _retrieve_video,
        _delete_video,
        _video_content,
    )
    app.include_router(api)
    return app


_VIDEO_FORM_FIELDS = (
    "prompt",
    "model",
    "seconds",
    "size",
    "quality",
    "project",
)
_UNSAFE_VIDEO_FIELDS = frozenset(
    {"profile", "mode", "initial_frame", "end_frame", "reference_images"}
)
_INPUT_SUFFIX_BY_TYPE = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}
_INPUT_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})


async def _parse_video_request(
    request: Request,
    *,
    upload_dir: Path,
    max_upload_bytes: int,
) -> tuple[VideoGenerationRequest, Path | None, str | None]:
    """Accept both JSON and the multipart body emitted by the official SDK."""
    content_type = request.headers.get("content-type", "").lower()
    uploaded_input: Path | None = None
    input_reference_hash: str | None = None
    try:
        if content_type.startswith("multipart/form-data"):
            form = await request.form(
                max_files=1,
                max_fields=20,
                max_part_size=_MULTIPART_FIELD_BYTES,
            )
            values: dict[str, object] = {}
            for field in _UNSAFE_VIDEO_FIELDS:
                if form.getlist(field):
                    raise _unsafe_local_reference(field)
            for field in _VIDEO_FORM_FIELDS:
                value = form.get(field)
                if value is not None:
                    values[field] = value if isinstance(value, str) else "<upload>"

            input_reference = form.get("input_reference")
            if isinstance(input_reference, UploadFile):
                uploaded_input, input_reference_hash = await _save_input_reference(
                    input_reference,
                    upload_dir=upload_dir,
                    max_upload_bytes=max_upload_bytes,
                )
                values["mode"] = "i2v"
                values["initial_frame"] = str(uploaded_input)
            elif input_reference not in {None, ""}:
                raise OpenAIHTTPError(
                    400,
                    "Only an uploaded image file is supported for input_reference.",
                    param="input_reference",
                    code="unsupported_parameter",
                )

            allowed_fields = {*_VIDEO_FORM_FIELDS, "input_reference"}
            for field in form:
                if field not in allowed_fields:
                    values[field] = "<unsupported>"
        elif content_type.startswith("application/json") or "+json" in content_type:
            try:
                raw_body: object = await request.json()
            except json.JSONDecodeError as exc:
                raise OpenAIHTTPError(
                    400,
                    "The request body is not valid JSON.",
                    code="invalid_json",
                ) from exc
            if not isinstance(raw_body, dict):
                raise OpenAIHTTPError(
                    400,
                    "The request body must be a JSON object.",
                    code="invalid_request_error",
                )
            values = cast("dict[str, object]", raw_body)
            for field in _UNSAFE_VIDEO_FIELDS:
                if field in values:
                    raise _unsafe_local_reference(field)
        else:
            raise OpenAIHTTPError(
                415,
                "Use application/json or multipart/form-data for video creation.",
                code="unsupported_content_type",
            )

        try:
            payload = VideoGenerationRequest.model_validate(values)
        except ValidationError as exc:
            raise _request_model_error(exc) from exc
        return payload, uploaded_input, input_reference_hash
    except Exception:
        _remove_uploaded_input(uploaded_input)
        raise


async def _save_input_reference(
    upload: UploadFile,
    *,
    upload_dir: Path,
    max_upload_bytes: int,
) -> tuple[Path, str]:
    content_type = (upload.content_type or "").partition(";")[0].strip().lower()
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in _INPUT_SUFFIXES:
        suffix = _INPUT_SUFFIX_BY_TYPE.get(content_type, "")
    if not suffix:
        await upload.close()
        raise OpenAIHTTPError(
            400,
            "input_reference must be a PNG, JPEG, or WebP image.",
            param="input_reference",
            code="unsupported_file_type",
        )

    upload_dir.mkdir(parents=True, exist_ok=True)
    path = upload_dir / f"input_{uuid.uuid4().hex}{suffix}"
    size = 0
    digest = hashlib.sha256()
    try:
        with path.open("xb") as output:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > max_upload_bytes:
                    raise OpenAIHTTPError(
                        413,
                        f"input_reference exceeds the {max_upload_bytes}-byte limit.",
                        param="input_reference",
                        code="file_too_large",
                    )
                output.write(chunk)
                digest.update(chunk)
        if size == 0:
            raise OpenAIHTTPError(
                400,
                "input_reference must not be empty.",
                param="input_reference",
                code="invalid_file",
            )
        return path, digest.hexdigest()
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def _request_model_error(exc: ValidationError) -> OpenAIHTTPError:
    errors = cast("list[dict[str, Any]]", exc.errors())
    first = errors[0] if errors else {}
    message = str(first.get("msg", "Invalid request"))
    location = cast("tuple[str | int, ...]", first.get("loc", ()))
    param = ".".join(str(part) for part in location) or None
    return OpenAIHTTPError(
        400,
        message,
        param=param,
        code="invalid_request_error",
    )


def _idempotency_context(
    request: Request,
    canonical_body: dict[str, Any],
) -> tuple[str | None, str]:
    """Hash an optional idempotency key and block unsafe automatic retries."""
    encoded_body = json.dumps(
        canonical_body,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    request_hash = hashlib.sha256(encoded_body).hexdigest()

    raw_retry_count = request.headers.get("x-stainless-retry-count")
    retry_count = 0
    if raw_retry_count is not None:
        try:
            retry_count = int(raw_retry_count)
        except ValueError as exc:
            raise OpenAIHTTPError(
                400,
                "x-stainless-retry-count must be a non-negative integer.",
                param="x-stainless-retry-count",
                code="invalid_retry_header",
            ) from exc
        if retry_count < 0:
            raise OpenAIHTTPError(
                400,
                "x-stainless-retry-count must be a non-negative integer.",
                param="x-stainless-retry-count",
                code="invalid_retry_header",
            )

    raw_key = request.headers.get("idempotency-key")
    if raw_key is None:
        if retry_count > 0:
            raise OpenAIHTTPError(
                409,
                "An automatic generation retry was blocked because it had no Idempotency-Key.",
                error_type="conflict_error",
                code="automatic_retry_blocked",
            )
        return None, request_hash

    if (
        not raw_key
        or raw_key != raw_key.strip()
        or len(raw_key.encode("utf-8")) > 255
        or any(ord(character) < 0x20 or ord(character) == 0x7F for character in raw_key)
    ):
        raise OpenAIHTTPError(
            400,
            "Idempotency-Key must contain 1 to 255 printable bytes without surrounding spaces.",
            param="Idempotency-Key",
            code="invalid_idempotency_key",
        )
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest(), request_hash


def _canonical_video_request(
    payload: VideoGenerationRequest,
    *,
    input_reference_hash: str | None,
) -> dict[str, Any]:
    request_data: dict[str, Any] = {
        "prompt": payload.prompt,
        "model": payload.model,
        "seconds": payload.seconds,
        "size": payload.size,
        "quality": payload.quality,
        "project": payload.project,
        "mode": payload.mode,
    }
    if input_reference_hash is not None:
        request_data["input_reference_sha256"] = input_reference_hash
    return request_data


def _stored_image_request(
    payload: ImageGenerationRequest,
    *,
    idempotency_key_hash: str | None,
    request_hash: str,
) -> dict[str, object]:
    stored: dict[str, object] = {
        "prompt_sha256": hashlib.sha256(payload.prompt.encode("utf-8")).hexdigest(),
        "request_hash": request_hash,
        "n": payload.n,
        "size": payload.size,
        "response_format": payload.response_format,
    }
    if payload.ui_mode is not None:
        stored["ui_mode"] = payload.ui_mode
    if idempotency_key_hash is not None:
        stored["idempotency_key_hash"] = idempotency_key_hash
    return stored


def _stored_video_request(
    payload: VideoGenerationRequest,
    *,
    input_reference_hash: str | None,
    idempotency_key_hash: str | None,
    request_hash: str,
) -> dict[str, object]:
    stored: dict[str, object] = {
        "prompt_sha256": hashlib.sha256(payload.prompt.encode("utf-8")).hexdigest(),
        "request_hash": request_hash,
        "size": payload.size,
        "seconds": payload.seconds,
        "quality": payload.quality,
        "mode": payload.mode,
    }
    if input_reference_hash is not None:
        stored["input_reference_sha256"] = input_reference_hash
    if idempotency_key_hash is not None:
        stored["idempotency_key_hash"] = idempotency_key_hash
    return stored


def _assert_matching_idempotency(record: JobRecord, request_hash: str) -> None:
    stored_hash = record.request.get("request_hash")
    if not isinstance(stored_hash, str) or not hmac.compare_digest(
        stored_hash.encode("ascii"),
        request_hash.encode("ascii"),
    ):
        raise OpenAIHTTPError(
            409,
            "The Idempotency-Key was already used with a different request.",
            error_type="conflict_error",
            param="Idempotency-Key",
            code="idempotency_key_conflict",
        )


def _backend_error_object(exc: BackendError) -> dict[str, object]:
    return {
        "message": str(exc),
        "type": exc.error_type,
        "param": exc.param,
        "code": exc.code,
        "status_code": exc.status_code,
    }


def _internal_error_object(
    *, message: str = "An internal server error occurred."
) -> dict[str, object]:
    return {
        "message": message,
        "type": "api_error",
        "param": None,
        "code": "internal_error",
        "status_code": 500,
    }


def _public_error_object(error: dict[str, object] | None) -> dict[str, object] | None:
    if error is None:
        return None
    raw_message = error.get("message")
    raw_type = error.get("type")
    raw_param = error.get("param")
    raw_code = error.get("code")
    return {
        "message": raw_message if isinstance(raw_message, str) else "Generation failed.",
        "type": raw_type if isinstance(raw_type, str) else "api_error",
        "param": raw_param if isinstance(raw_param, str) else None,
        "code": raw_code if isinstance(raw_code, str) else None,
    }


def _stored_image_response(
    record: JobRecord,
    *,
    response_format: Literal["url", "b64_json"],
    request: Request,
    settings: OpenAICompatSettings,
) -> dict[str, Any]:
    if record.status == "failed":
        error = record.error or _internal_error_object(message="Image generation failed.")
        public_error = _public_error_object(error)
        assert public_error is not None
        raw_status = error.get("status_code")
        status_code = raw_status if isinstance(raw_status, int) and 400 <= raw_status < 600 else 500
        raise OpenAIHTTPError(
            status_code,
            cast("str", public_error["message"]),
            error_type=cast("str", public_error["type"]),
            param=cast("str | None", public_error["param"]),
            code=cast("str | None", public_error["code"]),
        )
    if record.status != "completed":
        raise OpenAIHTTPError(
            409,
            "A request with this Idempotency-Key is still in progress.",
            error_type="conflict_error",
            param="Idempotency-Key",
            code="idempotency_in_progress",
        )

    result = record.result or {}
    raw_files = result.get("files")
    files = cast("list[object]", raw_files) if isinstance(raw_files, list) else []
    paths = [Path(raw_path) for raw_path in files if isinstance(raw_path, str)]
    if len(paths) != len(files) or not paths:
        raise OpenAIHTTPError(
            500,
            "The stored image result is invalid.",
            error_type="api_error",
            code="invalid_stored_output",
        )
    if not all(path.is_file() for path in paths):
        raise OpenAIHTTPError(
            404,
            "One or more image outputs are no longer available.",
            code="output_not_found",
        )

    if response_format == "b64_json":
        return {
            "created": record.created_at,
            "data": [
                {"b64_json": base64.b64encode(path.read_bytes()).decode("ascii")} for path in paths
            ],
        }

    base_url = (settings.public_base_url or str(request.base_url)).rstrip("/")
    expires = int(time.time()) + settings.url_ttl_seconds
    return {
        "created": record.created_at,
        "data": [
            {
                "url": _signed_image_url(
                    base_url=base_url,
                    job_id=record.id,
                    index=index,
                    expires=expires,
                    api_key=settings.api_key,
                )
            }
            for index, _path in enumerate(paths)
        ],
    }


def _unsafe_local_reference(param: str) -> OpenAIHTTPError:
    return OpenAIHTTPError(
        400,
        f"{param} cannot select server-local profiles or file paths.",
        param=param,
        code="unsafe_parameter",
    )


def _remove_uploaded_input(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning(
            "openai_compat.input_cleanup_failed",
            exception_type=type(exc).__name__,
        )


def _cleanup_stale_uploads(upload_dir: Path) -> int:
    """Remove only proxy-owned input files left by an unclean shutdown."""
    if not upload_dir.is_dir():
        return 0
    removed = 0
    for path in upload_dir.iterdir():
        if not path.is_file() or not path.name.startswith("input_"):
            continue
        if path.suffix.lower() not in _INPUT_SUFFIXES:
            continue
        try:
            path.unlink()
            removed += 1
        except OSError as exc:
            logger.warning(
                "openai_compat.stale_upload_cleanup_failed",
                exception_type=type(exc).__name__,
            )
    return removed


def _job_not_found(job_id: str) -> OpenAIHTTPError:
    return OpenAIHTTPError(
        404,
        f"No job with id '{job_id}' was found.",
        code="not_found",
    )


def _image_signature(*, job_id: str, index: int, expires: int, api_key: str) -> str:
    message = f"{job_id}:{index}:{expires}".encode()
    return hmac.new(api_key.encode(), message, hashlib.sha256).hexdigest()


def _signed_image_url(*, base_url: str, job_id: str, index: int, expires: int, api_key: str) -> str:
    signature = _image_signature(
        job_id=job_id,
        index=index,
        expires=expires,
        api_key=api_key,
    )
    return (
        f"{base_url}/v1/images/{job_id}/content"
        f"?index={index}&expires={expires}&signature={signature}"
    )


def _get_video(store: JobStore, video_id: str) -> JobRecord:
    record = store.get(video_id)
    if record is None or record.kind != "video":
        raise OpenAIHTTPError(
            404,
            f"No video with id '{video_id}' was found.",
            code="video_not_found",
        )
    return record


def _video_resource(record: JobRecord) -> VideoResource:
    request_data = record.request
    return VideoResource.model_validate(
        {
            "id": record.id,
            "model": record.model,
            "status": record.status,
            "progress": record.progress,
            "created_at": record.created_at,
            "size": request_data.get("size", "720x1280"),
            "seconds": str(request_data.get("seconds", 4)),
            "quality": request_data.get("quality", "standard"),
            "error": _public_error_object(record.error),
        }
    )


__all__ = ["GenerationBackend", "OpenAICompatSettings", "create_app"]
