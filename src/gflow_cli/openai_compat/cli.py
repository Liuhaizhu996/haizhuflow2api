"""Command-line entry point for the OpenAI-compatible proxy."""

from __future__ import annotations

import os
from pathlib import Path

import click
import uvicorn

from gflow_cli.config import get_settings
from gflow_cli.openai_compat.app import OpenAICompatSettings, create_app
from gflow_cli.openai_compat.backend import GFlowBackend
from gflow_cli.openai_compat.store import JobStore


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
def main() -> None:
    """Run and manage the gflow OpenAI-compatible gateway."""


@main.command("serve")
@click.option(
    "--host",
    envvar="GFLOW_OPENAI_HOST",
    default="127.0.0.1",
    show_default=True,
    help="Address to listen on. Use 0.0.0.0 inside a container.",
)
@click.option(
    "--port",
    envvar="GFLOW_OPENAI_PORT",
    type=click.IntRange(1, 65535),
    default=8000,
    show_default=True,
)
@click.option(
    "--profile",
    envvar=["GFLOW_OPENAI_PROFILE", "GFLOW_CLI_PROFILE"],
    default="default",
    show_default=True,
    help="Persisted gflow login profile to use.",
)
@click.option(
    "--data-path",
    envvar=["GFLOW_OPENAI_STATE_DB", "GFLOW_OPENAI_DATA_PATH"],
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="SQLite path used for persistent proxy jobs.",
)
@click.option(
    "--public-base-url",
    envvar="GFLOW_OPENAI_PUBLIC_BASE_URL",
    default=None,
    help="Public base URL used in image URL responses.",
)
@click.option(
    "--url-ttl-seconds",
    envvar="GFLOW_OPENAI_URL_TTL_SECONDS",
    type=click.IntRange(min=1),
    default=3600,
    show_default=True,
    help="Lifetime of signed image download URLs.",
)
@click.option(
    "--max-upload-bytes",
    envvar="GFLOW_OPENAI_MAX_UPLOAD_BYTES",
    type=click.IntRange(min=1),
    default=20 * 1024 * 1024,
    show_default=True,
    help="Maximum multipart input_reference size.",
)
def serve(
    host: str,
    port: int,
    profile: str,
    data_path: Path | None,
    public_base_url: str | None,
    url_ttl_seconds: int,
    max_upload_bytes: int,
) -> None:
    """Run gflow as an OpenAI-compatible HTTP API."""
    api_key = os.environ.get("GFLOW_OPENAI_API_KEY")
    if not api_key or not api_key.strip():
        raise click.ClickException("GFLOW_OPENAI_API_KEY must be set and non-empty")

    resolved_data_path = data_path or (get_settings().home / "openai_proxy.db")
    resolved_data_path.parent.mkdir(parents=True, exist_ok=True)
    settings = OpenAICompatSettings(
        api_key=api_key,
        profile=profile,
        public_base_url=public_base_url,
        url_ttl_seconds=url_ttl_seconds,
        max_upload_bytes=max_upload_bytes,
    )
    application = create_app(
        settings,
        backend=GFlowBackend(profile),
        store=JobStore(resolved_data_path),
    )
    uvicorn.run(application, host=host, port=port, workers=1)


__all__ = ["main", "serve"]
