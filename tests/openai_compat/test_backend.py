from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from gflow_cli.openai_compat import backend as backend_module
from gflow_cli.openai_compat.backend import BackendError, GFlowBackend


@pytest.mark.asyncio
async def test_images_use_serial_single_output_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    active = 0
    max_active = 0
    calls: list[dict[str, Any]] = []

    async def fake_generate_image(**kwargs: Any) -> dict[str, Any]:
        nonlocal active, max_active
        calls.append(kwargs)
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        output = tmp_path / f"image-{len(calls)}.png"
        output.write_bytes(b"png")
        active -= 1
        return {
            "status": "completed",
            "files": [str(output)],
            "flow_media_id": f"media-{len(calls)}",
        }

    monkeypatch.setattr(backend_module, "gflow_generate_image", fake_generate_image)
    backend = GFlowBackend("server")

    assets = await backend.generate_images(
        prompt="paper city",
        model="nano2",
        aspect="1:1",
        n=3,
        project="project-1",
    )

    assert len(assets) == 3
    assert max_active == 1
    assert [call["count"] for call in calls] == [1, 1, 1]
    assert all(call["profile"] == "server" for call in calls)
    assert all(call["project"] == "project-1" for call in calls)


@pytest.mark.asyncio
async def test_video_forwards_openai_mapping_to_gflow_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "video.mp4"
    output.write_bytes(b"video")
    captured: dict[str, Any] = {}

    async def fake_generate_video(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"status": "completed", "files": [str(output)]}

    monkeypatch.setattr(backend_module, "gflow_generate_video", fake_generate_video)

    asset = await GFlowBackend().generate_video(
        prompt="night market",
        model="veo-fast",
        aspect="16:9",
        seconds=8,
        profile="server",
    )

    assert asset.path == output.resolve()
    assert captured == {
        "prompt": "night market",
        "mode": "t2v",
        "aspect": "16:9",
        "initial_frame": None,
        "end_frame": None,
        "reference_images": None,
        "model": "veo-fast",
        "duration": 8,
        "count": 1,
        "profile": "server",
        "project": None,
    }


@pytest.mark.asyncio
async def test_rate_limit_is_translated(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_generate_image(**_kwargs: Any) -> dict[str, Any]:
        return {"status": "rate_limited", "error": "slow down"}

    monkeypatch.setattr(backend_module, "gflow_generate_image", fake_generate_image)

    with pytest.raises(BackendError) as caught:
        await GFlowBackend().generate_images(
            prompt="x",
            model="nano2",
            aspect="1:1",
            n=1,
        )

    assert caught.value.status_code == 429
    assert caught.value.error_type == "rate_limit_error"
    assert caught.value.code == "rate_limit_exceeded"


@pytest.mark.asyncio
async def test_completed_result_requires_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing.png"

    async def fake_generate_image(**_kwargs: Any) -> dict[str, Any]:
        return {"status": "completed", "files": [str(missing)]}

    monkeypatch.setattr(backend_module, "gflow_generate_image", fake_generate_image)

    with pytest.raises(BackendError, match="missing image") as caught:
        await GFlowBackend().generate_images(
            prompt="x",
            model="nano2",
            aspect="1:1",
            n=1,
        )

    assert caught.value.code == "missing_output_file"
