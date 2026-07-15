from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from gflow_cli.openai_compat.store import JobStore


def test_create_get_and_reopen_persists_job(tmp_path: Path) -> None:
    path = tmp_path / "openai_proxy.db"
    with JobStore(path) as store:
        created = store.create(
            job_id="video_123",
            kind="video",
            model="sora-2",
            request={"prompt": "雪山日出", "seconds": 8},
        )

        assert created.id == "video_123"
        assert created.status == "queued"
        assert created.progress == 0
        assert created.result is None
        assert created.error is None
        assert created.completed_at is None

    with JobStore(path) as reopened:
        assert reopened.get("video_123") == created


def test_create_generates_prefixed_id_when_omitted(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        image = store.create(kind="image", model="gpt-image-1.5", request={"prompt": "x"})
        video = store.create(kind="video", model="sora-2", request={"prompt": "y"})

    assert image.id.startswith("image_")
    assert video.id.startswith("video_")
    assert image.id != video.id


def test_update_completed_job_sets_result_progress_and_timestamp(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        store.create(
            job_id="image_123",
            kind="image",
            model="gpt-image-1.5",
            request={"prompt": "lake"},
        )
        running = store.update("image_123", status="in_progress", progress=15)
        completed = store.update(
            "image_123",
            status="completed",
            result={"local_path": "/data/image.png", "media_id": "media-1"},
        )

    assert running.status == "in_progress"
    assert running.progress == 15
    assert completed.status == "completed"
    assert completed.progress == 100
    assert completed.result == {"local_path": "/data/image.png", "media_id": "media-1"}
    assert completed.completed_at is not None
    assert completed.updated_at >= completed.created_at


def test_update_failed_job_persists_safe_error(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        store.create(
            job_id="video_123",
            kind="video",
            model="sora-2",
            request={"prompt": "lake"},
        )
        failed = store.update(
            "video_123",
            status="failed",
            error={"message": "upstream failed", "type": "upstream_error", "code": "flow"},
        )

    assert failed.status == "failed"
    assert failed.error == {
        "message": "upstream failed",
        "type": "upstream_error",
        "code": "flow",
    }
    assert failed.completed_at is not None


def test_list_filters_paginates_and_delete_is_idempotent(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        store.create(job_id="image_1", kind="image", model="nano2", request={"prompt": "1"})
        store.create(job_id="video_1", kind="video", model="sora-2", request={"prompt": "2"})
        store.create(job_id="video_2", kind="video", model="sora-2", request={"prompt": "3"})
        store.update("video_1", status="failed", error={"code": "failed"})

        assert [job.id for job in store.list(kind="video", limit=10)] == [
            "video_2",
            "video_1",
        ]
        assert [job.id for job in store.list(status="queued", limit=1, offset=1)] == ["image_1"]
        assert store.delete("video_2") is True
        assert store.delete("video_2") is False
        assert store.get("video_2") is None


def test_find_by_hashed_idempotency_key(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        expected = store.create(
            job_id="video_idempotent",
            kind="video",
            model="sora-2",
            request={"idempotency_key_hash": "abc", "request_hash": "body"},
        )
        store.create(
            job_id="video_other",
            kind="video",
            model="sora-2",
            request={"idempotency_key_hash": "def", "request_hash": "other"},
        )

        assert store.find_by_idempotency_key(kind="video", key_hash="abc") == expected
        assert store.find_by_idempotency_key(kind="image", key_hash="abc") is None


def test_keyset_page_supports_more_than_one_hundred_stable_rows(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        for index in range(125):
            store.create(
                job_id=f"video_{index:03d}",
                kind="video",
                model="sora-2",
                request={"index": index},
            )
        store.create(job_id="image_noise", kind="image", model="nano2", request={})

        first, first_has_more = store.page(kind="video", limit=50, order="desc")
        second, second_has_more = store.page(
            kind="video",
            limit=50,
            order="desc",
            after=first[-1].id,
        )
        third, third_has_more = store.page(
            kind="video",
            limit=50,
            order="desc",
            after=second[-1].id,
        )

    combined = [record.id for record in [*first, *second, *third]]
    assert combined == [f"video_{index:03d}" for index in reversed(range(125))]
    assert first_has_more is True
    assert second_has_more is True
    assert third_has_more is False


def test_keyset_page_ascending_status_filter_and_missing_cursor(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        for index in range(6):
            store.create(
                job_id=f"video_{index}",
                kind="video",
                model="sora-2",
                request={},
            )
        store.update("video_1", status="failed", error={"code": "failed"})
        store.update("video_4", status="failed", error={"code": "failed"})

        first, has_more = store.page(
            kind="video",
            status="queued",
            limit=2,
            order="asc",
        )
        second, second_has_more = store.page(
            kind="video",
            status="queued",
            limit=2,
            order="asc",
            after=first[-1].id,
        )
        missing, missing_has_more = store.page(
            kind="video",
            status="queued",
            limit=2,
            after="video_missing",
        )
        outside_filter, outside_filter_has_more = store.page(
            kind="video",
            status="queued",
            limit=2,
            after="video_1",
        )

    assert [record.id for record in first] == ["video_0", "video_2"]
    assert [record.id for record in second] == ["video_3", "video_5"]
    assert has_more is True
    assert second_has_more is False
    assert missing == []
    assert missing_has_more is False
    assert outside_filter == []
    assert outside_filter_has_more is False


def test_keyset_page_rejects_invalid_arguments(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        with pytest.raises(ValueError, match="limit"):
            store.page(kind="video", limit=0)
        with pytest.raises(ValueError, match="order"):
            store.page(kind="video", order="sideways")  # type: ignore[arg-type]


def test_mark_interrupted_fails_active_jobs_only(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        store.create(job_id="queued", kind="video", model="sora-2", request={"prompt": "q"})
        store.create(job_id="running", kind="video", model="sora-2", request={"prompt": "r"})
        store.create(job_id="done", kind="video", model="sora-2", request={"prompt": "d"})
        store.update("running", status="in_progress", progress=20)
        store.update("done", status="completed", result={"local_path": "/data/done.mp4"})

        assert store.mark_interrupted() == 2
        queued = store.get("queued")
        running = store.get("running")
        done = store.get("done")

    assert queued is not None and queued.status == "failed"
    assert running is not None and running.status == "failed"
    assert queued.error is not None and queued.error["code"] == "server_restart"
    assert running.error is not None and running.error["code"] == "server_restart"
    assert done is not None and done.status == "completed"


def test_json_is_parameterized_unicode_safe_and_rejects_nan(tmp_path: Path) -> None:
    path = tmp_path / "openai_proxy.db"
    hostile_id = "video_'; DROP TABLE jobs; --"
    with JobStore(path) as store:
        job = store.create(
            job_id=hostile_id,
            kind="video",
            model="sora-2",
            request={"prompt": "你好 🌊", "nested": {"quote": "' OR 1=1"}},
        )
        assert store.get(hostile_id) == job
        with pytest.raises(ValueError, match="valid JSON"):
            store.create(
                job_id="bad_json",
                kind="image",
                model="nano2",
                request={"value": float("nan")},
            )

    conn = sqlite3.connect(path)
    try:
        raw = conn.execute("SELECT request_json FROM jobs WHERE id = ?", (hostile_id,)).fetchone()
        assert raw is not None
        assert json.loads(raw[0])["prompt"] == "你好 🌊"
        assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
    finally:
        conn.close()


def test_wal_and_thread_safe_creates(tmp_path: Path) -> None:
    path = tmp_path / "openai_proxy.db"
    with JobStore(path) as store:

        def create(index: int) -> str:
            return store.create(
                job_id=f"image_{index}",
                kind="image",
                model="nano2",
                request={"prompt": str(index)},
            ).id

        with ThreadPoolExecutor(max_workers=8) as pool:
            assert len(set(pool.map(create, range(32)))) == 32
        assert len(store.list(limit=100)) == 32

    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        conn.close()


def test_store_rejects_invalid_arguments_and_duplicate_ids(tmp_path: Path) -> None:
    with JobStore(tmp_path / "openai_proxy.db") as store:
        store.create(job_id="same", kind="image", model="nano2", request={"prompt": "x"})
        with pytest.raises(ValueError, match="already exists"):
            store.create(job_id="same", kind="image", model="nano2", request={"prompt": "x"})
        with pytest.raises(ValueError, match="progress"):
            store.update("same", progress=101)
        with pytest.raises(KeyError):
            store.update("missing", status="failed")
        with pytest.raises(ValueError, match="limit"):
            store.list(limit=0)
