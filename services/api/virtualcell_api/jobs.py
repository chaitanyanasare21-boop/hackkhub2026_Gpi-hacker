"""In-process job event bus backing ``WS /api/v1/jobs/{id}/events``.

Long-running training/evaluation jobs are dispatched through Celery when
``VCELL_USE_CELERY=true`` (see celery_app.py); progress events are published onto this bus
(and mirrored to Redis pub/sub by the Celery worker in multi-process deployments).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from .provenance import build_provenance


class JobEventBus:
    def __init__(self) -> None:
        self._queues: dict[str, list[asyncio.Queue]] = {}

    def register(self, job_id: str, queue: asyncio.Queue) -> None:
        self._queues.setdefault(job_id, []).append(queue)

    def unregister(self, job_id: str, queue: asyncio.Queue) -> None:
        bucket = self._queues.get(job_id, [])
        if queue in bucket:
            bucket.remove(queue)
        if not bucket and job_id in self._queues:
            del self._queues[job_id]

    def publish(self, job_id: str, event: dict[str, Any]) -> None:
        for queue in list(self._queues.get(job_id, [])):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:  # pragma: no cover - bounded queue guard
                pass


BUS = JobEventBus()


def make_job_event(
    job_id: str,
    type_: str,
    *,
    progress: float | None = None,
    message: str | None = None,
    payload: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "job_id": job_id,
        "type": type_,
        "provenance": provenance
        or build_provenance(dataset_version="none", model_checkpoint_hash="none", code_commit="dev"),
    }
    if progress is not None:
        event["progress"] = float(progress)
    if message is not None:
        event["message"] = message
    if payload is not None:
        event["payload"] = payload
    return event


def encode_event(event: dict[str, Any]) -> str:
    return json.dumps(event, separators=(",", ":"))
