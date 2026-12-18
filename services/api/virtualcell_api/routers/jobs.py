"""Job endpoints: dispatch (Celery-compatible stub) + WebSocket event stream."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from ..auth import Principal, require_role
from ..deps import get_store
from ..jobs import BUS, encode_event, make_job_event
from ..store import ArtifactStore

router = APIRouter(tags=["jobs"])


class JobCreate(BaseModel):
    kind: str = Field(pattern="^(pipeline|al_simulation)$")
    seed: int = 13
    skip_sim: bool = False


@router.post("/jobs", status_code=202, operation_id="createJob")
async def create_job(
    payload: JobCreate,
    principal: Principal = Depends(require_role("admin")),
    store: ArtifactStore = Depends(get_store),
) -> dict:
    job_id = f"job_{uuid.uuid4().hex[:14]}"
    prov = store.provenance()
    BUS.publish(job_id, make_job_event(job_id, "queued", progress=0.0, message=f"{payload.kind} queued", provenance=prov))

    loop = asyncio.get_running_loop()
    app_store = store

    def _publish(evt: dict) -> None:
        loop.call_soon_threadsafe(BUS.publish, job_id, evt)

    def _worker() -> None:
        started = time.time()
        try:
            _publish(make_job_event(job_id, "started", progress=0.0, message=f"{payload.kind} started", provenance=prov))
            if payload.kind == "pipeline":
                from virtualcell_ml.config import PipelineConfig
                from virtualcell_ml.pipeline import run_all

                cfg = PipelineConfig.from_env()
                cfg.seed = int(payload.seed)
                summary = run_all(cfg, skip_sim=payload.skip_sim)
                app_store.reload()
            else:
                from virtualcell_ml.config import PipelineConfig
                from virtualcell_ml.pipeline import load_written_dataset, run_simulation_stage

                cfg = PipelineConfig.from_env()
                dataset = load_written_dataset(cfg)
                summary = run_simulation_stage(dataset, cfg)
                app_store.reload()
            _publish(
                make_job_event(
                    job_id,
                    "succeeded",
                    progress=1.0,
                    message=f"{payload.kind} finished in {time.time() - started:.1f}s",
                    payload=json.loads(json.dumps(summary, default=str)),
                    provenance=app_store.provenance(),
                )
            )
        except Exception as exc:  # pragma: no cover - surfaced over the WS
            _publish(
                make_job_event(
                    job_id,
                    "failed",
                    message=f"{type(exc).__name__}: {exc}",
                    provenance=prov,
                )
            )

    threading.Thread(target=_worker, name=f"vcell-{job_id}", daemon=True).start()
    return {
        "job_id": job_id,
        "kind": payload.kind,
        "status": "queued",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": principal.subject,
        "ws_url": f"/api/v1/jobs/{job_id}/events",
    }


@router.websocket("/jobs/{job_id}/events")
async def job_events(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    queue: asyncio.Queue = asyncio.Queue(maxsize=256)
    BUS.register(job_id, queue)
    prov = websocket.app.state.store.provenance()
    try:
        await websocket.send_text(
            encode_event(
                make_job_event(job_id, "connected", message="subscribed", provenance=prov)
            )
        )
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=15.0)
            except asyncio.TimeoutError:
                await websocket.send_text(
                    encode_event(make_job_event(job_id, "heartbeat", provenance=prov))
                )
                continue
            await websocket.send_text(encode_event(event))
            if event.get("type") in ("succeeded", "failed"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        BUS.unregister(job_id, queue)
