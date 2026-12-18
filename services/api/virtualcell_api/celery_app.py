"""Celery application for long-running ML jobs (train/evaluate pipeline, AL simulation).

Workers run in the ML service container (GPU access). Results land in the shared artifact
directory/object store; the API reads them from there.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from celery import Celery

from .config import get_settings

settings = get_settings()

celery_app = Celery(
    "virtualcell",
    broker=settings.redis_url,
    backend=settings.redis_url,
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    task_track_started=True,
    broker_connection_retry_on_startup=True,
)


@celery_app.task(name="virtualcell.train_and_evaluate")
def train_and_evaluate_task(seed: int = 13, skip_sim: bool = False) -> dict:
    """Run the deterministic ML pipeline end-to-end into the shared artifact directory."""
    from virtualcell_ml.config import PipelineConfig
    from virtualcell_ml.pipeline import run_all

    cfg = PipelineConfig.from_env()
    cfg.seed = int(seed)
    summary = run_all(cfg, skip_sim=skip_sim)
    return json.loads(json.dumps(summary, default=str))


@celery_app.task(name="virtualcell.al_simulation")
def al_simulation_task(seeds: int = 50, budget: int = 30, batch_size: int = 6) -> dict:
    from virtualcell_ml.config import PipelineConfig
    from virtualcell_ml.pipeline import load_written_dataset, run_simulation_stage

    cfg = PipelineConfig.from_env()
    dataset = load_written_dataset(cfg)
    result = run_simulation_stage(dataset, cfg, n_seeds=seeds, budget=budget, batch_size=batch_size)
    return {"dataset_version": result["dataset_version"], "n_seeds": result["n_seeds"]}


def enqueue_pipeline(seed: int = 13) -> dict:
    """Dispatch the pipeline task when Celery is enabled, else return instructions."""
    if not settings.use_celery:
        return {
            "dispatched": False,
            "reason": "VCELL_USE_CELERY is false; run `python -m virtualcell_ml.cli pipeline` in the ml container",
        }
    async_result = train_and_evaluate_task.delay(seed=seed)
    return {
        "dispatched": True,
        "job_id": async_result.id,
        "dispatched_at": datetime.now(timezone.utc).isoformat(),
    }
