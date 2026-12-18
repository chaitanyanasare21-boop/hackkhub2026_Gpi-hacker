"""Active-learning run service: proposal rounds backed by the append-only budget ledger.

Every mutation appends ledger rows (audit requirement) and writes an audit-log entry.
Policy randomness is deterministic per (run.seed, round_index): rng_seed = seed + 1000*round + 7.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session
from virtualcell_ml.active.ledger import BudgetLedger, LedgerEntry, LedgerError
from virtualcell_ml.active.policies import CandidatePool, propose_batch

from .audit import isoformat_utc, write_audit
from .auth import Principal
from .db import ALLedgerRow, ALRoundRow, ALRunRow
from .schemas import ALRunCreate
from .store import ArtifactStore


class RunNotFound(LookupError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def rng_seed_for(seed: int, round_index: int) -> int:
    return int(seed) + 1000 * int(round_index) + 7


# ------------------------------------------------------------ row <-> dict


def run_to_dict(row: ALRunRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "dataset_id": row.dataset_id,
        "name": row.name,
        "objective": row.objective,
        "policy": row.policy,
        "budget": int(row.budget),
        "batch_size": int(row.batch_size),
        "turnaround_hours": float(row.turnaround_hours),
        "seed": int(row.seed),
        "status": row.status,
        "budget_spent": int(row.budget_spent),
        "budget_remaining": int(row.budget_remaining),
        "created_at": isoformat_utc(row.created_at),
        "created_by": row.created_by,
        "config": dict(row.config or {}),
    }


def round_to_dict(row: ALRoundRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "run_id": row.run_id,
        "round_index": int(row.round_index),
        "policy": row.policy,
        "objective": row.objective,
        "seed": int(row.seed),
        "config": dict(row.config or {}),
        "proposed": list(row.proposed or []),
        "budget_spent_after": int(row.budget_spent_after),
        "budget_remaining_after": int(row.budget_remaining_after),
        "created_at": isoformat_utc(row.created_at),
        "observed": bool(row.observed),
    }


def ledger_entries_to_dicts(rows: list[ALLedgerRow]) -> list[dict[str, Any]]:
    """DB ``seq`` is a global autoincrement; the ledger's seq is per-run 1..N."""
    out: list[dict[str, Any]] = []
    for i, row in enumerate(sorted(rows, key=lambda r: int(r.seq)), start=1):
        out.append(
            {
                "seq": i,
                "run_id": row.run_id,
                "timestamp": isoformat_utc(row.timestamp),
                "round_index": int(row.round_index),
                "policy": row.policy,
                "seed": int(row.seed),
                "event": row.event,
                "gene_id": int(row.gene_id),
                "symbol": row.symbol,
                "observed_effect_norm": None
                if row.observed_effect_norm is None
                else float(row.observed_effect_norm),
                "actor": row.actor,
            }
        )
    return out


# --------------------------------------------------------------- db helpers


def _get_run_row(session: Session, run_id: str) -> ALRunRow:
    row = session.get(ALRunRow, run_id)
    if row is None:
        raise RunNotFound(f"active-learning run {run_id!r} not found")
    return row


def _ledger_rows(session: Session, run_id: str) -> list[ALLedgerRow]:
    stmt = select(ALLedgerRow).where(ALLedgerRow.run_id == run_id).order_by(ALLedgerRow.seq.asc())
    return list(session.execute(stmt).scalars().all())


def _round_rows(session: Session, run_id: str) -> list[ALRoundRow]:
    stmt = (
        select(ALRoundRow)
        .where(ALRoundRow.run_id == run_id)
        .order_by(ALRoundRow.round_index.asc())
    )
    return list(session.execute(stmt).scalars().all())


def _replay_ledger(run: ALRunRow, rows: list[ALLedgerRow]) -> BudgetLedger:
    return BudgetLedger(
        run_id=run.id,
        budget=int(run.budget),
        batch_size=int(run.batch_size),
        entries=ledger_entries_to_dicts(rows),
    )


def _append_ledger_rows(
    session: Session,
    entries: list[LedgerEntry],
) -> None:
    for e in entries:
        session.add(
            ALLedgerRow(
                run_id=e.run_id,
                timestamp=datetime.fromisoformat(e.timestamp.replace("Z", "+00:00")),
                round_index=e.round_index,
                policy=e.policy,
                seed=e.seed,
                event=e.event,
                gene_id=e.gene_id,
                symbol=e.symbol,
                observed_effect_norm=e.observed_effect_norm,
                actor=e.actor,
            )
        )


def _refresh_run_budget(run: ALRunRow, ledger: BudgetLedger) -> None:
    run.budget_spent = ledger.spent
    run.budget_remaining = ledger.remaining
    if ledger.remaining <= 0:
        run.status = "closing" if ledger.pending_round is not None else "completed"
    else:
        run.status = "active"


# ------------------------------------------------------------------ service


def create_run(
    session: Session,
    store: ArtifactStore,
    principal: Principal,
    payload: ALRunCreate,
) -> dict[str, Any]:
    """Create a run after validating the dataset, policy and candidate pool."""
    ds = store.get_dataset(payload.dataset_id)
    model = store.get_model(store.default_model_id())
    candidates = store.al_candidates(ds.dataset_id, model.model_id, payload.candidate_symbols)
    n_pool = int(len(candidates["gene_ids"]))
    if n_pool < 1:
        raise LedgerError(
            "empty_candidate_pool",
            "no candidate targets match the requested candidate_symbols",
        )
    # The candidate pool caps the budget: the ledger can never propose a gene twice.
    effective_budget = min(int(payload.budget), n_pool)
    if effective_budget < 1:
        raise LedgerError("empty_candidate_pool", "candidate pool is empty")
    if payload.batch_size > effective_budget:
        raise LedgerError(
            "batch_too_large",
            f"batch_size {payload.batch_size} exceeds the candidate-limited budget {effective_budget}",
        )

    now = _now()
    run_id = _new_id("alr")
    config = {
        "dataset_version": ds.meta["dataset_version"],
        "model_id": model.model_id,
        "model_checkpoint_hash": model.info.get("checkpoint_hash", "none"),
        "code_commit": store.settings.code_commit,
        "candidate_pool_size": n_pool,
        "requested_budget": int(payload.budget),
        "candidate_symbols": list(payload.candidate_symbols) if payload.candidate_symbols else None,
        "rng_rule": "seed + 1000*round_index + 7",
        "ledger_invariants": "I1-I6",
    }
    row = ALRunRow(
        id=run_id,
        dataset_id=ds.dataset_id,
        name=(payload.name or f"{payload.policy} / {payload.objective} / budget {effective_budget}"),
        objective=payload.objective,
        policy=payload.policy,
        budget=effective_budget,
        batch_size=int(payload.batch_size),
        turnaround_hours=float(payload.turnaround_hours),
        seed=int(payload.seed),
        status="active",
        budget_spent=0,
        budget_remaining=effective_budget,
        created_at=now,
        created_by=principal.subject,
        config=config,
    )
    session.add(row)
    write_audit(
        session,
        actor=principal.subject,
        role=principal.role,
        action="al.run.created",
        resource_type="al_run",
        resource_id=run_id,
        detail={
            "dataset_id": ds.dataset_id,
            "objective": payload.objective,
            "policy": payload.policy,
            "budget": effective_budget,
            "batch_size": int(payload.batch_size),
            "seed": int(payload.seed),
            "candidate_pool_size": n_pool,
        },
    )
    session.commit()
    return {"run": run_to_dict(row), "rounds": []}


def list_runs(session: Session, dataset_id: str | None = None) -> list[dict[str, Any]]:
    stmt = select(ALRunRow).order_by(ALRunRow.created_at.desc())
    if dataset_id:
        stmt = stmt.where(ALRunRow.dataset_id == dataset_id)
    rows = session.execute(stmt).scalars().all()
    return [run_to_dict(r) for r in rows]


def get_run(session: Session, run_id: str) -> dict[str, Any]:
    row = _get_run_row(session, run_id)
    rounds = [round_to_dict(r) for r in _round_rows(session, run_id)]
    return {"run": run_to_dict(row), "rounds": rounds}


def get_ledger(session: Session, run_id: str) -> dict[str, Any]:
    _get_run_row(session, run_id)
    return {"run_id": run_id, "entries": ledger_entries_to_dicts(_ledger_rows(session, run_id))}


def propose_round(
    session: Session,
    store: ArtifactStore,
    principal: Principal,
    run_id: str,
) -> dict[str, Any]:
    run = _get_run_row(session, run_id)
    existing_rows = _ledger_rows(session, run_id)
    ledger = _replay_ledger(run, existing_rows)
    if ledger.remaining <= 0:
        raise LedgerError("budget_exhausted", f"run {run_id} has no remaining budget ({run.budget} spent)")

    round_index = ledger.last_round_index + 1
    rounds = _round_rows(session, run_id)
    if any(int(r.round_index) == round_index for r in rounds):
        raise LedgerError("round_exists", f"round {round_index} was already proposed")

    candidates = store.al_candidates(
        run.dataset_id,
        (run.config or {}).get("model_id"),
        (run.config or {}).get("candidate_symbols"),
    )
    pool = CandidatePool(
        gene_ids=candidates["gene_ids"],
        symbols=candidates["symbols"],
        communities=candidates["communities"],
        clusters=candidates["clusters"],
        effect_norm=candidates["effect_norm"],
        uncertainty=candidates["uncertainty"],
        embeddings=candidates["embeddings"],
        effect_sigma=candidates["effect_sigma"],
    )
    proposed_ids = ledger.proposed_gene_ids
    available_mask = np.array([int(g) not in proposed_ids for g in pool.gene_ids], dtype=bool)
    n_available = int(available_mask.sum())
    if n_available < 1:
        raise LedgerError("candidate_pool_exhausted", "all candidate targets have already been proposed")

    observed_ids = ledger.observed_gene_ids
    by_gene = candidates.get("embeddings_by_gene", {})
    obs_embeddings = [by_gene[g] for g in sorted(observed_ids) if g in by_gene]
    if obs_embeddings:
        pool.observed_embeddings = np.stack(obs_embeddings, axis=0)

    observed_effects = [
        float(e.observed_effect_norm)
        for e in ledger.entries
        if e.event == "observed" and e.observed_effect_norm is not None
    ]
    best_observed = max(observed_effects) if observed_effects else None

    k = min(int(run.batch_size), ledger.remaining, n_available)
    derived_seed = rng_seed_for(int(run.seed), round_index)
    rng = np.random.default_rng(derived_seed)
    proposals = propose_batch(
        policy=run.policy,
        objective=run.objective,
        pool=pool,
        k=k,
        round_index=round_index,
        rng=rng,
        available_mask=available_mask,
        best_observed=best_observed,
    )
    if not proposals:
        raise LedgerError("empty_batch", "policy returned no proposals")

    timestamp = _now()
    ts_iso = timestamp.isoformat(timespec="milliseconds")
    ledger_proposals = [
        {"gene_id": p.gene_id, "symbol": p.symbol, "candidate_index": p.candidate_index}
        for p in proposals
    ]
    new_entries = ledger.propose(
        round_index=round_index,
        policy=run.policy,
        seed=int(run.seed),
        proposals=ledger_proposals,
        actor=principal.subject,
        timestamp=ts_iso,
    )
    _append_ledger_rows(session, new_entries)

    items: list[dict[str, Any]] = []
    for p in proposals:
        idx = p.candidate_index
        items.append(
            {
                "gene_id": int(p.gene_id),
                "symbol": p.symbol,
                "score": float(p.score),
                "component": p.component,
                "cluster": int(pool.clusters[idx]),
                "community": int(pool.communities[idx]),
                "predicted_effect_norm": float(pool.effect_norm[idx]),
                "uncertainty": float(pool.uncertainty[idx]),
            }
        )
    components: dict[str, int] = {}
    for it in items:
        components[it["component"]] = components.get(it["component"], 0) + 1

    round_config = {
        "dataset_version": (run.config or {}).get("dataset_version"),
        "model_id": (run.config or {}).get("model_id"),
        "model_checkpoint_hash": (run.config or {}).get("model_checkpoint_hash"),
        "policy": run.policy,
        "objective": run.objective,
        "rng_seed": derived_seed,
        "run_seed": int(run.seed),
        "round_index": round_index,
        "k_requested": k,
        "k_proposed": len(items),
        "pool_size": int(len(pool.gene_ids)),
        "pool_available_before": n_available,
        "budget_remaining_before": int(ledger.remaining) + len(items),
        "best_observed_before": best_observed,
        "n_observed_before": len(observed_effects),
        "components": components,
    }
    round_row = ALRoundRow(
        id=_new_id("alrd"),
        run_id=run_id,
        round_index=round_index,
        policy=run.policy,
        objective=run.objective,
        seed=derived_seed,
        config=round_config,
        proposed=items,
        budget_spent_after=ledger.spent,
        budget_remaining_after=ledger.remaining,
        created_at=timestamp,
        observed=False,
    )
    session.add(round_row)
    _refresh_run_budget(run, ledger)
    write_audit(
        session,
        actor=principal.subject,
        role=principal.role,
        action="al.round.proposed",
        resource_type="al_run",
        resource_id=run_id,
        detail={
            "round_index": round_index,
            "policy": run.policy,
            "objective": run.objective,
            "rng_seed": derived_seed,
            "gene_ids": [it["gene_id"] for it in items],
            "symbols": [it["symbol"] for it in items],
            "components": components,
            "budget_spent_after": ledger.spent,
            "budget_remaining_after": ledger.remaining,
        },
    )
    session.commit()
    return {"run": run_to_dict(run), "round": round_to_dict(round_row)}


def submit_observations(
    session: Session,
    principal: Principal,
    run_id: str,
    round_index: int,
    observations: list[dict[str, Any]],
    note: str | None = None,
) -> dict[str, Any]:
    run = _get_run_row(session, run_id)
    ledger = _replay_ledger(run, _ledger_rows(session, run_id))
    rounds = _round_rows(session, run_id)
    round_row = next((r for r in rounds if int(r.round_index) == int(round_index)), None)
    if round_row is None:
        raise LedgerError("unknown_round", f"round {round_index} has no proposed batch")

    timestamp = _now()
    ts_iso = timestamp.isoformat(timespec="milliseconds")
    new_entries = ledger.record_observations(
        round_index=int(round_index),
        observations=observations,
        actor=principal.subject,
        timestamp=ts_iso,
    )
    _append_ledger_rows(session, new_entries)
    round_row.observed = True
    _refresh_run_budget(run, ledger)
    write_audit(
        session,
        actor=principal.subject,
        role=principal.role,
        action="al.round.observed",
        resource_type="al_run",
        resource_id=run_id,
        detail={
            "round_index": int(round_index),
            "note": note,
            "observations": [
                {
                    "gene_id": int(o["gene_id"]),
                    "symbol": str(o["symbol"]),
                    "observed_effect_norm": float(o["observed_effect_norm"]),
                }
                for o in observations
            ],
            "budget_spent": ledger.spent,
            "budget_remaining": ledger.remaining,
        },
    )
    session.commit()
    head = new_entries[-1].to_dict() if new_entries else None
    return {
        "accepted": len(new_entries),
        "round": round_to_dict(round_row),
        "run": run_to_dict(run),
        "ledger_head": head,
        "ledger_entries_added": len(new_entries),
    }
