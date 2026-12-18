"""SQLAlchemy models + session management. Append-only tables reject UPDATE/DELETE at ORM level."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Generator

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from .config import get_settings

Base = declarative_base()


class ImmutableRecordError(RuntimeError):
    """Raised when code attempts to mutate an append-only table."""


class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    actor = Column(String(128), nullable=False)
    role = Column(String(32), nullable=False)
    action = Column(String(64), nullable=False)
    resource_type = Column(String(64), nullable=False)
    resource_id = Column(String(128), nullable=False)
    detail = Column(JSON, nullable=False, default=dict)


class ALRunRow(Base):
    __tablename__ = "al_runs"

    id = Column(String(64), primary_key=True)
    dataset_id = Column(String(128), nullable=False)
    name = Column(String(256), nullable=False)
    objective = Column(String(32), nullable=False)
    policy = Column(String(64), nullable=False)
    budget = Column(Integer, nullable=False)
    batch_size = Column(Integer, nullable=False)
    turnaround_hours = Column(Float, nullable=False)
    seed = Column(Integer, nullable=False)
    status = Column(String(32), nullable=False, default="active")
    budget_spent = Column(Integer, nullable=False, default=0)
    budget_remaining = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), nullable=False)
    created_by = Column(String(128), nullable=False)
    config = Column(JSON, nullable=False, default=dict)


class ALRoundRow(Base):
    __tablename__ = "al_rounds"

    id = Column(String(64), primary_key=True)
    run_id = Column(String(64), ForeignKey("al_runs.id"), nullable=False)
    round_index = Column(Integer, nullable=False)
    policy = Column(String(64), nullable=False)
    objective = Column(String(32), nullable=False)
    seed = Column(Integer, nullable=False)
    config = Column(JSON, nullable=False, default=dict)
    proposed = Column(JSON, nullable=False, default=list)
    budget_spent_after = Column(Integer, nullable=False)
    budget_remaining_after = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)
    observed = Column(Boolean, nullable=False, default=False)

    __table_args__ = (Index("ix_al_rounds_run_round", "run_id", "round_index", unique=True),)


class ALLedgerRow(Base):
    """Append-only budget ledger rows (also stored as JSON on disk for export)."""

    __tablename__ = "al_ledger"

    seq = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), ForeignKey("al_runs.id"), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    round_index = Column(Integer, nullable=False)
    policy = Column(String(64), nullable=False)
    seed = Column(Integer, nullable=False)
    event = Column(String(16), nullable=False)  # "proposed" | "observed"
    gene_id = Column(Integer, nullable=False)
    symbol = Column(String(64), nullable=False)
    observed_effect_norm = Column(Float, nullable=True)
    actor = Column(String(128), nullable=False)

    __table_args__ = (
        Index("ix_al_ledger_run_report", "run_id", "round_index", "event"),
        Index("ix_al_ledger_run_gene", "run_id", "gene_id", "event"),
    )


class ALJobsRow(Base):
    __tablename__ = "jobs"

    id = Column(String(64), primary_key=True)
    kind = Column(String(64), nullable=False)
    status = Column(String(16), nullable=False, default="queued")
    created_at = Column(DateTime(timezone=True), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False)
    detail = Column(Text, nullable=False, default="{}")


def _forbid_mutation(mapper, connection, target):  # noqa: ARG001
    raise ImmutableRecordError(f"{type(target).__name__} is append-only; UPDATE/DELETE is forbidden")


# Append-only guards (audit log + budget ledger)
for _model in (AuditLog, ALLedgerRow):
    event.listen(_model, "before_update", _forbid_mutation)
    event.listen(_model, "before_delete", _forbid_mutation)


_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None


def configure_database(url: str) -> None:
    global _engine, _SessionLocal
    connect_args: dict[str, Any] = {}
    kwargs: dict[str, Any] = {"pool_pre_ping": True, "future": True}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        kwargs["connect_args"] = connect_args
    _engine = create_engine(url, **kwargs)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(url: str | None = None) -> None:
    if _engine is None or url is not None:
        configure_database(url or get_settings().resolved_database_url)
    assert _engine is not None
    Base.metadata.create_all(bind=_engine)


def dispose_db() -> None:
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


def get_session() -> Generator[Session, None, None]:
    if _SessionLocal is None:
        init_db()
    assert _SessionLocal is not None
    session = _SessionLocal()
    try:
        yield session
    finally:
        session.close()
