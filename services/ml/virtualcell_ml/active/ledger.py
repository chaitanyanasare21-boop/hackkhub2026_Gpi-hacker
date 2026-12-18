"""Append-only budget ledger enforcing wetlab budget invariants.

Invariants (all unit-tested):
  I1 never overspend: total proposed genes <= budget; a batch fits the remaining budget
  I2 never repeat a gene: a gene can be proposed at most once per run
  I3 sequential rounds: rounds are 0,1,2,...; a new round requires the previous round's
     observations to be recorded (one pending round at a time)
  I4 batch size: 1 <= len(batch) <= batch_size
  I5 observations must exactly match the proposed batch of that round (no extras/missing/dupes)
  I6 ledger is append-only: entries are immutable and seq is strictly increasing
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence


class LedgerError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class LedgerEntry:
    seq: int
    run_id: str
    timestamp: str
    round_index: int
    policy: str
    seed: int
    event: str  # "proposed" | "observed"
    gene_id: int
    symbol: str
    observed_effect_norm: float | None
    actor: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class BudgetLedger:
    """In-memory replay of an append-only ledger. The SQL layer mirrors exactly these rules."""

    def __init__(self, run_id: str, budget: int, batch_size: int, entries: Iterable[dict[str, Any]] | None = None):
        if budget < 1:
            raise LedgerError("invalid_budget", "budget must be >= 1")
        if batch_size < 1:
            raise LedgerError("invalid_batch_size", "batch_size must be >= 1")
        self.run_id = run_id
        self.budget = int(budget)
        self.batch_size = int(batch_size)
        self._entries: list[LedgerEntry] = []
        self._by_round: dict[int, dict[str, list[LedgerEntry]]] = {}
        for raw in entries or []:
            self._append_existing(raw)

    # -------------------------------------------------------------- replay
    def _append_existing(self, raw: dict[str, Any]) -> None:
        expected_seq = len(self._entries) + 1
        if int(raw["seq"]) != expected_seq:
            raise LedgerError("seq_gap", f"expected ledger seq {expected_seq}, got {raw['seq']}")
        entry = LedgerEntry(
            seq=int(raw["seq"]),
            run_id=str(raw["run_id"]),
            timestamp=str(raw["timestamp"]),
            round_index=int(raw["round_index"]),
            policy=str(raw["policy"]),
            seed=int(raw["seed"]),
            event=str(raw["event"]),
            gene_id=int(raw["gene_id"]),
            symbol=str(raw["symbol"]),
            observed_effect_norm=None if raw.get("observed_effect_norm") is None else float(raw["observed_effect_norm"]),
            actor=str(raw["actor"]),
        )
        if entry.run_id != self.run_id:
            raise LedgerError("run_mismatch", "entry belongs to another run")
        # enforce I2 across the whole replayed ledger
        if entry.event == "proposed":
            if entry.gene_id in self.proposed_gene_ids:
                raise LedgerError("repeat_gene", f"gene {entry.gene_id} proposed twice in ledger replay")
        self._entries.append(entry)
        self._by_round.setdefault(entry.round_index, {"proposed": [], "observed": []})[entry.event].append(entry)

    # ---------------------------------------------------------- inspection
    @property
    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    @property
    def spent(self) -> int:
        return sum(1 for e in self._entries if e.event == "proposed")

    @property
    def remaining(self) -> int:
        return self.budget - self.spent

    @property
    def proposed_gene_ids(self) -> set[int]:
        return {e.gene_id for e in self._entries if e.event == "proposed"}

    @property
    def observed_gene_ids(self) -> set[int]:
        return {e.gene_id for e in self._entries if e.event == "observed"}

    @property
    def last_round_index(self) -> int:
        return max(self._by_round.keys(), default=-1)

    @property
    def pending_round(self) -> int | None:
        """Round with proposed entries but no observations yet."""
        for r in sorted(self._by_round.keys()):
            if self._by_round[r]["proposed"] and not self._by_round[r]["observed"]:
                return r
        return None

    def round_entries(self, round_index: int) -> dict[str, list[LedgerEntry]]:
        bucket = self._by_round.get(round_index)
        if bucket is None:
            return {"proposed": [], "observed": []}
        return {"proposed": list(bucket["proposed"]), "observed": list(bucket["observed"])}

    def is_round_observed(self, round_index: int) -> bool:
        bucket = self._by_round.get(round_index)
        return bool(bucket and bucket["proposed"] and len(bucket["observed"]) == len(bucket["proposed"]))

    # -------------------------------------------------------------- mutate
    def propose(
        self,
        round_index: int,
        policy: str,
        seed: int,
        proposals: Sequence[dict[str, Any]],
        actor: str,
        timestamp: str | None = None,
    ) -> list[LedgerEntry]:
        """Append proposed entries. ``proposals``: [{gene_id, symbol, ...}]."""
        ts = timestamp or _now()
        pending = self.pending_round
        if pending is not None:
            raise LedgerError(
                "pending_observations",
                f"round {pending} has unrecorded observations; upload them before proposing again",
            )
        if round_index != self.last_round_index + 1:
            raise LedgerError("round_order", f"expected round {self.last_round_index + 1}, got {round_index}")
        n = len(proposals)
        if n < 1:
            raise LedgerError("empty_batch", "cannot propose an empty batch")
        if n > self.batch_size:
            raise LedgerError("batch_too_large", f"batch of {n} exceeds batch_size {self.batch_size}")
        if n > self.remaining:
            raise LedgerError(
                "budget_exceeded",
                f"batch of {n} exceeds remaining budget {self.remaining} (budget {self.budget})",
            )
        seen_batch: set[int] = set()
        already = self.proposed_gene_ids
        entries: list[LedgerEntry] = []
        for p in proposals:
            gid = int(p["gene_id"])
            if gid in already or gid in seen_batch:
                raise LedgerError("repeat_gene", f"gene {gid} was already proposed or repeated in batch")
            seen_batch.add(gid)
            entry = LedgerEntry(
                seq=len(self._entries) + len(entries) + 1,
                run_id=self.run_id,
                timestamp=ts,
                round_index=int(round_index),
                policy=str(policy),
                seed=int(seed),
                event="proposed",
                gene_id=gid,
                symbol=str(p["symbol"]),
                observed_effect_norm=None,
                actor=str(actor),
            )
            entries.append(entry)
        for entry in entries:
            self._entries.append(entry)
            self._by_round.setdefault(entry.round_index, {"proposed": [], "observed": []})["proposed"].append(entry)
        return entries

    def record_observations(
        self,
        round_index: int,
        observations: Sequence[dict[str, Any]],
        actor: str,
        timestamp: str | None = None,
    ) -> list[LedgerEntry]:
        """Append observed entries; must match the proposed batch exactly (I5)."""
        ts = timestamp or _now()
        bucket = self._by_round.get(int(round_index))
        if bucket is None or not bucket["proposed"]:
            raise LedgerError("unknown_round", f"round {round_index} has no proposed batch")
        if bucket["observed"]:
            raise LedgerError("already_observed", f"round {round_index} observations were already recorded")
        proposed_by_gene = {e.gene_id: e for e in bucket["proposed"]}
        seen: set[int] = set()
        rows: list[tuple[int, str, float]] = []
        for obs in observations:
            gid = int(obs["gene_id"])
            sym = str(obs["symbol"])
            if gid in seen:
                raise LedgerError("duplicate_observation", f"gene {gid} appears twice in observations")
            seen.add(gid)
            if gid not in proposed_by_gene:
                raise LedgerError(
                    "observation_mismatch",
                    f"gene {gid} ({sym}) was not proposed in round {round_index}",
                )
            if proposed_by_gene[gid].symbol != sym:
                raise LedgerError(
                    "symbol_mismatch",
                    f"gene {gid}: symbol {sym!r} does not match proposed {proposed_by_gene[gid].symbol!r}",
                )
            val = obs.get("observed_effect_norm")
            if val is None or isinstance(val, bool):
                raise LedgerError("invalid_value", f"gene {gid}: observed_effect_norm is required")
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise LedgerError("invalid_value", f"gene {gid}: observed_effect_norm must be numeric") from exc
            if fval != fval or fval < 0 or fval == float("inf"):
                raise LedgerError("invalid_value", f"gene {gid}: observed_effect_norm must be finite and >= 0")
            rows.append((gid, sym, fval))
        missing = set(proposed_by_gene.keys()) - seen
        if missing:
            raise LedgerError(
                "incomplete_observations",
                f"missing observations for proposed genes: {sorted(missing)}",
            )
        entries: list[LedgerEntry] = []
        for gid, sym, fval in rows:
            prop = proposed_by_gene[gid]
            entries.append(
                LedgerEntry(
                    seq=len(self._entries) + len(entries) + 1,
                    run_id=self.run_id,
                    timestamp=ts,
                    round_index=int(round_index),
                    policy=prop.policy,
                    seed=prop.seed,
                    event="observed",
                    gene_id=gid,
                    symbol=sym,
                    observed_effect_norm=fval,
                    actor=str(actor),
                )
            )
        for entry in entries:
            self._entries.append(entry)
            bucket["observed"].append(entry)
        return entries

    def to_dicts(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._entries]
