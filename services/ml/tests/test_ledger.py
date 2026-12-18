"""Budget-ledger invariants I1-I6."""

from __future__ import annotations

import pytest
from virtualcell_ml.active.ledger import BudgetLedger, LedgerError


def _batch(*genes: int) -> list[dict]:
    return [{"gene_id": g, "symbol": f"GENE{g:03d}"} for g in genes]


def _obs(entries) -> list[dict]:
    return [
        {"gene_id": e.gene_id, "symbol": e.symbol, "observed_effect_norm": 0.5 + 0.01 * e.gene_id}
        for e in entries
    ]


def test_never_overspend_and_budget_exhaustion():
    led = BudgetLedger("run1", budget=5, batch_size=3)
    e0 = led.propose(0, "default_hybrid", 1, _batch(1, 2, 3), actor="t")
    assert len(e0) == 3 and led.spent == 3 and led.remaining == 2
    led.record_observations(0, _obs(e0), actor="t")
    with pytest.raises(LedgerError) as exc:
        led.propose(1, "default_hybrid", 1, _batch(4, 5, 6), actor="t")  # 3 > remaining 2
    assert exc.value.code == "budget_exceeded"
    assert len(led.entries) == 6  # failed propose appended nothing
    led.propose(1, "default_hybrid", 1, _batch(4, 5), actor="t")
    assert led.remaining == 0
    led.record_observations(1, _obs(led.round_entries(1)["proposed"]), actor="t")
    with pytest.raises(LedgerError) as exc2:
        led.propose(2, "default_hybrid", 1, _batch(6), actor="t")
    assert exc2.value.code == "budget_exceeded"


def test_never_repeat_gene_within_or_across_rounds():
    led = BudgetLedger("run2", budget=6, batch_size=3)
    with pytest.raises(LedgerError) as exc:
        led.propose(0, "random", 1, _batch(1, 1), actor="t")
    assert exc.value.code == "repeat_gene"
    e0 = led.propose(0, "random", 1, _batch(1, 2), actor="t")
    led.record_observations(0, _obs(e0), actor="t")
    with pytest.raises(LedgerError) as exc2:
        led.propose(1, "random", 1, _batch(2, 3), actor="t")
    assert exc2.value.code == "repeat_gene"


def test_pending_round_blocks_next_proposal():
    led = BudgetLedger("run3", budget=10, batch_size=2)
    led.propose(0, "random", 1, _batch(1, 2), actor="t")
    with pytest.raises(LedgerError) as exc:
        led.propose(1, "random", 1, _batch(3, 4), actor="t")
    assert exc.value.code == "pending_observations"
    assert led.pending_round == 0


def test_round_order_and_batch_size():
    led = BudgetLedger("run4", budget=10, batch_size=2)
    with pytest.raises(LedgerError) as exc:
        led.propose(1, "random", 1, _batch(1), actor="t")
    assert exc.value.code == "round_order"
    with pytest.raises(LedgerError) as exc2:
        led.propose(0, "random", 1, _batch(1, 2, 3), actor="t")
    assert exc2.value.code == "batch_too_large"
    with pytest.raises(LedgerError) as exc3:
        led.propose(0, "random", 1, [], actor="t")
    assert exc3.value.code == "empty_batch"


def test_observations_must_match_proposed_batch():
    led = BudgetLedger("run5", budget=10, batch_size=3)
    e0 = led.propose(0, "random", 1, _batch(1, 2, 3), actor="t")

    with pytest.raises(LedgerError) as exc:
        led.record_observations(0, _obs(e0)[:2], actor="t")
    assert exc.value.code == "incomplete_observations"

    extra = _obs(e0) + [{"gene_id": 99, "symbol": "GENE099", "observed_effect_norm": 1.0}]
    with pytest.raises(LedgerError) as exc2:
        led.record_observations(0, extra, actor="t")
    assert exc2.value.code == "observation_mismatch"

    dup = _obs(e0) + [_obs(e0)[0]]
    with pytest.raises(LedgerError) as exc3:
        led.record_observations(0, dup, actor="t")
    assert exc3.value.code == "duplicate_observation"

    bad_symbol = _obs(e0)
    bad_symbol[0]["symbol"] = "WRONG"
    with pytest.raises(LedgerError) as exc4:
        led.record_observations(0, bad_symbol, actor="t")
    assert exc4.value.code == "symbol_mismatch"

    neg = _obs(e0)
    neg[0]["observed_effect_norm"] = -0.1
    with pytest.raises(LedgerError) as exc5:
        led.record_observations(0, neg, actor="t")
    assert exc5.value.code == "invalid_value"

    # nothing was appended by the failed attempts
    assert len(led.entries) == 3
    led.record_observations(0, _obs(e0), actor="t")
    assert led.is_round_observed(0)
    with pytest.raises(LedgerError) as exc6:
        led.record_observations(0, _obs(e0), actor="t")
    assert exc6.value.code == "already_observed"


def test_ledger_is_append_only_and_replayable():
    led = BudgetLedger("run6", budget=6, batch_size=2)
    e0 = led.propose(0, "default_hybrid", 3, _batch(1, 2), actor="alice")
    led.record_observations(0, _obs(e0), actor="alice")
    e1 = led.propose(1, "default_hybrid", 3, _batch(3, 4), actor="bob")
    led.record_observations(1, _obs(e1), actor="bob")

    seqs = [e.seq for e in led.entries]
    assert seqs == list(range(1, 9))  # strictly increasing, no gaps
    assert all(e.event == "proposed" for e in led.entries[:2])
    assert all(e.event == "observed" for e in led.entries[2:4])

    replayed = BudgetLedger("run6", budget=6, batch_size=2, entries=led.to_dicts())
    assert replayed.spent == led.spent == 4
    assert replayed.remaining == 2
    assert replayed.proposed_gene_ids == {1, 2, 3, 4}
    assert replayed.observed_gene_ids == {1, 2, 3, 4}

    # tampered replay: seq gap
    tampered = led.to_dicts()
    tampered[0]["seq"] = 5
    with pytest.raises(LedgerError) as exc:
        BudgetLedger("run6", budget=6, batch_size=2, entries=tampered)
    assert exc.value.code == "seq_gap"

    # tampered replay: duplicate proposal
    tampered2 = led.to_dicts()
    tampered2[4]["gene_id"] = 1
    with pytest.raises(LedgerError) as exc2:
        BudgetLedger("run6", budget=6, batch_size=2, entries=tampered2)
    assert exc2.value.code == "repeat_gene"

    # entries are frozen dataclasses
    with pytest.raises(Exception):
        led.entries[0].gene_id = 99  # type: ignore[misc]
