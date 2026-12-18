"""Active-learning API flow: run creation, deterministic proposal rounds, observation validation, ledger, audit."""

from __future__ import annotations

ANALYST = {"Authorization": "Bearer dev:analyst:lab-tech"}
ADMIN = {"Authorization": "Bearer dev:admin:auditor"}
VIEWER = {"Authorization": "Bearer dev:viewer:guest"}


def _create_run(client, **overrides):
    payload = {
        "dataset_id": "fixture-tiny",
        "name": "test run",
        "objective": "find_hits",
        "policy": "default_hybrid",
        "budget": 8,
        "batch_size": 4,
        "turnaround_hours": 48,
        "seed": 5,
    }
    payload.update(overrides)
    return client.post("/api/v1/al/runs", json=payload, headers=ANALYST)


def test_full_active_learning_round_flow(client):
    r = _create_run(client)
    assert r.status_code == 201, r.text
    body = r.json()
    run = body["run"]
    run_id = run["id"]
    assert run["status"] == "active"
    assert run["budget"] == 8 and run["budget_spent"] == 0 and run["budget_remaining"] == 8
    assert run["created_by"] == "lab-tech"
    assert body["rounds"] == []

    # round 0
    r0 = client.post(f"/api/v1/al/runs/{run_id}/rounds", headers=ANALYST)
    assert r0.status_code == 201, r0.text
    round0 = r0.json()["round"]
    assert round0["round_index"] == 0
    assert len(round0["proposed"]) == 4
    assert round0["budget_spent_after"] == 4
    assert round0["budget_remaining_after"] == 4
    assert round0["observed"] is False
    # round config stored with every round (deterministic rng seed)
    assert round0["config"]["rng_seed"] == 5 + 1000 * 0 + 7
    assert round0["config"]["policy"] == "default_hybrid"
    items0 = round0["proposed"]
    for item in items0:
        for key in ("gene_id", "symbol", "score", "component", "cluster", "community", "predicted_effect_norm", "uncertainty"):
            assert key in item
    # hybrid round 0: ~30% stratified random + exploit share
    assert sum(1 for i in items0 if i["component"] == "random") == 1
    assert len({i["gene_id"] for i in items0}) == 4

    # proposing again before observations -> 409 pending_observations
    pending = client.post(f"/api/v1/al/runs/{run_id}/rounds", headers=ANALYST)
    assert pending.status_code == 409
    assert pending.json()["detail"]["code"] == "pending_observations"

    # invalid uploads
    obs_ok = [
        {"gene_id": i["gene_id"], "symbol": i["symbol"], "observed_effect_norm": 0.25 + 0.1 * k}
        for k, i in enumerate(items0)
    ]
    incomplete = client.post(
        f"/api/v1/al/runs/{run_id}/rounds/0/observations",
        json={"observations": obs_ok[:2]},
        headers=ANALYST,
    )
    assert incomplete.status_code == 409
    assert incomplete.json()["detail"]["code"] == "incomplete_observations"

    wrong_symbol = [dict(o) for o in obs_ok]
    wrong_symbol[0]["symbol"] = "NOT_A_SYMBOL"
    bad_sym = client.post(
        f"/api/v1/al/runs/{run_id}/rounds/0/observations",
        json={"observations": wrong_symbol},
        headers=ANALYST,
    )
    assert bad_sym.status_code == 409
    assert bad_sym.json()["detail"]["code"] == "symbol_mismatch"

    duplicate = obs_ok + [obs_ok[0]]
    dup = client.post(
        f"/api/v1/al/runs/{run_id}/rounds/0/observations",
        json={"observations": duplicate},
        headers=ANALYST,
    )
    assert dup.status_code == 422  # schema-level duplicate detection

    negative = [dict(o) for o in obs_ok]
    negative[0]["observed_effect_norm"] = -1.0
    neg = client.post(
        f"/api/v1/al/runs/{run_id}/rounds/0/observations",
        json={"observations": negative},
        headers=ANALYST,
    )
    assert neg.status_code == 422

    # valid upload
    ok = client.post(
        f"/api/v1/al/runs/{run_id}/rounds/0/observations",
        json={"observations": obs_ok, "note": "plate 1"},
        headers=ANALYST,
    )
    assert ok.status_code == 200, ok.text
    obs_body = ok.json()
    assert obs_body["accepted"] == 4
    assert obs_body["ledger_entries_added"] == 4
    assert obs_body["round"]["observed"] is True
    assert obs_body["ledger_head"]["event"] == "observed"
    assert obs_body["ledger_head"]["observed_effect_norm"] == obs_ok[-1]["observed_effect_norm"]
    assert obs_body["run"]["budget_spent"] == 4

    # duplicate upload for an already-observed round -> 409
    again = client.post(
        f"/api/v1/al/runs/{run_id}/rounds/0/observations",
        json={"observations": obs_ok},
        headers=ANALYST,
    )
    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "already_observed"

    # round 1
    r1 = client.post(f"/api/v1/al/runs/{run_id}/rounds", headers=ANALYST)
    assert r1.status_code == 201, r1.text
    round1 = r1.json()["round"]
    assert round1["round_index"] == 1
    assert round1["config"]["rng_seed"] == 5 + 1000 * 1 + 7
    assert round1["budget_spent_after"] == 8 and round1["budget_remaining_after"] == 0
    items1 = round1["proposed"]
    assert len(items1) == 4
    assert not ({i["gene_id"] for i in items0} & {i["gene_id"] for i in items1}), "gene proposed twice"
    # later rounds keep a non-zero random share
    assert sum(1 for i in items1 if i["component"] == "random") >= 1
    assert r1.json()["run"]["status"] == "closing"  # budget exhausted, round 1 pending

    # budget exhausted: no further proposals even before observations
    r2 = client.post(f"/api/v1/al/runs/{run_id}/rounds", headers=ANALYST)
    assert r2.status_code == 409
    assert r2.json()["detail"]["code"] in ("pending_observations", "budget_exhausted")

    obs1 = [
        {"gene_id": i["gene_id"], "symbol": i["symbol"], "observed_effect_norm": 0.5}
        for i in items1
    ]
    done = client.post(
        f"/api/v1/al/runs/{run_id}/rounds/1/observations", json={"observations": obs1}, headers=ANALYST
    )
    assert done.status_code == 200, done.text
    assert done.json()["run"]["status"] == "completed"
    final = client.post(f"/api/v1/al/runs/{run_id}/rounds", headers=ANALYST)
    assert final.status_code == 409
    assert final.json()["detail"]["code"] == "budget_exhausted"

    # ledger is append-only, ordered and complete
    ledger = client.get(f"/api/v1/al/runs/{run_id}/ledger", headers=VIEWER).json()
    entries = ledger["entries"]
    assert [e["seq"] for e in entries] == list(range(1, 17))
    assert sum(1 for e in entries if e["event"] == "proposed") == 8
    assert sum(1 for e in entries if e["event"] == "observed") == 8
    assert all(e["run_id"] == run_id for e in entries)
    assert all(e["timestamp"] for e in entries)
    assert all(e["policy"] == "default_hybrid" and e["seed"] == 5 for e in entries)
    proposed_genes = [e["gene_id"] for e in entries if e["event"] == "proposed"]
    assert len(set(proposed_genes)) == 8, "never repeat a gene"

    # run detail
    detail = client.get(f"/api/v1/al/runs/{run_id}", headers=VIEWER).json()
    assert len(detail["rounds"]) == 2
    assert detail["run"]["status"] == "completed"

    # list runs
    runs = client.get("/api/v1/al/runs", headers=VIEWER).json()
    assert any(x["id"] == run_id for x in runs)

    # audit trail (admin only)
    assert client.get("/api/v1/audit", headers=ANALYST).status_code == 403
    audit = client.get("/api/v1/audit", params={"limit": 200}, headers=ADMIN)
    assert audit.status_code == 200
    actions = [e["action"] for e in audit.json()["entries"]]
    assert "al.run.created" in actions
    assert actions.count("al.round.proposed") == 2
    assert actions.count("al.round.observed") == 2
    observed_entries = [e for e in audit.json()["entries"] if e["action"] == "al.round.observed"]
    assert observed_entries[0]["actor"] == "lab-tech"
    assert observed_entries[0]["detail"]["observations"]


def test_proposals_are_deterministic_for_same_seed(client):
    ids = []
    for _ in range(2):
        created = _create_run(client, name="det", seed=11)
        run_id = created.json()["run"]["id"]
        round0 = client.post(f"/api/v1/al/runs/{run_id}/rounds", headers=ANALYST).json()["round"]
        ids.append([i["gene_id"] for i in round0["proposed"]])
    assert ids[0] == ids[1]


def test_run_creation_role_and_validation(client):
    # viewer cannot create runs
    viewer = client.post(
        "/api/v1/al/runs",
        json={
            "dataset_id": "fixture-tiny",
            "objective": "find_hits",
            "policy": "random",
            "budget": 4,
            "batch_size": 2,
            "turnaround_hours": 24,
            "seed": 1,
        },
        headers=VIEWER,
    )
    assert viewer.status_code == 403

    # batch_size > budget rejected by schema
    bad = _create_run(client, budget=2, batch_size=5)
    assert bad.status_code == 422

    # unknown dataset rejected with 404
    missing = _create_run(client, dataset_id="nope")
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "dataset_not_found"

    # candidate filter that matches nothing -> 409 empty_candidate_pool
    empty = _create_run(client, candidate_symbols=["NO_SUCH_GENE"])
    assert empty.status_code == 409
    assert empty.json()["detail"]["code"] == "empty_candidate_pool"

    # budget is capped by the candidate pool size (never repeat a gene)
    pool_symbols = [
        p["target_symbol"]
        for p in client.get("/api/v1/perturbations", params={"limit": 2}).json()["perturbations"]
    ]
    capped = _create_run(
        client, name="capped", candidate_symbols=pool_symbols, budget=10, batch_size=2, policy="random"
    )
    assert capped.status_code == 201, capped.text
    assert capped.json()["run"]["budget"] == 2

    # unknown run -> 404
    nf = client.get("/api/v1/al/runs/alr_missing", headers=VIEWER)
    assert nf.status_code == 404
    assert nf.json()["detail"]["code"] == "run_not_found"

    # unknown round observations -> 409 unknown_round
    run_id = capped.json()["run"]["id"]
    bad_round = client.post(
        f"/api/v1/al/runs/{run_id}/rounds/5/observations",
        json={"observations": [{"gene_id": 0, "symbol": "GENE000", "observed_effect_norm": 1.0}]},
        headers=ANALYST,
    )
    assert bad_round.status_code == 409
    assert bad_round.json()["detail"]["code"] == "unknown_round"


def test_learn_model_objective_round_and_other_policies(client):
    for policy in ("random", "uncertainty", "greedy_expected_effect"):
        created = _create_run(
            client, name=f"pol-{policy}", policy=policy, objective="learn_model", budget=4, batch_size=2, seed=3
        )
        assert created.status_code == 201, created.text
        run_id = created.json()["run"]["id"]
        r0 = client.post(f"/api/v1/al/runs/{run_id}/rounds", headers=ANALYST)
        assert r0.status_code == 201, r0.text
        props = r0.json()["round"]["proposed"]
        assert len(props) == 2 and len({p["gene_id"] for p in props}) == 2
        if policy == "random":
            assert all(p["component"] == "random" for p in props)
        elif policy == "uncertainty":
            assert all(p["component"] == "uncertainty" for p in props)
        else:
            assert all(p["component"] == "expected_effect" for p in props)
