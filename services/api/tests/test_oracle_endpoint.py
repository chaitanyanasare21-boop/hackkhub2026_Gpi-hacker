"""Blind-oracle endpoint tests: fresh blind seed / cell-line swap, 10-round loop contract."""

from __future__ import annotations

import pytest


def _auth_headers() -> dict[str, str]:
    return {"Authorization": "Bearer dev:analyst:test-user"}


def test_blind_oracle_runs_and_reports_verdict(client):
    resp = client.get(
        "/api/v1/oracle/blind",
        params={"cell_line": "K562", "blind_seed": 7, "n_seeds": 1, "rounds": 2, "batch_size": 4},
        headers=_auth_headers(),
    )
    assert resp.status_code == 200, resp.text
    doc = resp.json()
    assert doc["provenance"]["dataset_version"]
    oracle = doc["oracle"]
    assert oracle["cell_line"] == "K562"
    assert oracle["blind_seed"] == 7
    assert oracle["synthetic"] is True
    assert oracle["rounds"] == 2
    assert oracle["batch_size"] == 4
    assert oracle["n_probe"] == 32
    assert oracle["n_seeds"] == 1

    curves = doc["curves"]
    assert set(curves) == {"adaptive", "random", "linear"}
    for pol in ("adaptive", "random", "linear"):
        entry = curves[pol]
        assert entry["rounds"] == [0, 1, 2]
        assert entry["budget"] == [0, 4, 8]
        assert len(entry["pearson_top100"]["mean"]) == 3
        assert len(entry["pearson_top100"]["ci_low"]) == 3
        assert len(entry["pearson_top100"]["ci_high"]) == 3
        assert "alc_auc_pearson_top100" in entry
        assert "uncertainty_final" in entry
        assert len(entry["picked_per_round"]) == 1

    assert any(c["metric"] == "alc_auc_pearson_top100" for c in doc["comparisons"])
    assert any(c["metric"] == "pearson_top100_by_round" for c in doc["comparisons"])
    verdict = doc["verdict"]
    for key in (
        "checks",
        "stage2_pass",
        "uncertainty_pass",
        "adaptive_alc",
        "random_alc",
        "linear_alc",
        "pass",
    ):
        assert key in verdict
    assert isinstance(verdict["pass"], bool)
    assert doc["runtime_sec"] >= 0


def test_blind_oracle_cell_line_swap_changes_screen(client):
    base = {
        "blind_seed": 11,
        "n_seeds": 1,
        "rounds": 1,
        "batch_size": 2,
    }
    k562 = client.get("/api/v1/oracle/blind", params={**base, "cell_line": "K562"}, headers=_auth_headers())
    rpe1 = client.get("/api/v1/oracle/blind", params={**base, "cell_line": "RPE1"}, headers=_auth_headers())
    assert k562.status_code == 200 and rpe1.status_code == 200
    a = k562.json()["oracle"]
    b = rpe1.json()["oracle"]
    assert a["cell_line"] == "K562" and b["cell_line"] == "RPE1"
    assert a["generative_seed"] != b["generative_seed"]
    assert a["network_seed"] != b["network_seed"]


@pytest.mark.parametrize("params", [{"cell_line": "HELA"}, {"rounds": 10, "batch_size": 20, "n_seeds": 9}])
def test_blind_oracle_rejects_invalid_parameters(client, params):
    resp = client.get("/api/v1/oracle/blind", params=params, headers=_auth_headers())
    assert resp.status_code == 422
