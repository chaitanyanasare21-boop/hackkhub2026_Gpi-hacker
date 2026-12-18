"""Endpoint tests: provenance, datasets, perturbations, binary prediction bundle, layout ETag, eval metrics, simulation."""

from __future__ import annotations

import json

import numpy as np
import pytest
from virtualcell_ml.codec import peek_header, unpack_bundle

PROV_HEADER = "X-VCell-Provenance"


def _prov(resp) -> dict:
    assert PROV_HEADER in resp.headers
    return json.loads(resp.headers[PROV_HEADER])


def test_healthz_and_provenance_header_on_every_response(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["artifacts_loaded"] is True
    assert body["db_ready"] is True
    prov = _prov(r)
    assert prov["code_commit"] == "test-commit"
    assert prov["dataset_version"].startswith("fixture-tiny@v1-")
    assert prov["model_checkpoint_hash"].startswith("sha256:")
    assert prov["seed"] == 7
    assert prov["calibration_status"]


def test_me_defaults_to_anonymous_viewer(client):
    r = client.get("/api/v1/me")
    assert r.status_code == 200
    body = r.json()
    assert body["role"] == "viewer"
    assert body["auth_mode"] == "dev"
    assert body["subject"] == "dev-anonymous"
    assert body["permissions"] == ["read"]
    assert "provenance" in body
    _prov(r)


def test_list_datasets(client):
    r = client.get("/api/v1/datasets")
    assert r.status_code == 200
    body = r.json()
    assert len(body["datasets"]) == 1
    ds = body["datasets"][0]
    assert ds["dataset_id"] == "fixture-tiny"
    assert ds["n_genes"] == 40
    assert sum(ds["splits"].values()) == ds["n_perturbations"]
    assert ds["version"].startswith("fixture-tiny@v1-")
    assert ds["published"] is True


def test_list_perturbations_search_and_split_filter(client):
    r = client.get("/api/v1/perturbations", params={"limit": 200})
    assert r.status_code == 200
    body = r.json()
    assert body["dataset_version"].startswith("fixture-tiny@v1-")
    assert len(body["perturbations"]) == 32
    first = body["perturbations"][0]
    for key in ("perturbation_id", "target_gene_id", "target_symbol", "split", "community", "effect_norm", "is_hit", "is_held_out", "is_target_candidate"):
        assert key in first

    held = client.get("/api/v1/perturbations", params={"split": "held_out", "limit": 200}).json()
    assert len(held["perturbations"]) > 0
    assert all(p["is_held_out"] for p in held["perturbations"])
    assert all(p["split"] != "train" for p in held["perturbations"])

    one = held["perturbations"][0]
    q = client.get("/api/v1/perturbations", params={"query": one["target_symbol"].lower()}).json()
    assert any(p["perturbation_id"] == one["perturbation_id"] for p in q["perturbations"])

    bad = client.get("/api/v1/perturbations", params={"split": "bogus"})
    assert bad.status_code == 422


def test_list_genes_table_and_search(client):
    r = client.get("/api/v1/genes", params={"limit": 500})
    assert r.status_code == 200
    body = r.json()
    assert body["dataset_version"].startswith("fixture-tiny@v1-")
    assert len(body["genes"]) == 40
    g = body["genes"][0]
    for key in ("gene_id", "symbol", "community", "is_hvg", "is_target_candidate", "control_mean", "expression_mean", "degree", "go_cc", "go_bp"):
        assert key in g
    assert isinstance(g["go_cc"], list) and isinstance(g["go_bp"], list)
    target = body["genes"][5]["symbol"]
    q = client.get("/api/v1/genes", params={"query": target.lower()}).json()
    assert any(row["symbol"] == target for row in q["genes"])
    _prov(r)


def test_prediction_bundle_for_heldout_contains_observed_and_baselines(client):
    perts = client.get("/api/v1/perturbations", params={"split": "held_out", "limit": 200}).json()["perturbations"]
    pid = perts[0]["perturbation_id"]
    r = client.get(f"/api/v1/perturbations/{pid}/prediction")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/octet-stream")
    header = peek_header(r.content)
    assert header["perturbation_id"] == pid
    assert header["is_held_out"] is True
    assert header["n_genes"] == 40
    assert header["split"] in ("val", "calib", "test")
    assert header["mode_availability"] == {"predicted": True, "observed": True, "difference": True, "uncertainty": True}
    assert header["provenance"]["dataset_version"] == header["dataset_version"]
    assert header["baseline_note"]
    assert header["responder_threshold"] == 0.5

    labels = {v["name"]: v["label"] for v in header["vectors"]}
    assert labels["predicted_mean"] == "PREDICTED"
    assert labels["predicted_sd"] == "PREDICTED"
    assert labels["predicted_sd_calibrated"] == "PREDICTED"
    assert labels["observed_delta"] == "OBSERVED"
    assert labels["baseline_mean"] == "BASELINE"
    assert labels["baseline_ridge"] == "BASELINE"
    assert labels["baseline_knn"] == "BASELINE"

    decoded_header, arrays = unpack_bundle(r.content)
    assert decoded_header == header
    for name, arr in arrays.items():
        assert arr.shape == (40,), name
        assert arr.dtype == np.dtype("<f4")
        assert np.all(np.isfinite(arr)), name
    # the mean baseline is always present beside the prediction
    assert "baseline_mean" in arrays
    assert header["target_gene_id"] == int(perts[0]["target_gene_id"])
    assert abs(float(arrays["predicted_mean"][header["target_gene_id"]]) - header["target_predicted_delta"]) < 1e-5
    assert abs(float(arrays["observed_delta"][header["target_gene_id"]]) - header["target_observed_delta"]) < 1e-5
    assert header["target_observed_delta"] < 0  # CRISPRi knockdown reduces its own transcript

    prov = json.loads(r.headers[PROV_HEADER])
    assert prov["model_checkpoint_hash"] == header["provenance"]["model_checkpoint_hash"]


def test_prediction_bundle_for_train_perturbation_hides_observed(client):
    perts = client.get("/api/v1/perturbations", params={"split": "train", "limit": 5}).json()["perturbations"]
    pid = perts[0]["perturbation_id"]
    r = client.get(f"/api/v1/perturbations/{pid}/prediction")
    assert r.status_code == 200
    header, arrays = unpack_bundle(r.content)
    assert header["is_held_out"] is False
    assert header["mode_availability"]["observed"] is False
    assert header["mode_availability"]["difference"] is False
    assert header["target_observed_delta"] is None
    assert "observed_delta" not in arrays
    assert "predicted_mean" in arrays and "baseline_mean" in arrays


def test_prediction_unknown_perturbation_is_404_with_error_code(client):
    r = client.get("/api/v1/perturbations/PERT_DOES_NOT_EXIST/prediction")
    assert r.status_code == 404
    assert r.json()["detail"]["code"] == "perturbation_not_found"
    _prov(r)


def test_layout_bundle_etag_and_304(client):
    r = client.get("/api/v1/genes/layout")
    assert r.status_code == 200
    etag = r.headers["etag"]
    assert etag.startswith('"') and etag.endswith('"')
    header, arrays = unpack_bundle(r.content)
    assert header["n_genes"] == 40
    assert "schematic" in header["disclaimer"].lower()
    pos = arrays["positions"].reshape(40, 3)
    radii = np.linalg.norm(pos, axis=1)
    assert float(radii.max()) <= 0.78 + 1e-3
    assert float(radii.min()) >= 0.22 - 1e-3
    assert arrays["clusters"].shape == (40,)
    assert arrays["cluster_centroids"].reshape(-1, 3).shape == (header["n_clusters"], 3)

    r2 = client.get("/api/v1/genes/layout", headers={"If-None-Match": etag})
    assert r2.status_code == 304
    assert r2.content == b""

    r3 = client.get("/api/v1/genes/layout", params={"version": "wrong-version"})
    assert r3.status_code == 404
    assert r3.json()["detail"]["code"] == "layout_not_found"
    _prov(r3)


def test_eval_metrics_shape_and_baselines(client):
    r = client.get("/api/v1/eval/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["headline_model"] == "ensemble-v1"
    assert isinstance(body["beats_baselines"], bool)
    assert isinstance(body["beat_mean"], bool) and isinstance(body["beat_ridge"], bool)
    assert isinstance(body["failing_baselines"], list)
    assert "failing_note" in body
    if not body["beats_baselines"]:
        assert body["failing_note"]  # UI must be able to state the failure
        assert len(body["failing_baselines"]) >= 1
    metrics = body["metrics"]
    for mid in ("ensemble-v1", "baseline_mean", "baseline_ridge", "baseline_knn"):
        assert mid in metrics
        m = metrics[mid]
        assert m["available"] is True
        assert m["n_heldout"] >= 1
        for ci_key in ("pearson_top100", "pearson_top500", "recall_at_1", "recall_at_5", "direction_concordance", "target_check", "coverage_90_raw", "coverage_90_calibrated"):
            ci = m[ci_key]
            assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"], f"{mid}.{ci_key}"
        assert m["chance_recall_at_1"] == pytest.approx(1.0 / m["n_heldout"], abs=1e-6)
        assert len(m["per_perturbation"]) == m["n_heldout"]
        assert isinstance(m["retrieval_histogram"], list) and len(m["retrieval_histogram"]) >= 1
        assert isinstance(m["by_effect_quartile"], dict)
    assert len(body["comparisons"]) >= 3
    comp = body["comparisons"][0]
    for key in ("model_id", "baseline_id", "metric", "delta", "ci_low", "ci_high", "improved"):
        assert key in comp
    assert "calibration" in body and body["calibration"]["method"] == "conformal-multiplicative"
    assert body["provenance"]["model_checkpoint_hash"].startswith("sha256:")

    unknown = client.get("/api/v1/eval/metrics", params={"model": "nope"})
    assert unknown.status_code == 404
    assert unknown.json()["detail"]["code"] == "model_not_found"


def test_al_simulation_endpoint(client):
    r = client.get("/api/v1/al/simulation")
    assert r.status_code == 200
    body = r.json()
    assert body["n_seeds"] == 3
    assert body["budget"] == 8
    assert body["hit_definition"]
    policies = {p["policy"]: p for p in body["policies"]}
    assert set(policies) == {"default_hybrid", "random", "uncertainty", "greedy_expected_effect"}
    for pol in policies.values():
        assert len(pol["budget_points"]) == len(pol["hit_recovery"]) == len(pol["recall_at_1"])
        for pt in pol["hit_recovery"]:
            assert pt["ci_low"] <= pt["mean"] <= pt["ci_high"]
        auc = pol["auc_hit_recovery"]
        assert auc["ci_low"] <= auc["mean"] <= auc["ci_high"]
    # comparisons are paired vs random
    assert len(body["comparisons"]) >= 3
    assert all(c["baseline"] == "random" for c in body["comparisons"])
    assert body["surrogate"]["type"] == "ridge-per-gene"
