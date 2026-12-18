"""Contract tests: committed OpenAPI + TS operation ids vs the running FastAPI schema."""

from __future__ import annotations

import json
import re

HTTP_METHODS = {"get", "post", "put", "patch", "delete"}


def _contract_ops(contract: dict) -> dict[tuple[str, str], str]:
    ops: dict[tuple[str, str], str] = {}
    for path, item in contract["paths"].items():
        for method, op in item.items():
            if method.lower() in HTTP_METHODS and isinstance(op, dict):
                ops[(method.upper(), path)] = op["operationId"]
    return ops


def test_committed_openapi_matches_app_schema(client, repo_root):
    contract = json.loads((repo_root / "packages" / "contracts" / "openapi.json").read_text(encoding="utf-8"))
    schema = client.get("/api/v1/openapi.json").json()
    contract_ops = _contract_ops(contract)
    app_ops = {
        (method.upper(), path): op.get("operationId")
        for path, item in schema["paths"].items()
        for method, op in item.items()
        if method.lower() in HTTP_METHODS and isinstance(op, dict)
    }
    for key, op_id in contract_ops.items():
        assert key in app_ops, f"contract operation {key} ({op_id}) is missing from the app"
        assert app_ops[key] == op_id, f"operationId mismatch for {key}: {app_ops[key]!r} != {op_id!r}"
    # no undocumented HTTP endpoints
    assert set(app_ops) == set(contract_ops), f"extra app ops: {set(app_ops) - set(contract_ops)}"


def test_ts_operation_ids_match_committed_contract(repo_root):
    contract = json.loads((repo_root / "packages" / "contracts" / "openapi.json").read_text(encoding="utf-8"))
    ts_source = (repo_root / "packages" / "contracts" / "src" / "index.ts").read_text(encoding="utf-8")
    block = re.search(r"export const API_OPERATIONS = \[(.*?)\] as const;", ts_source, re.S)
    assert block, "API_OPERATIONS array not found in contracts/src/index.ts"
    ts_ops = set(re.findall(r'"([A-Za-z0-9_]+)"', block.group(1)))
    contract_ops = set(_contract_ops(contract).values())
    assert ts_ops == contract_ops


def test_ts_types_cover_required_contract_fields(repo_root):
    ts_source = (repo_root / "packages" / "contracts" / "src" / "index.ts").read_text(encoding="utf-8")
    # Core interfaces that the frontend depends on must be exported.
    for name in (
        "Provenance",
        "MeResponse",
        "DatasetSummary",
        "PerturbationSummary",
        "PredictionHeader",
        "VectorDescriptor",
        "EvalMetricsResponse",
        "ModelMetrics",
        "ALRun",
        "ALRound",
        "ALRunDetailResponse",
        "ALSimulationResponse",
        "BlindOracleResponse",
    ):
        assert f"export interface {name}" in ts_source or f"export type {name}" in ts_source, name
    assert "PREDICTED" in ts_source and "OBSERVED" in ts_source and "BASELINE" in ts_source


def test_json_schemas_are_valid_and_reference_provenance(repo_root):
    schemas_dir = repo_root / "packages" / "contracts" / "schemas"
    files = sorted(schemas_dir.glob("*.json"))
    assert {f.name for f in files} >= {"provenance.schema.json", "prediction-header.schema.json", "ledger-entry.schema.json"}
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        assert isinstance(doc, dict)
        assert "$schema" in doc or "type" in doc
    prov = json.loads((schemas_dir / "provenance.schema.json").read_text(encoding="utf-8"))
    props = prov.get("properties", {})
    for key in ("dataset_version", "model_checkpoint_hash", "code_commit"):
        assert key in props
