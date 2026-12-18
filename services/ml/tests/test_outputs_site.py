"""Tests for the static outputs results website generator (:mod:`virtualcell_ml.outputs_site`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = REPO_ROOT / "outputs"


def _load_site_data(site_dir: Path) -> dict:
    raw = (site_dir / "data" / "site_data.js").read_text(encoding="utf-8")
    prefix = "window.VCELL_SITE_DATA = "
    assert raw.startswith(prefix)
    return json.loads(raw[len(prefix) :].rstrip().rstrip(";"))


@pytest.fixture(scope="module")
def built_site(tmp_path_factory):
    if not (OUTPUTS_DIR / "summary.json").is_file():
        pytest.skip("outputs/ bundle not built")
    from virtualcell_ml.outputs_site import build_outputs_site

    site_dir = tmp_path_factory.mktemp("vcell-site")
    manifest = build_outputs_site(OUTPUTS_DIR, site_dir=site_dir)
    return site_dir, manifest


def test_site_files_and_manifest(built_site):
    site_dir, manifest = built_site
    for rel in ("index.html", "assets/style.css", "assets/app.js", "data/site_data.js", "site_manifest.json"):
        assert (site_dir / rel).is_file(), rel
    assert manifest["overall_pass"] is True
    assert manifest["schema"] == "vcell-outputs-site-v1"
    assert manifest["counts"]["genes"] == 192
    assert manifest["counts"]["perturbations"] == 140
    assert manifest["counts"]["audit_checks"] == 37
    assert manifest["counts"]["unseen_runs"] == 8
    assert manifest["n_files"] >= 4


def test_site_data_payload(built_site):
    site_dir, _ = built_site
    data = _load_site_data(site_dir)
    assert data["expected_outcome"]["overall_pass"] is True
    assert data["labels"] == {"predicted": "PREDICTED", "observed": "OBSERVED"}
    assert len(data["verdicts"]) == 5
    assert all(v["pass"] for v in data["verdicts"])

    s2 = data["stage2"]
    assert s2["blind_seed"] == 2026 and s2["n_seeds"] == 6
    assert s2["blind_seeds"] == "2026, 9945, 17864, 25783, 33702, 41621"
    for line in ("K562", "RPE1"):
        assert s2["per_line"][line]["stage2_pass"] is True
        for policy in ("adaptive", "random", "linear"):
            assert len(s2["curves"][line][policy]) == 11
    assert len(data["stage1"]["aggregate"]) == 4
    assert len(data["stage1"]["comparisons"]) == 15

    unc = data["uncertainty"]
    for line in ("K562", "RPE1"):
        assert len(unc["points"][line]["adaptive"]["x"]) == 192
        assert len(unc["points"][line]["adaptive"]["y"]) == 192

    unseen = data["unseen"]
    assert len(unseen["rows"]) == 8
    assert unseen["fresh_pass_count"] == sum(1 for r in unseen["rows"] if r["pass"])

    assert len(data["ablations"]["stage1_rows"]) == 5
    assert len(data["ablations"]["stage2_rows"]) == 12
    checks = data["correctness"]["checks"]
    assert len(checks) == 37 and all(c["passed"] for c in checks)


def test_gene_activity_payload(built_site):
    import pandas as pd

    site_dir, _ = built_site
    data = _load_site_data(site_dir)
    ga = data["gene_activity"]
    assert len(ga["genes"]) == 192
    assert len(ga["perturbations"]) == 140
    assert len(ga["activity"]) == 140
    for act in ga["activity"]:
        assert len(act["a"]) == 192 and len(act["sd"]) == 192 and len(act["o"]) == 192

    held = [p for p in ga["perturbations"] if p["is_held_out"]]
    assert len(held) == 47
    observed_perts = [a for a in ga["activity"] if any(v is not None for v in a["o"])]
    assert len(observed_perts) == 47
    by_id = {a["p"]: a for a in ga["activity"]}
    train = next(p for p in ga["perturbations"] if p["split"] == "train")
    assert all(v is None for v in by_id[train["perturbation_id"]]["o"])

    # spot-check values against the combined parquet (canonical gene_id order)
    df = pd.read_parquet(OUTPUTS_DIR / "gene_activity" / "gene_activity_all.parquet")
    test_pert = next(p for p in ga["perturbations"] if p["is_test"])
    pid = test_pert["perturbation_id"]
    sub = df[df["perturbation_id"] == pid].sort_values("gene_id").reset_index(drop=True)
    act = by_id[pid]
    for idx in (0, 17, 191):
        assert abs(act["a"][idx] - round(float(sub["predicted_activity"].iloc[idx]), 4)) <= 1e-9
        assert abs(act["sd"][idx] - round(float(sub["predicted_sd_calibrated"].iloc[idx]), 4)) <= 1e-9
        assert abs(act["o"][idx] - round(float(sub["observed_activity"].iloc[idx]), 4)) <= 1e-9

    assert len(ga["hotspots"]) == 192
    assert len(ga["regions"]) == 3
    assert len(ga["heldout"]) == 23


def test_site_html_and_js_are_self_contained(built_site):
    site_dir, _ = built_site
    html = (site_dir / "index.html").read_text(encoding="utf-8")
    js = (site_dir / "assets" / "app.js").read_text(encoding="utf-8")
    assert "Perturbation outputs for unseen data" in html
    assert "Gene activity on the cell body" in html
    assert "not subcellular localization" in html
    assert "PREDICTED" in html and "OBSERVED" in html
    assert "data/site_data.js" in html
    # no external CDN / network dependencies (SVG namespace URI is not a fetch)
    assert "http://" not in html and "https://" not in html
    assert "https://" not in js
    assert "http://" not in js.replace("http://www.w3.org/2000/svg", "")
    for section in ("stage1", "stage2", "uncertainty", "gene-activity", "correctness", "downloads"):
        assert 'id="' + section + '"' in html


def test_site_build_is_deterministic(built_site, tmp_path):
    from virtualcell_ml.outputs_site import build_outputs_site

    site_dir, _ = built_site
    second = tmp_path / "site2"
    build_outputs_site(OUTPUTS_DIR, site_dir=second)
    for rel in ("index.html", "assets/style.css", "assets/app.js", "data/site_data.js"):
        assert (site_dir / rel).read_bytes() == (second / rel).read_bytes(), rel


def test_missing_summary_raises(tmp_path):
    from virtualcell_ml.outputs_site import build_outputs_site

    with pytest.raises(FileNotFoundError):
        build_outputs_site(tmp_path)
