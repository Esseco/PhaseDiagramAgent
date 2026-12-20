import csv

import pytest
from pathlib import Path

from phase_agent.analysis.feedback.analysis_publication import publish_analysis_products
from phase_agent.analysis.feedback.analysis_output_organization import write_latest_guide
from phase_agent.analysis.feedback.thermodynamic_publication import COMPOSITIONS, KIND
from phase_agent.analysis.feedback.versioned_products import validate_bundle
from phase_agent.analysis.phase.mp_global_ehull import CompetingPhaseRepo, reference_protocol


def test_global_ehull_reports_only_verified_compositions(tmp_path):
    path = tmp_path / "references.json"
    config = {
        "mp_competing_phases": {
            "enabled": True,
            "protocol_id": "test-protocol",
            "max_arity": 3,
            "shared_repo_path": str(path),
        }
    }
    protocol = reference_protocol(config)
    refs = [
        {"composition": {"Na": 1}, "dft_energy_eV": -1, "geometry_sha256": "na"},
        {"composition": {"Mn": 1}, "dft_energy_eV": -2, "geometry_sha256": "mn"},
        {"composition": {"O": 2}, "dft_energy_eV": -4, "geometry_sha256": "o"},
        {"composition": {"Na": 1, "Mn": 1, "O": 2}, "dft_energy_eV": -10, "geometry_sha256": "ref"},
    ]
    state = {
        "active_model_version": "base",
        "confirmed_config_version": "c1",
        "confirmed_config": config,
        "upload_layout": {"model_rounds": {"base": 1}},
        "mp_competing_reference_scope": {
            "protocol": protocol,
            "repo_path": str(path),
            "max_arity": 3,
            "elements": ["Mn", "Na", "O"],
            "required_ids": [row["geometry_sha256"] for row in refs],
        },
    }
    root = tmp_path / "analysis"
    latest = root / "latest" / KIND
    CompetingPhaseRepo(path).register(refs[:-1], protocol)
    publish_analysis_products(state, root)
    pending = state["analysis_publications"][KIND]
    assert pending["status"] == "not_ready" and pending["reference_scope"]["missing_count"] == 1
    assert not (latest / COMPOSITIONS).exists()

    CompetingPhaseRepo(path).register(refs[-1:], protocol)
    publish_analysis_products(state, root)
    assert state["analysis_publications"][KIND]["reason"] == "no_compatible_project_dft_results"
    assert not (latest / COMPOSITIONS).exists()

    row = {
        "task_id": "valid",
        "structure_id": "new",
        "composition": {"Na": 1, "Mn": 1, "O": 2},
        "stage": "dft_single_point",
        "status": "completed",
        "converged": True,
        "checks_passed": True,
        "energy_unit": "eV",
        "energy": -12.0,
        "model_version": "base",
    }
    state["dft_dataset_records"] = [
        row,
        {**row, "task_id": "duplicate", "energy": -8.0},
        {**row, "task_id": "old", "energy": -40.0},
        {**row, "task_id": "other", "composition": {"Na": 2, "Mn": 1, "O": 2}, "energy": -10.0},
    ]
    task = {"status": "completed", "config_version": "c1", "stage": "dft_single_point"}
    state["tasks"] = [
        {**task, "task_id": task_id} for task_id in ("valid", "duplicate", "other")
    ] + [{**task, "task_id": "old", "config_version": "c0"}]
    publish_analysis_products(state, root)
    manifest = validate_bundle(latest)
    assert set(manifest["files"]) == {COMPOSITIONS}
    with (latest / COMPOSITIONS).open(encoding="utf8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert set(rows[0]) == {"composition", "global_ehull_eV_per_atom"}
    by_composition = {row["composition"]: float(row["global_ehull_eV_per_atom"]) for row in rows}
    assert by_composition == pytest.approx({"NaMnO2": 0.0, "Na2MnO2": 0.6})
    assert (root / "epoch0" / KIND / "latest" / COMPOSITIONS).is_file()
    assert (Path(state["analysis_publications"][KIND]["directory"]) / COMPOSITIONS).is_file()
    write_latest_guide(root, state, {})
    assert f"{KIND}/{COMPOSITIONS}" in (root / "latest" / "README.md").read_text(encoding="utf8")
