import hashlib
from types import SimpleNamespace

import pytest
from ase import Atoms
from ase.io import write


def test_history_refresh_uses_actual_frame_composition(tmp_path):
    from phase_agent.persistence.ledger.collect_calculation_results import _phase_record

    path = tmp_path / "frame.vasp"
    write(path, Atoms("FeO2", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                      cell=[4, 4, 4], pbc=True), format="vasp")
    manager = SimpleNamespace(data={"structures": {"parent": {"branch_id": "b",
        "composition": {"Na": 1, "Fe": 1, "O": 2}}}, "branches": {"b": {"P": "O3"}}})
    result = {"stage": "relax_and_feature", "status": "completed", "model_refresh_id": "refresh",
              "model_version": "m", "history_replacement_ids": ["A"], "structure_path": str(path),
              "input_structure_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "parameters": {"model_refresh_operation": "predict"},
              "outputs": {"energy": -2, "energy_unit": "eV", "single_point_completed": True}}
    record = _phase_record(manager, "parent", "result", "relax_and_feature", result)
    assert record["composition"] == {"Fe": 1, "O": 2}
    assert manager.data["structures"]["parent"]["composition"]["Na"] == 1
    result["outputs"]["composition"] = {"Na": 1, "Fe": 1, "O": 2}
    with pytest.raises(ValueError, match="composition_mismatch"):
        _phase_record(manager, "parent", "result", "relax_and_feature", result)
    result["outputs"].pop("composition")
    path.write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="input_unavailable_or_changed"):
        _phase_record(manager, "parent", "result", "relax_and_feature", result)


def test_history_refresh_does_not_backfill_legacy_frame_phase(monkeypatch):
    from phase_agent.analysis.phase.refresh_identified_phases import refresh_identified_phases
    from phase_agent.analysis.convergence import mlip_relaxation

    monkeypatch.setattr(mlip_relaxation, "reconcile_relaxation_quality", lambda *args, **kwargs: None)
    state = {"tasks": [{"task_id": "history", "structure_id": "parent", "model_version": "m",
                       "stage": "relax_and_feature", "status": "completed",
                       "history_replacement_ids": ["A"], "outputs": {"energy": -2,
                       "actual_phase": "P3", "phase_identification": {"status": "identified"}}}],
             "phase_records": [{"structure_id": "parent", "model_version": "m", "energy_method": "mlip",
                                "energy": -2, "phase": None, "status": "pending_phase_identification"}]}
    refresh_identified_phases(state)
    assert state["phase_records"][0]["phase"] is None


def test_worker_cannot_override_history_frame_binding(tmp_path):
    from phase_agent.persistence.ledger.result_validation import InvalidScientificResult, validate_result_binding

    path = tmp_path / "frame.vasp"
    write(path, Atoms("FeO2", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                      cell=[4, 4, 4], pbc=True), format="vasp")
    prior = {"task_id": "t", "stage": "relax_and_feature", "status": "pending",
             "history_replacement_ids": ["A"], "structure_path": str(path),
             "input_structure_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for change in ({"history_replacement_ids": []}, {"structure_path": "other"},
                   {"input_structure_sha256": "other"}):
        with pytest.raises(InvalidScientificResult, match="history_replacement_binding_mismatch"):
            validate_result_binding({"status": "completed", **change}, prior)


def test_convergence_distinguishes_frames_sharing_a_parent():
    from phase_agent.tools.workflows.apply_scientific_feedback import _record_convergence_round

    first = {"structure_id": "parent", "structure_sha256": "a", "ehull": 0.0, "is_stable": True}
    second = {"structure_id": "parent", "structure_sha256": "b", "ehull": 0.1, "is_stable": False}
    before = {"mlip": {"version": "old", "entries": [first, second]}}
    after = {"mlip": {"version": "new", "entries": [second | {"ehull": 0.0, "is_stable": True},
                                                       first | {"ehull": 0.1, "is_stable": False}]}}
    for entries in (after["mlip"]["entries"], list(reversed(after["mlip"]["entries"]))):
        state = {"active_model_version": "m", "model_update_epochs": [{"model_version": "m"}]}
        _record_convergence_round(state, before, {"mlip": {**after["mlip"], "entries": entries}})
        assert state["convergence_history"][-1]["ground_state_unchanged"] is False
        assert state["model_update_epochs"][0]["hull_change"] == pytest.approx(0.1)
    missing = {"mlip": {**after["mlip"], "entries": [after["mlip"]["entries"][0],
                                                       {k: v for k, v in first.items() if k != "structure_sha256"}]}}
    state = {"active_model_version": "m", "model_update_epochs": [{"model_version": "m", "ground_state_unchanged": True}]}
    _record_convergence_round(state, before, missing)
    assert state["model_update_epochs"][0]["ground_state_unchanged"] is None
    assert state["convergence_history"][-1]["reason"] == "ambiguous_structure_frame_identity"
