from types import SimpleNamespace


def recovered_first_search():
    return {
        "confirmed_config_version": "c1",
        "active_model_version": "m1",
        "tasks": [{"stage": "deep_search", "status": "completed", "model_version": "m1"}],
        "phase_diagrams": {"mlip": {"status": "completed", "model_version": "m1",
                                     "entries": [{"id": "frame"}]}},
    }


def test_both_start_with_relax_mc_and_history_can_train_after_approved_sampling(monkeypatch):
    from phase_agent.science.history_dft import planning, offline
    from phase_agent.policies.recovery_transition import post_recovery_tools
    from phase_agent.tools.workflows.initial_tool_proposal import _deterministic_cold_start_action

    def no_early_archive(*args):
        raise AssertionError("search must precede archive selection")

    monkeypatch.setattr(planning, "plan_training_batch", no_early_archive)
    allowed = ["update_mlip", "prepare_local_batch_files"]
    context = {"manager": SimpleNamespace(data={"branches": {"b": {"det_H": 2}}}),
               "decision_context": {}}
    state = {"confirmed_config_version": "c1", "dedup_gate": {"status": "ready"}}
    config = {"history_dft": {"enabled": True}}
    for options in ({}, config):
        action = _deterministic_cold_start_action(state, options, allowed, context=context)
        assert action["operation"] == "prepare_relax_mc_batch"
        assert action["parameters"]["bundle_post_mc_dft"] is False
    returned = recovered_first_search()
    returned.update(confirmed_config=config, post_recovery_next_step_pending=True)
    assert "update_mlip" not in post_recovery_tools(returned)
    assert _deterministic_cold_start_action(returned, config, allowed, context=context) is None
    returned["history_dft_replacements"] = [{"history_record_id": "approved"}]
    assert "update_mlip" in post_recovery_tools(returned)
    monkeypatch.setattr(planning, "plan_training_batch", lambda *args: ({"selected": ["frame"]}, {}))
    monkeypatch.setattr(offline, "history_only_partition", lambda *args: ({}, []))
    action = _deterministic_cold_start_action(returned, config, allowed, context=context)
    assert action["tool"] == "update_mlip"
    assert _deterministic_cold_start_action(returned, {}, allowed, context=context) is None

    def invalid_archive(*args):
        raise ValueError("bad archive")

    monkeypatch.setattr(planning, "plan_training_batch", invalid_archive)
    assert _deterministic_cold_start_action(returned, config, allowed, context=context) is None
    assert context["decision_context"]["history_dft_startup_diagnostic"] == "bad archive"


def test_worker_cannot_invent_history_binding():
    import pytest
    from phase_agent.persistence.ledger.result_validation import history_refresh_composition, InvalidScientificResult

    with pytest.raises(InvalidScientificResult, match="history_replacement_binding_mismatch"):
        history_refresh_composition({"status": "completed", "history_replacement_ids": ["A"]}, bound_task={})


def test_output_rows_do_not_borrow_sibling_frame():
    from phase_agent.analysis.feedback.out_data import _structure_rows

    state = {"active_model_version": "m", "tasks": [{"task_id": "a", "structure_id": "parent",
             "stage": "relax_and_feature", "status": "completed", "input_structure_sha256": "a"},
            {"task_id": "b", "structure_id": "parent", "stage": "relax_and_feature",
             "status": "completed", "input_structure_sha256": "b"}],
            "phase_diagrams_by_model": {"m": {"entries": [
                {"structure_id": "parent", "structure_sha256": "a", "ehull": 0.1},
                {"structure_id": "parent", "structure_sha256": "b", "ehull": 0.2}]}}}
    rows = {row["task_id"]: row for epoch in _structure_rows(state).values() for row in epoch}
    assert rows["a"]["ehull_eV_per_atom"] == 0.1
    assert rows["b"]["ehull_eV_per_atom"] == 0.2


def test_extxyz_dataset_requires_explicit_quality_and_sources(tmp_path):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from phase_agent.science.history_dft.archive import load_archive
    from phase_agent.science.history_dft.pool import build_pool

    frames = []
    for i in range(20):
        atoms = Atoms("LiO", positions=[[0, 0, 0], [1 + i * 0.02, 0, 0]], cell=[5, 5, 5], pbc=True)
        atoms.info.update(source_group=f"group-{i}", task_id=f"task-{i}", phase="P",
                          status="completed", converged=True, checks_passed=True)
        atoms.calc = SinglePointCalculator(atoms, energy=-1.0, forces=[[0, 0, 0], [0, 0, 0]])
        frames.append(atoms)
    path = tmp_path / "data.extxyz"
    write(path, frames, format="extxyz")
    archive = load_archive(path, system_id="Li-O", protocol_id="dft")
    pool = build_pool(archive["records"], system_id="Li-O", protocol_id="dft", seed=2026)
    assert len(pool["train"]) + len(pool["valid"]) + len(pool["test"]) == 20
    del frames[0].info["checks_passed"]
    write(path, frames, format="extxyz")
    archive = load_archive(path, system_id="Li-O", protocol_id="dft")
    pool = build_pool(archive["records"], system_id="Li-O", protocol_id="dft", seed=2026)
    assert len(pool["rejected"]) == 1
    for atoms in frames:
        atoms.calc = None
        atoms.info["REF_energy"] = -3.0
        atoms.new_array("REF_forces", __import__("numpy").zeros((2, 3)))
    write(path, frames, format="extxyz")
    assert load_archive(path, system_id="Li-O", protocol_id="dft")["records"][0]["energy"] == -3.0


def test_competing_phase_cannot_use_other_frame_of_same_parent():
    from phase_agent.analysis.convergence.single_point_validation import competing_phase_validation

    entries = [{"structure_id": "parent", "structure_sha256": "a", "phase": "P",
                "composition": {"Li": 1, "O": 1}, "normalized_total_energy": -2.0},
               {"structure_id": "other", "structure_sha256": "c", "phase": "Q",
                "composition": {"Li": 1, "O": 1}, "normalized_total_energy": -1.98}]
    state = {"phase_diagrams_by_model": {"m": {"status": "completed", "model_version": "m", "entries": entries}},
             "dft_dataset_records": [{"task_id": "t1", "structure_sha256": "wrong"},
                                     {"task_id": "t2", "structure_sha256": "c"}]}
    paired = [{"task_id": "t1", "structure_id": "parent", "phase": "P", "composition": '{"Li":1,"O":1}',
               "mlip_energy_eV_per_atom": -1.0, "dft_energy_eV_per_atom": -1.0},
              {"task_id": "t2", "structure_id": "other", "phase": "Q", "composition": '{"Li":1,"O":1}',
               "mlip_energy_eV_per_atom": -0.99, "dft_energy_eV_per_atom": -0.99}]
    result = competing_phase_validation(state, paired, model_version="m", gap=0.03)
    assert result["status"] == "missing_evidence"
    assert result["required_dft_structure_ids"] == ["parent"]
