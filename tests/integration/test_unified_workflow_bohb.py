from phase_agent.configuration.session.apply_config_revision import apply_config_revision
from phase_agent.configuration.session.confirm_config_snapshot import confirm_config_snapshot
from phase_agent.configuration.session.create_config_draft import create_config_draft
from phase_agent.configuration.defaults.default_layered_search_config import default_layered_search_config
from phase_agent.persistence.ledger.phase_data_manager import PhaseDataManager
from phase_agent.runtime import run_workflow
import pytest
from tests.test_decision_team import with_specialists


H = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def _session(boundary, *, selection_policy='finite_pool_kde'):
    draft = create_config_draft(default_layered_search_config(boundary=boundary))
    draft = apply_config_revision(draft, {
        "bohb.selection_policy": selection_policy,
        "calculation.mlip_version": "m1", "dft.parameters": {"encut": 520},
        "convergence.hull_tolerance": .01,
        "convergence.minimum_dft_validations": 1,
        "convergence.coverage_threshold": .9,
    })
    return confirm_config_snapshot(draft, user_confirmed=True)


def _bohb_action(task_key):
    return {
        "tool": "allocate_mc_bohb", "task_key": task_key, "budget": 0,
        "parameters": {"focus_regions": ["O3:x=1"], "exploration_fraction": .1,
                       "mc_budget": 90, "dft_budget": 0, "generation_quotas": {}},
        "reason": "search the recommended region",
    }


def test_legacy_bohb_request_without_phase_evidence_is_blocked(tmp_path):
    boundary = {"P": ["O3"], "H": {"O3": [H]}, "TM_ratio": {"Fe": 1}}
    manager = PhaseDataManager(boundary)
    manager.add_branch(P="O3", H=H, x=1, T=["Fe"], composition={"Na": 1, "Fe": 1, "O": 2})
    session = _session(boundary)
    common = dict(
        manager=manager, phase_references={}, run_config={"state_path": str(tmp_path / "state.json")},
        config_session=session, execution_mode="autonomous", max_steps=1,
    )
    first = run_workflow(**common, agent_client=with_specialists(lambda _: _bohb_action("round-1")))
    assert first["status"] == "rejected"
    assert "MC候选或冻结Relax凸包缺失" in first["reason"]
    assert "execution" not in first["events"][0]
    assert not first["state"].get("pending_tasks")
    assert not first["state"].get("budget_reservations")


def test_public_entry_uses_default_calculation_handler(tmp_path):
    boundary = {"P": ["O3"], "H": {"O3": [H]}, "TM_ratio": {"Fe": 1}}
    manager = PhaseDataManager(boundary); calls = []
    action = {"tool": "run_calculation_stage", "task_key": "check-1", "target_ids": ["S1"],
              "stage": "simple_check", "parameters": {}, "budget": .05, "reason": "screen"}
    result = run_workflow(
        manager, {}, {"state_path": str(tmp_path / "state.json")}, _session(boundary),
        dispatcher=lambda task: calls.append(task) or {**task, "status": "completed", "actual_cost": .03},
        agent_client=with_specialists(lambda _: action), execution_mode="autonomous", max_steps=1,
    )
    assert len(calls) == 1
    assert result["status"] == "completed"
    assert result["state"]["budget_usage"]["total_relative_cost"] == .03


def test_agent_cannot_take_over_bohb_branch_or_fidelity(tmp_path):
    boundary = {"P": ["O3"], "H": {"O3": [H]}, "TM_ratio": {"Fe": 1}}
    manager = PhaseDataManager(boundary)
    manager.add_branch(P="O3", H=H, x=1, T=["Fe"], composition={"Na": 1, "Fe": 1, "O": 2})
    action = _bohb_action("illegal"); action["parameters"]["branch_ids"] = ["B1"]
    result = run_workflow(
        manager, {}, {"state_path": str(tmp_path / "state.json")}, _session(boundary),
        agent_client=with_specialists(lambda _: action), execution_mode="autonomous", max_steps=1,
    )
    assert result["status"] == "rejected"
    assert "execution" not in result["events"][0]
    assert not result["state"].get("pending_tasks")
    assert not result["state"].get("budget_reservations")
    from phase_agent.policies.validate_tool_action import validate_tool_action
    checked = validate_tool_action(
        action, {}, _session(boundary),
        {"allocate_mc_bohb": {"handler": lambda **kwargs: None}},
    )
    assert not checked["valid"]
    assert "bohb_owned_fields_forbidden:branch_ids" in checked["errors"]
    assert "round_scheduler" not in result["state"]


def test_public_entry_does_not_prepare_mc_without_phase_evidence(tmp_path):
    boundary = {"P": ["O3"], "H": {"O3": [H]}, "TM_ratio": {"Fe": 1}}
    manager = PhaseDataManager(boundary)
    manager.add_branch(P="O3", H=H, x=1, T=["Fe"], composition={"Na": 1, "Fe": 1, "O": 2})

    class Runner:
        def __init__(self): self.prepared = []
        def collect_results(self, state): return []
        def prepare(self, state):
            self.prepared = [item["task_id"] for item in state["pending_tasks"]]
            return {"status": "prepared", "state": state, "batch": {"task_ids": self.prepared}}

    runner = Runner()
    result = run_workflow(
        manager, {}, {"state_path": str(tmp_path / "state.json")}, _session(boundary),
        agent_client=with_specialists(lambda _: _bohb_action("round-slurm")), execution_mode="autonomous",
        max_steps=1, task_runner=runner,
    )
    assert result["status"] == "rejected"
    assert "MC候选或冻结Relax凸包缺失" in result["reason"]
    assert not result["state"].get("budget_reservations")
    assert runner.prepared == []
    assert not result["state"].get("pending_tasks")


def test_public_entry_creates_budgeted_dft_child_tasks_from_qbc(tmp_path):
    from hashlib import sha256
    from ase import Atoms
    from ase.io import write

    boundary = {"P": ["O3"], "H": {"O3": [H]}, "TM_ratio": {"Fe": 1}}
    manager = PhaseDataManager(boundary)
    branch_id = manager.add_branch(P="O3", H=H, x=1, T=["Fe"], composition={"Na": 1, "Fe": 1, "O": 2})
    frame = tmp_path / "candidate.vasp"
    atoms = Atoms("Na10Fe10O20", scaled_positions=[[i / 40, 0, 0] for i in range(40)], cell=[40, 5, 5], pbc=True)
    write(frame, atoms)
    digest = sha256(frame.read_bytes()).hexdigest()
    structure_id = manager.add_structure(
        branch_id=branch_id, arrangement={"order": 1}, source_path=frame, metadata={"atom_count": 40}
    )
    state = {
        "active_model_version": "m1",
        "tasks": [{
            "task_id": "relax-1", "stage": "relax_and_feature", "status": "completed",
            "model_version": "m1", "structure_id": structure_id, "branch_id": branch_id,
            "outputs": {
                "structure_checksum": digest,
                "extrapolation_monitor": {
                    "extrapolation_failure": False, "failures": [],
                    "final_feature_difference": 0.2, "feature_difference_threshold": 1.0,
                },
            },
        }, {
            "task_id": "mc-1", "stage": "deep_search", "status": "completed",
            "model_version": "m1", "structure_id": structure_id, "branch_id": branch_id,
            "outputs": {"structure_path": str(frame), "structure_checksum": digest,
                        "qbc": {"status": "completed", "f_std_max": .3, "energy_std": .02}},
        }],
        "phase_diagrams": {"mlip": {
            "status": "completed", "model_version": "m1", "version": "h1",
            "entries": [
                {"composition": {"Fe": 1, "O": 2}, "eform_per_O2": 0, "phase": "O3", "is_stable": False},
                {"composition": {"Na": 2, "Fe": 1, "O": 2}, "eform_per_O2": 0, "phase": "O3", "is_stable": False},
                {"composition": {"Na": 1, "Fe": 1, "O": 2}, "eform_per_O2": -0.1, "phase": "O3", "is_stable": False, "structure_sha256": digest},
            ],
        }},
    }
    for index, entry in enumerate(state["phase_diagrams"]["mlip"]["entries"]):
        entry.update(record_id=f"r{index}", source_version="m1")
    state["phase_diagrams"]["mlip"]["entries"][-1].update(
        structure_id=structure_id, structure_path=str(frame), atom_count=40,
        phase_identification_status="identified", ehull=0.01, ehull_unit="eV/atom", x_Na_per_O2=1.0,
    )
    action = {
        "tool": "select_dft_candidates", "task_key": "dft-select-1",
        "target_ids": [structure_id], "budget": 0,
        "parameters": {"decisions": [{
            "candidate_id": structure_id, "action": "DFT_SINGLE_POINT", "reason": "high disagreement"
        }], "global_action": "CONTINUE_DATA_COLLECTION"},
        "reason": "label uncertain near-hull candidate",
    }
    session = _session(boundary)
    result = run_workflow(
        manager, {}, {"state_path": str(tmp_path / "state.json")}, session,
        state=state, agent_client=with_specialists(lambda _: action), execution_mode="autonomous", max_steps=1,
    )
    assert result["status"] == "tasks_in_progress", result.get("events")
    task = result["state"]["pending_tasks"][0]
    assert task["stage"] == "dft_single_point"
    assert task["structure_id"] == structure_id
    assert task["parameters"] == {
        "encut": 520,
        "incar_settings": {"relax": {"EDIFF_PER_ATOM": 5e-5}, "static": {"EDIFF_PER_ATOM": 5e-5}},
        "kpoints_settings": {"relax": {"reciprocal_density": 64}, "static": {"reciprocal_density": 100}},
    }
    assert result["state"]["budget_reservations"][task["task_key"]]["reserved_cost"] == 30.0


def test_recovered_dft_without_final_structure_updates_ledger_but_not_hull(tmp_path):
    boundary = {"P": ["O3"], "H": {"O3": [H]}, "TM_ratio": {"Fe": 1}}
    manager = PhaseDataManager(boundary)
    branch = manager.add_branch(P="O3", H=H, x=1, T=["Fe"], composition={"Fe": 1})
    structure = manager.add_structure(branch_id=branch, arrangement={"order": 1}, composition={"Fe": 1})
    manager.save(tmp_path / "ledger.json")
    task = {
        "task_id": "DFT1", "task_key": "DK1", "structure_id": structure,
        "object_id": structure, "stage": "dft_single_point", "status": "pending",
    }
    state = {
        "tasks": [task], "pending_tasks": [task],
        "budget_reservations": {"DK1": {
            "task_key": "DK1", "stage": "dft_single_point", "status": "reserved",
            "reserved_cost": 30.0,
        }},
    }
    recovered = [{
        **task, "status": "completed", "converged": True, "actual_cost": 28.0,
        "outputs": {"energy": -8.0, "final_frame_mlip_energy": -7.998, "energy_unit": "eV", "dft_code": "VASP", "dft_version": "6.5.1"},
        "result_path": str(tmp_path / "dft"),
    }]
    result = run_workflow(
        manager, {}, {
            "state_path": str(tmp_path / "state.json"),
            "ledger_path": str(tmp_path / "ledger.json"),
            "phase_diagram_directory": str(tmp_path / "hulls"),
        }, _session(boundary), state=state, recovered_results=recovered,
        agent_client=None, execution_mode="autonomous", max_steps=1,
    )
    history = manager.data["structures"][structure]["stage_history"]["dft_single_point"]
    assert len(history) == 1
    diagrams = result["state"]["phase_diagrams"]
    assert "dft" not in diagrams
    assert not diagrams["mlip"]["entries"]
    assert not list((tmp_path / "hulls").rglob("phase_diagram_dft_*"))
    record = result["state"]["phase_records"][0]
    assert record["phase_identification_status"] == "unknown"
    assert record["status"] == "pending_phase_identification"
    assert result["state"]["dft_mlip_comparisons"][0]["status"] == "not_evaluated"
    assert record["phase_identification"]["reason"] == "final_structure_missing"
    assert result["state"]["coverage"]
    assert result["state"]["agent_state_summary"]["completed_task_keys"] == ["DK1"]
    assert result["state"]["budget_usage"]["total_relative_cost"] == 28.0
    assert result["state"]["final_frame_dft_errors"][0]["error_ev_per_atom"] == pytest.approx(.002)
    assert (tmp_path / "ledger.json").is_file()
