"""Exercise two handoffs with synthetic branches, task outputs and remote returns."""

import shutil
from copy import deepcopy
from pathlib import Path

from pymatgen.core import Structure

from phase_agent.analysis.feedback.dft_result_products import record_dft_products
from phase_agent.analysis.phase.update_phase_diagram import update_phase_diagram
from phase_agent.configuration.defaults.default_mace_committee_config import (
    default_mace_committee_config,
)
from phase_agent.persistence.ledger.collect_calculation_results import _phase_record
from phase_agent.policies.branch_conditions import branch_entry_errors
from phase_agent.policies.model_generation import new_model_search_errors
from phase_agent.tools.local.prepare_local_batch_files import prepare_local_batch_files
from phase_agent.tools.local.review_candidate_command import review_candidate_command
from phase_agent.tools.local.training_handoff import advance_training_handoffs
from phase_agent.tools.relax_mc_batch.plan import attach_preview
from phase_agent.tools.relax_mc_batch.prepare import prepare_batch
from phase_agent.tools.relax_mc_batch.results import import_results
from phase_agent.tools.relax_mc_batch.run import run_batch
from phase_agent.tools.workflows.model_refresh_gate import advance_refresh, run_model_refresh_gate
from phase_agent.tools.workflows.prepare_remote_finetune import prepare_remote_finetune
from tests.test_parallel_remote_finetune import simulate_training_return
from tests.test_relax_mc_batch import add_synthetic_branches, fake_executor, fixture


def _search(context, action, monkeypatch):
    state = context["event_state"]
    action = attach_preview(action, state, context, context["effective_config"])
    prepared = prepare_batch(action=action, context=context)
    assert prepared["status"] == "prepared" and not prepared["submitted"]
    execute, calls = fake_executor(monkeypatch)
    done = run_batch(prepared["directory"], submit=True, batch_executor=execute)
    if done["status"] != "completed":
        failure = Path(prepared["directory"]) / "failure.json"
        raise AssertionError(
            failure.read_text(encoding="utf8") if failure.exists() else done.get("reason")
        )
    assert {stage for stage, _, _ in calls} == {"relax_and_feature", "deep_search"}
    returned = Path(prepared["expected_results_archive"])
    returned.parent.mkdir(exist_ok=True)
    shutil.copy2(done["archive"], returned)
    request = {"parameters": {"bundle_id": prepared["bundle_id"]}}
    imported = import_results(action=request, context={**context, "event_state": prepared["state"]})
    assert imported["status"] == "completed", imported.get("reason")
    current = imported["state"]
    assert current["active_dft_sampling"]["model_version"] == current["active_model_version"]
    cost = deepcopy(current["budget_usage"])
    repeated = import_results(action=request, context={**context, "event_state": current})
    assert repeated["status"] == "already_imported"
    assert current["budget_usage"] == cost
    return current


def _return_labels(state, manager, epoch):
    version = state["active_model_version"]
    for i, entry in enumerate(state["qbc_candidates"]):
        if entry["model_version"] != version:
            continue
        frame = Structure.from_file(entry["structure_path"])
        tid = f"mock-dft-{epoch}-{i}"
        forces = [[0.01, 0.0, 0.0]] * len(frame)
        species = [site.specie.symbol for site in frame]
        energy = -5.0 * len(frame)
        task = dict(
            task_id=tid,
            structure_id=entry["structure_id"],
            branch_id=entry.get("branch_id"),
            model_version=version,
            stage="dft_single_point",
            status="completed",
            converged=True,
        )
        state["tasks"].append(task)
        outputs = dict(
            structure=frame.as_dict(),
            structure_path=entry["structure_path"],
            composition=frame.composition.as_dict(),
            actual_phase="O3",
            energy=energy,
            training_energy=energy,
            energy_unit="eV",
            atom_count=len(frame),
            forces=forces,
            forces_unit="eV/angstrom",
            training_ready=True,
            training_frame_index=0,
            final_frame_index=0,
            final_frame_valid=True,
            magnetic_moments={
                "elements": species,
                "moments": [4.3 if el == "Fe" else 0 for el in species],
            },
        )
        task["outputs"] = outputs
        record_dft_products(
            state,
            task,
            lambda **_: dict(
                model_version=version,
                energy=energy + 0.2,
                energy_unit="eV",
                forces=forces,
                forces_unit="eV/angstrom",
            ),
            manager=manager,
        )
    assert state["new_dft_records"]
    assert all(row["branch_id"] for row in state["new_dft_records"])


def _train(state, config, monkeypatch, *, reserved=()):
    prepared = prepare_remote_finetune(state, config)
    assert prepared["status"] == "awaiting_remote_training", prepared.get("reason")
    assert not prepared["submitted"]
    state = prepared["state"]
    jobs = [
        j
        for j in state["remote_finetune_jobs"].values()
        if j["original_model_version"] == state["active_model_version"]
    ]
    assert len(jobs) == 1
    job = jobs[0]
    scope = job["report"]["dataset_scope"]
    ids = [*scope["data_ids"], *scope["validation_ids"], *scope["test_ids"]]
    ledger = {row["data_id"] for row in state["dft_training_records"]}
    assert len(ids) == len(set(ids))
    if reserved:
        from pymatgen.io.ase import AseAtomsAdaptor

        from phase_agent.science.training.prepare_pt_replay import split_geometry_id

        keys = {
            r["data_id"]: split_geometry_id(
                AseAtomsAdaptor.get_atoms(Structure.from_dict(r["structure"]))
            )
            for r in state["dft_training_records"]
        }
        frozen = {keys[k] for k in reserved}
        excluded = {k for k, v in keys.items() if v in frozen}
        assert set(reserved) < excluded  # The second search also relabelled a held-out frame.
        assert set(ids) == ledger - excluded
    else:
        assert set(ids) == ledger
    assert all(scope[key] for key in ("data_ids", "validation_ids", "test_ids"))
    if state.get("training_preflight_policy"):
        assert set(scope["test_ids"]) == set(job["report"]["independent_holdout"]["data_ids"])
    with monkeypatch.context() as local:
        simulate_training_return(job, local)
    state, waits = advance_training_handoffs(state, config)
    assert len(waits) == 1 and waits[0]["stage"] == "awaiting_activation_approval", waits
    version = waits[0]["candidate_model_version"]
    assert branch_entry_errors({"tool": "update_mlip"}, state)
    assert not branch_entry_errors(
        {
            "tool": "update_mlip",
            "parameters": {
                "action": "ACTIVATE_CANDIDATE_MODEL",
                "candidate_model_version": version,
            },
        },
        state,
    )
    approved = review_candidate_command(f"激活候选 {version} 原因：合成测试", state)
    state = approved["state"]
    assert state["active_model_version"] == version, approved["reason"]
    assert state["model_refresh"]["status"] == "approval_required"
    assert state["new_dft_records"] == []
    assert len(state["dft_training_records"]) == len(ledger)
    history = deepcopy(state["model_activation_history"])
    repeated = review_candidate_command(f"激活候选 {version} 原因：重放", state)
    assert repeated["state"]["model_activation_history"] == history
    return state


def _refresh(state, context):
    config = context["effective_config"]
    session = {
        "status": "confirmed",
        "confirmed_snapshot": {
            "config_version": context["config_version"],
            "config": {**config, "agent": {"allowed_tools": ["prepare_local_batch_files"]}},
        },
    }
    registry = {"prepare_local_batch_files": {"handler": prepare_local_batch_files}}
    proposal = run_model_refresh_gate(state, session, registry=registry, context=context)
    assert proposal["status"] == "awaiting_approval", (proposal["status"], proposal.get("reason"))
    prepared = run_model_refresh_gate(
        proposal["state"],
        session,
        registry=registry,
        context=context,
        human_feedback={"decision": "approve", "comment": "同意"},
    )
    assert prepared["status"] == "prepared", (prepared["status"], prepared.get("reason"))
    state = prepared["state"]
    refresh = state["model_refresh"]
    version = state["active_model_version"]
    assert refresh["task_ids"] and refresh["status"] == "waiting_results"
    candidates = {item["structure_sha256"]: item for item in refresh["plan"]["candidates"]}
    for task in state["tasks"]:
        if task["task_id"] not in refresh["task_ids"]:
            continue
        digest = task["input_structure_sha256"]
        candidate = candidates[digest]
        path = candidate["structure_path"]
        frame = Structure.from_file(path)
        threshold = 0.1 if candidate.get("ehull") is None or candidate["ehull"] <= 0.010 else 0.2
        prediction = dict(
            single_point_completed=True,
            forces=[[0.0, 0.0, 0.0]] * len(frame),
            forces_unit="eV/angstrom",
            structure_checksum=digest,
            mlip_version=version,
        )
        operation = task["parameters"]["model_refresh_operation"]
        assert operation == candidate["operation"]
        task.update(
            status="completed",
            converged=operation == "relax",
            checks_passed=True,
            outputs={
                **prediction,
                "structure_path": str(path),
                "energy": -5.2 * len(frame),
                "energy_unit": "eV",
                "composition": frame.composition.as_dict(),
                "actual_phase": "O3",
                "phase_identification": {
                    "status": "identified",
                    "phase": "O3",
                    "structure_sha256": digest,
                },
                "refresh_force_followup": dict(
                    force_max_ev_per_angstrom=0.0,
                    input_structure_sha256=digest,
                    threshold_ev_per_angstrom=threshold,
                    relaxed=False,
                    initial_prediction=prediction,
                ),
            },
        )
        if operation == "relax":
            task["outputs"].pop("refresh_force_followup")
            task["outputs"].pop("single_point_completed")
            task["outputs"].update(optimizer_converged=True, relax_stopped_normally=True)
        record = _phase_record(
            context["manager"], task["structure_id"], "r-" + task["task_id"], task["stage"], task
        )
        assert record, (task["stage"], task.get("model_refresh_id"), operation)
        state["phase_records"].append(record)
    diagram = update_phase_diagram(
        state["phase_records"], active_model_version=version, output_state=state
    )
    state["phase_diagrams"].update(diagram["diagrams"])
    state["phase_diagrams_by_model"].update(diagram["mlip_by_version"])
    state, reason = advance_refresh(state, manager=context["manager"])
    assert state["model_refresh"]["status"] == "completed", reason
    assert state["phase_diagrams"]["mlip"]["model_version"] == version
    return state


def test_two_epoch_handoff(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("ep")
    manager, state, config, context, action = fixture(root, count=3)
    config["python_environments"] = {"remote_mlip": "mace"}
    config["mlip_finetune"] = default_mace_committee_config()
    config["mlip_finetune"]["labels"]["include_stress"] = False
    state["confirmed_config"] = deepcopy(config)
    state["active_model"] = deepcopy(config["mlip"])
    state = _search(context, action, monkeypatch)
    _return_labels(state, manager, 1)
    state["active_model"].update(
        training_provenance_complete=True, training_data_ids=[], training_structure_hashes=[]
    )
    state["training_preflight_policy"] = {"independent_test_fraction": 0.1}
    state = _train(state, config, monkeypatch)
    (first_job,) = state["remote_finetune_jobs"].values()
    reserved = first_job["report"]["independent_holdout"]["data_ids"]
    assert first_job["activated"] and reserved
    # Next round uses ordinary grouped training. The independent test remains reserved.
    state.pop("training_preflight_policy", None)
    assert len(state["model_activation_history"]) == 1
    state = _refresh(state, {**context, "event_state": state})
    assert new_model_search_errors(state) == ["new_model_branch_generation_required"]
    old_branch_ids = set(manager.data["branches"])
    old_structure_ids = set(manager.data["structures"])
    add_synthetic_branches(root / "second", manager, 3)
    new_ids = sorted(set(manager.data["branches"]) - old_branch_ids)
    state.setdefault("generation_history", []).append(
        {
            "task_key": "add-branches",
            "model_version": state["active_model_version"],
            "refresh_plan_checksum": state["model_refresh"]["plan"]["checksum"],
            "new_branch_ids": new_ids,
            "registered_ids": sorted(set(manager.data["structures"]) - old_structure_ids),
        }
    )
    assert not new_model_search_errors(state, new_ids)
    config = {**config, "mlip": {**config["mlip"], **state["active_model"]}}
    context.update(effective_config=config, event_state=state)
    first = {row["data_id"] for row in state["dft_training_records"]}
    state = _search(context, {**action, "target_ids": new_ids, "task_key": "pack2"}, monkeypatch)
    _return_labels(state, manager, 2)
    state = _train(state, config, monkeypatch, reserved=reserved)
    assert first < {row["data_id"] for row in state["dft_training_records"]}
    assert len(state["model_activation_history"]) == 2
    state = _refresh(state, {**context, "event_state": state})
