import json
import threading
import time

from ase import Atoms
from ase.io import write

from phase_agent.agents.simulation.dft_recalculation import review
from phase_agent.agents.strategic.codex_team import guarded_submission
from phase_agent.configuration.defaults.default_layered_search_config import (
    default_layered_search_config,
)
from phase_agent.runtime.codex.context import ensure_codex_round_budget_review
from phase_agent.runtime.codex.team import call_team_tool
from phase_agent.runtime.ui_operations import UIOperations
from phase_agent.tools.local.prepare_dft_upload_batches import prepare_dft_upload_batches
from phase_agent.tools.remote.batch_runner import _upload_eligible
from phase_agent.tools.workflows.dft_failure_retry import (
    apply_retry_settings,
    mixing_retry_settings,
    scf_diagnostic_retry_settings,
)
from tests.test_codex_native_team import advice, make_control, team


def test_task_json_only_recovery_dir_recalc_and_budget_review(tmp_path):
    rec_dir = tmp_path / "task_001"
    rec_dir.mkdir()
    (rec_dir / "task.json").write_text(json.dumps({"task_id": "t-1"}), encoding="utf-8")

    atoms = Atoms("NaCoO2", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    atoms.set_cell([4.0, 4.0, 4.0])
    atoms.set_pbc(True)
    struct_path = tmp_path / "cand.cif"
    write(struct_path, atoms)

    original = {
        "task_id": "t-1",
        "stage": "dft_single_point",
        "input_path": str(rec_dir / "task.json"),
        "parameters": {},
    }
    params, script = mixing_retry_settings(original)
    assert script is None
    assert params["incar_settings"]["static"]["AMIX"] == 0.2
    assert params["incar_settings"]["static"]["BMIX"] == 0.0001

    scf_params, scf_script = scf_diagnostic_retry_settings(original, "nelm_200_slow_mixing")
    assert scf_script is None
    assert scf_params["incar_settings"]["static"]["NELM"] == 200
    assert scf_params["incar_settings"]["static"]["ISMEAR"] == 0
    assert scf_params["incar_settings"]["static"]["SIGMA"] == 0.05
    assert scf_params["incar_settings"]["static"]["AMIX"] == 0.1

    new_task = {"task_key": "retry-key-1"}
    apply_retry_settings(new_task, scf_params, scf_script)
    assert "reviewed_submit_script" not in new_task
    assert new_task["retry_repair_profile"] == "vasp_symmetry_single_gpu"

    state = {
        "confirmed_config_version": "c1",
        "active_model_version": "m1",
        "confirmed_config": {
            "budgets": default_layered_search_config()["budgets"],
        },
        "tasks": [
            {
                "task_id": "t-1",
                "task_key": "k-1",
                "stage": "dft_single_point",
                "status": "failed",
                "structure_path": str(struct_path),
            }
        ],
    }
    reviewed = review(state, ["t-1"])
    assert reviewed["review"]["unknown_cost_task_ids"] == []
    assert reviewed["review"]["estimated_relative_cost"] is not None

    act = ensure_codex_round_budget_review(
        {"tool": "restart_failed_task", "budget": 10},
        {"round_budget_evidence": {"required": True}},
    )
    assert act["round_budget_review"]["choice"] == "supplement_dft"


def test_retry_of_skips_unknown_extrapolation_and_local_generation_dedup_parent_filter(
    tmp_path, monkeypatch
):
    batch_root = tmp_path / "batches"
    batch_root.mkdir()
    state = {
        "active_model_version": "m1",
        "budget_reservations": {
            "k-retry": {"status": "reserved"},
            "k-dft": {"status": "reserved"},
            "k-relax": {"status": "reserved"},
        },
        "dedup_gate": {
            "status": "ready",
            "source": "local_generation_dedup",
            "valid_structure_ids": ["parent-1"],
        },
        "tasks": [
            {
                "task_id": "t-retry",
                "task_key": "k-retry",
                "stage": "dft_single_point",
                "status": "pending",
                "retry_of": "t-orig",
                "structure_id": "child-99",
                "structure_path": str(tmp_path / "missing.cif"),
            }
        ],
    }

    assert _upload_eligible(state, state["tasks"][0]) is True
    assert (
        _upload_eligible(
            state,
            {
                "task_id": "t-dft",
                "task_key": "k-dft",
                "stage": "dft_single_point",
                "status": "pending",
                "structure_id": "child-99",
            },
        )
        is True
    )
    assert (
        _upload_eligible(
            state,
            {
                "task_id": "t-relax",
                "task_key": "k-relax",
                "stage": "relax_and_feature",
                "status": "pending",
                "structure_id": "child-99",
            },
        )
        is False
    )

    monkeypatch.setattr(
        "phase_agent.evidence.dft_extrapolation.candidate_extrapolation",
        lambda *a, **kw: {"status": "unknown", "reason": "no_mlip_eval"},
    )
    monkeypatch.setattr(
        "phase_agent.evidence.unknown_gs_dft.is_authorized_unknown_gs_tasks",
        lambda *a, **kw: False,
    )
    prep_calls = {"n": 0}

    def _fake_prepare(*args, **kwargs):
        prep_calls["n"] += 1
        if prep_calls["n"] == 1:
            return {"status": "prepared", "batch": {"batch_id": "b-1"}, "state": state}
        return {"status": "no_tasks", "state": state}

    monkeypatch.setattr(
        "phase_agent.tools.local.prepare_dft_upload_batches.ManualUploadBatchRunner",
        lambda *a, **kw: type("R", (), {"prepare": _fake_prepare})(),
    )
    monkeypatch.setattr(
        "phase_agent.tools.local.prepare_dft_upload_batches.prepare_pycode_relax",
        lambda *a, **kw: {"status": "prepared"},
    )
    res = prepare_dft_upload_batches(
        action={"target_ids": ["t-retry"]},
        context={
            "event_state": state,
            "effective_config": {
                "upload_batches_directory": str(batch_root),
                "python_environments": {"remote_mlip": "current"},
            },
            "manager": None,
        },
    )
    assert res.get("reason") != "dft_extrapolation_unknown"
    assert prep_calls["n"] >= 1


def test_dft_failure_review_does_not_trap_submission_uncertain(tmp_path):
    control, _ = make_control(tmp_path)
    t = team(control)
    view = t.start(question="Review", consult=["exploration"])
    tid = view["team_id"]
    t.advise(tid, 1, advice(view))
    t.draft(tid, 1, {"tool": "pause_search"}, rationale="review")
    t.feedback(tid, 1, "accept", "accept")

    session = t._load(tid)
    session["status"] = "submission_uncertain"
    session["submission"] = {"status": "dft_failure_review"}
    t._save(session)

    control.propose_codex = lambda *a, **kw: {
        "reply": {"status": "awaiting_approval", "plan_id": "p-1", "proposal_hash": "h" * 64}
    }
    control.pending = lambda: {"count": 1, "state_version": "sv-1", "pending": []}
    resp = call_team_tool(control, "phase_team_propose", {"team_id": tid, "revision": 1})
    assert resp["status"] == "awaiting_approval"

    # Verify awaiting_remote_training marks submitted (not submission_uncertain)
    sess = t._load(tid)
    sess["status"] = "ready_to_propose"
    t._save(sess)
    res_remote = guarded_submission(
        control,
        t._action(t._load(tid)),
        lambda _before_dispatch: {"reply": {"status": "awaiting_remote_training"}},
    )
    assert res_remote["reply"]["status"] == "awaiting_remote_training"
    assert t._load(tid)["status"] == "submitted"

    # Verify approval_reconciliation_required recovers cleanly when unsettled is empty
    sess = t._load(tid)
    sess["status"] = "submission_uncertain"
    sess["submission"] = {"status": "approval_reconciliation_required"}
    t._save(sess)
    resp2 = call_team_tool(control, "phase_team_propose", {"team_id": tid, "revision": 1})
    assert resp2["status"] == "awaiting_approval"

    frozen_action = t._action(t._load(tid))
    res = guarded_submission(
        control,
        frozen_action,
        lambda _before_dispatch: {
            "reply": {"status": "dft_failure_review", "submitted": False, "steps_executed": 0}
        },
    )
    assert res["reply"]["status"] == "dft_failure_review"
    reloaded = t._load(tid)
    assert reloaded["status"] == "ready_to_propose"
    assert reloaded["submission"]["status"] == "dft_failure_review"


def test_phase_decide_invalid_data_does_not_lock_ui_operations(tmp_path):
    state_path = tmp_path / "state.json"
    state_path.write_text("{}", encoding="utf-8")
    ops = UIOperations(state_path, threading.RLock())
    ops.directory.mkdir(parents=True, exist_ok=True)
    bad_id = "a" * 32
    (ops.directory / f"{bad_id}.json").write_text(
        json.dumps(
            {
                "operation_id": bad_id,
                "route": "phase_decide",
                "status": "blocked",
                "created_at": "2026-11-23T00:00:00+00:00",
                "diagnostic": {"execution_effect": "unknown", "code": "invalid_data"},
            }
        ),
        encoding="utf-8",
    )

    submitted = ops.submit(
        lambda: {"status": "completed"},
        request_id="req-after-invalid-data",
        request={"route": "phase_decide", "decision": "approve"},
    )
    assert submitted["status"] in {"pending", "running", "completed"}
    for _ in range(50):
        cur = ops.get(submitted["operation_id"])
        if cur["status"] == "completed":
            break
        time.sleep(0.02)
    assert ops.get(submitted["operation_id"])["status"] == "completed"


def test_restart_failed_task_and_dft_inputs_fast_track_zero_subagents(tmp_path, monkeypatch):
    from phase_agent.agents.strategic.codex_team import CodexTeam

    control, context = make_control(tmp_path)
    state = {
        "confirmed_config_version": "c1",
        "active_model_version": "m1",
        "tasks": [
            {
                "task_id": "t-fail-1",
                "task_key": "k-fail-1",
                "stage": "dft_single_point",
                "status": "failed",
                "model_version": "m1",
                "config_version": "c1",
                "planned_relative_cost": 1.0,
            }
        ],
    }
    rev = review(state, ["t-fail-1"])
    orig_ctx = CodexTeam._context
    monkeypatch.setattr(
        CodexTeam,
        "_context",
        lambda self, **kw: {
            **orig_ctx(self, **kw),
            "allowed_tools": [
                *context["allowed_tools"],
                "restart_failed_task",
                "prepare_local_batch_files",
            ],
            "team_state": state,
        },
    )

    start_resp = call_team_tool(
        control,
        "phase_team_start",
        {"question": "Retry failed DFT task", "human_directed": True, "consult": []},
    )
    assert start_resp["requests"] == {}
    draft_resp = call_team_tool(
        control,
        "phase_team_draft",
        {
            "team_id": start_resp["team_id"],
            "revision": 1,
            "action": {
                "tool": "restart_failed_task",
                "target_ids": ["t-fail-1"],
                "budget": 2.0,
                "parameters": {
                    "repair_profile": "dft_recalculation",
                    "strategies": {"t-fail-1": "nelm_200_slow_mixing"},
                    "failure_evidence_digest": rev["review"]["failure_evidence_digest"],
                    "diagnosis": {
                        "assessment": "scf unconverged",
                        "recommendation": "return_to_strategic",
                        "evidence": ["execution.operation_outcome"],
                        "limitations": "single task",
                    },
                },
            },
            "rationale": "Retry failed DFT with dft_recalculation profile",
        },
    )
    assert draft_resp["status"] == "awaiting_human_input"
    assert draft_resp["draft"]["simulation_program_status"] == "passed"
    assert "requests" not in draft_resp

    # Also verify dft_inputs with extra keys/empty target_ids hits fast track
    draft_dft = call_team_tool(
        control,
        "phase_team_draft",
        {
            "team_id": start_resp["team_id"],
            "revision": 1,
            "replace_draft": True,
            "action": {
                "tool": "prepare_local_batch_files",
                "parameters": {"mode": "dft_inputs", "bundle_type": "dft_inputs"},
            },
            "rationale": "Pack pending DFT inputs",
        },
    )
    assert draft_dft["status"] == "awaiting_human_input"
    assert draft_dft["draft"]["simulation_program_status"] == "passed"


def test_generate_branches_revise_reuses_advice_without_rewaking(tmp_path, monkeypatch):
    from phase_agent.agents.strategic.codex_team import CodexTeam

    control, context = make_control(tmp_path)
    state = {"confirmed_config_version": "c1", "active_model_version": "m1"}
    orig_ctx = CodexTeam._context
    monkeypatch.setattr(
        CodexTeam,
        "_context",
        lambda self, **kw: {
            **orig_ctx(self, **kw),
            "allowed_tools": [*context["allowed_tools"], "generate_branches"],
            "team_state": state,
        },
    )
    t = team(control)
    start_resp = t.start(
        question="Generate branches",
        human_directed=True,
        consult=["exploration"],
        compact=True,
    )
    tid = start_resp["team_id"]
    t.advise(tid, 1, advice(start_resp, "exploration"), compact=True)
    t.draft(
        tid,
        1,
        {"tool": "generate_branches", "parameters": {}},
        rationale="Initial branch gen",
        compact=True,
    )
    rev = t.feedback(tid, 1, "revise", "Adjust branch count", human_directed=True, compact=True)
    assert rev["revision"] == 2
    assert rev["remaining_roles"] == []
    assert rev["registered_roles"] == ["exploration"]


def test_compact_action_history_strips_duplicate_previews_and_preserves_seals():
    from phase_agent.tools.workflows.compact_action_history import (
        compact_action_history,
        compact_state_history_once,
    )

    huge_preview = {
        "task_count": 100,
        "selected_structures": [{"id": f"s-{i}", "blob": "x" * 2000} for i in range(50)],
    }
    sealed_final = {
        "tool": "prepare_local_batch_files",
        "operation": "prepare_relax_mc_batch",
        "parameters": {"mode": "relax_mc_inputs", "relax_mc_preview": {"checksum": "seal"}},
        "_simulation_intent": {
            "tool": "prepare_local_batch_files",
            "parameters": {"mode": "relax_mc_inputs"},
        },
        "_decision_team": {
            "backend": "codex_native",
            "revision": 1,
            "human_review": [{"kind": "human_accept", "revision": 1}],
        },
    }
    action = {
        **sealed_final,
        "decision_context": {"giant": "y" * 50000},
        "parameters": {
            "mode": "relax_mc_inputs",
            "relax_mc_preview": huge_preview,
            "region_preview": huge_preview,
            "budget_preview": huge_preview,
        },
    }
    row = {
        "status": "completed",
        "state": {"tasks": [{"blob": "z" * 50000}]},
        "action": action,
        "final_action": sealed_final,
        "agent_proposal": {
            "decision_context": {"giant": "w" * 50000},
            "parameters": {"relax_mc_preview": huge_preview},
            "raw_action": action,
        },
    }
    raw_bytes = len(json.dumps(row).encode("utf-8"))
    compacted = compact_action_history(row)
    compact_bytes = len(json.dumps(compacted).encode("utf-8"))
    assert raw_bytes > 500_000
    assert compact_bytes < 5_000
    assert "state" not in compacted
    assert "decision_context" not in compacted["action"]
    assert compacted["action"]["_simulation_intent"] == sealed_final["_simulation_intent"]
    assert compacted["action"]["_decision_team"] == sealed_final["_decision_team"]
    assert compacted["final_action"] == sealed_final
    assert "relax_mc_preview" not in compacted["action"]["parameters"]
    assert "region_preview" not in compacted["action"]["parameters"]
    assert "budget_preview" not in compacted["action"]["parameters"]
    assert (
        compacted["action"]["parameters"]["relax_mc_preview_summary"]["selected_structure_count"]
        == 50
    )

    state = {
        "_history_compaction_version": 2,
        "decisions": [row],
        "event_history": [row],
        "action_records": [row],
        "invocations": {"inv-1": row},
    }
    assert compact_state_history_once(state) is True
    assert state["_history_compaction_version"] == 3
    assert len(json.dumps(state).encode("utf-8")) < 20_000


def test_human_directed_scientific_round_skips_simulation_subagent(tmp_path, monkeypatch):
    from phase_agent.agents.strategic.codex_team import CodexTeam

    control, context = make_control(tmp_path)
    state = {"confirmed_config_version": "c1", "active_model_version": "m1"}
    orig_ctx = CodexTeam._context
    monkeypatch.setattr(
        CodexTeam,
        "_context",
        lambda self, **kw: {
            **orig_ctx(self, **kw),
            "allowed_tools": [*context["allowed_tools"], "generate_branches"],
            "team_state": state,
        },
    )
    t = team(control)
    start_resp = t.start(
        question="Generate branches",
        human_directed=True,
        consult=["exploration"],
        compact=True,
    )
    tid = start_resp["team_id"]
    t.advise(tid, 1, advice(start_resp, "exploration"), compact=True)
    draft_resp = t.draft(
        tid,
        1,
        {"tool": "generate_branches", "parameters": {}},
        rationale="Human-directed branch gen",
        compact=True,
    )
    assert draft_resp["status"] == "awaiting_human_input"
    assert draft_resp["draft"]["simulation_program_status"] == "passed"
    assert "requests" not in draft_resp


def test_allocate_mc_bohb_and_branch_review_preflight_and_submitting_recovery(
    tmp_path, monkeypatch
):
    import pytest
    from phase_agent.agents.strategic.codex_team import CodexTeam

    act = ensure_codex_round_budget_review(
        {"tool": "allocate_mc_bohb", "budget": 5},
        {"round_budget_evidence": {"required": True}},
    )
    assert act["round_budget_review"]["choice"] == "new_search"

    control, context = make_control(tmp_path)
    state = {"confirmed_config_version": "c1", "active_model_version": "m1"}
    orig_ctx = CodexTeam._context
    monkeypatch.setattr(
        CodexTeam,
        "_context",
        lambda self, **kw: {
            **orig_ctx(self, **kw),
            "allowed_tools": [
                *context["allowed_tools"],
                "allocate_mc_bohb",
                "generate_branches",
            ],
            "decision_context": {
                **(orig_ctx(self, **kw).get("decision_context") or {}),
                "branch_pool_review_required": True,
            },
            "team_state": state,
        },
    )
    t = team(control)
    view = t.start(question="Allocate MC", human_directed=True, consult=[], compact=True)
    tid = view["team_id"]
    with pytest.raises(ValueError, match="invalid_mc_budget") as exc_bohb:
        t.draft(tid, 1, {"tool": "allocate_mc_bohb", "parameters": {}}, rationale="missing params")
    assert "invalid_exploration_fraction" in str(exc_bohb.value)

    with pytest.raises(ValueError, match="branch_pool_review_preflight_failed"):
        t.draft(tid, 1, {"tool": "generate_branches", "parameters": {}}, rationale="missing review")

    # Verify status='submitting' with submission.status='dft_failure_review' recovers cleanly
    t.draft(tid, 1, {"tool": "pause_search"}, rationale="pause")
    t.feedback(tid, 1, "accept", "ok")
    sess = t._load(tid)
    sess["status"] = "submitting"
    sess["submission"] = {"status": "dft_failure_review"}
    t._save(sess)
    control.propose_codex = lambda *a, **kw: {
        "reply": {"status": "awaiting_approval", "plan_id": "p-2", "proposal_hash": "h" * 64}
    }
    control.pending = lambda: {"count": 1, "state_version": "sv-2", "pending": []}
    resp = call_team_tool(control, "phase_team_propose", {"team_id": tid, "revision": 1})
    assert resp["status"] == "awaiting_approval"

    # Verify awaiting_remote_training marks submitted (not submission_uncertain)
    sess = t._load(tid)
    sess["status"] = "ready_to_propose"
    t._save(sess)
    res_remote = guarded_submission(
        control,
        t._action(t._load(tid)),
        lambda _before_dispatch: {"reply": {"status": "awaiting_remote_training"}},
    )
    assert res_remote["reply"]["status"] == "awaiting_remote_training"
    assert t._load(tid)["status"] == "submitted"

    # Verify approval_reconciliation_required recovers cleanly when unsettled is empty
    sess = t._load(tid)
    sess["status"] = "submission_uncertain"
    sess["submission"] = {"status": "approval_reconciliation_required"}
    t._save(sess)
    resp2 = call_team_tool(control, "phase_team_propose", {"team_id": tid, "revision": 1})
    assert resp2["status"] == "awaiting_approval"


def test_training_handoff_graph_detaches_heavy_state_from_sqlite(tmp_path):
    from phase_agent.graphs.recovery.training_handoff_graph import run_training_handoffs

    job_dir = tmp_path / "job_1"
    job_dir.mkdir()
    state_path = tmp_path / "state.json"
    state_path.write_text("{}", encoding="utf-8")
    heavy_tasks = [{"task_id": f"t-{i}", "blob": "x" * 2000} for i in range(600)]
    state = {
        "confirmed_config_version": "c1",
        "active_model_version": "m1",
        "tasks": heavy_tasks,
        "tiered_mc_state": {"big": "y" * 500_000},
        "remote_finetune_jobs": {
            "job-1": {"status": "submitted", "directory": str(job_dir)},
        },
    }
    updated, _ = run_training_handoffs(state, {}, state_path=state_path)
    assert updated["tasks"] == heavy_tasks
    assert updated["tiered_mc_state"] == state["tiered_mc_state"]
    sqlite_path = tmp_path / "langgraph_training.sqlite"
    assert sqlite_path.exists()
    assert sqlite_path.stat().st_size < 200_000
