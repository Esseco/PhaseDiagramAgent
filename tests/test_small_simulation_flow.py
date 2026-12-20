"""Small fake-only checks of consultation floors and deterministic Simulation."""

from copy import deepcopy
import json
import pytest

from phase_agent.agents.permissions import necessary_roles, missing_role_reasons
from phase_agent.agents.simulation.agent import (
    prepare_proposal,
    validate_frozen_plan,
    inspect_execution,
)
from phase_agent.agents.simulation.program_checks import dft_input_record
from phase_agent.graphs.decision_team.graph import request_with_langgraph
from tests.test_codex_native_team import make_control, team, advice
from tests.test_decision_team import FakeTeam, payload
from tests.test_simulation_agent import SimulationModel


def fixed():
    return (
        {
            "tool": "prepare_local_batch_files",
            "target_ids": ["T"],
            "parameters": {"mode": "dft_inputs"},
        },
        {
            "confirmed_config_version": "C",
            "active_model_version": "M",
            "tasks": [
                {
                    "task_id": "T",
                    "stage": "dft_relax",
                    "status": "pending",
                    "model_version": "M",
                    "structure_id": "S",
                }
            ],
        },
    )


@pytest.mark.parametrize(
    "action,roles",
    [
        ({"tool": "generate_branches"}, {"exploration"}),
        ({"tool": "select_dft_candidates"}, {"reliability"}),
        ({"tool": "update_mlip"}, {"reliability"}),
        ({"tool": "check_convergence"}, {"exploration", "reliability"}),
        ({"tool": "adjust_strategy"}, {"exploration", "reliability"}),
        ({"tool": "pause_search"}, set()),
        (
            {"tool": "prepare_local_batch_files", "parameters": {"mode": "unknown"}},
            {"exploration", "reliability"},
        ),
    ],
)
def test_role_floor(action, roles):
    assert set(necessary_roles(action)) == roles


def test_retry_only_skips_review_for_fixed_inputs_without_open_risk():
    action = {"tool": "restart_failed_task", "parameters": {"repair_profile": "dft_recalculation"}}
    assert set(necessary_roles(action)) == {"reliability"}
    assert necessary_roles(action, fixed_input=True) == {}
    context = {"round_budget_review_required": True}
    assert set(necessary_roles(action, fixed_input=True, context=context)) == {
        "exploration",
        "reliability",
    }


def test_fixed_dft_is_not_selecting_new_candidates():
    action, state = fixed()
    assert necessary_roles(action, state=state) == {}
    assert set(necessary_roles({"tool": "select_dft_candidates"}, state=state)) == {"reliability"}
    assert (
        dft_input_record({**action, "parameters": {"mode": "dft_inputs", "new_scope": True}}, state)
        is None
    )


def test_current_advice_and_handoff_not_cross_version():
    action = {"tool": "generate_branches"}
    opinion = {
        "role": "exploration",
        "snapshot_id": "S",
        "recommendation": "explore",
        "handoff_roles": ["reliability"],
    }
    assert set(missing_role_reasons(action, [opinion], snapshot_id="S")) == {"reliability"}
    assert set(missing_role_reasons(action, [opinion], snapshot_id="new")) == {
        "exploration",
        "reliability",
    }
    opinion["recommendation"] = "insufficient_evidence"
    assert "exploration" in missing_role_reasons(action, [opinion], snapshot_id="S")


def test_native_missing_roles_return_real_tasks_before_draft(tmp_path):
    control, context = make_control(tmp_path)
    context["allowed_tools"] = ["check_convergence", "pause_search"]
    t = team(control)
    started = t.start(question="Judge convergence", consult=[])
    view = t.draft(started["team_id"], 1, {"tool": "check_convergence"}, rationale="test")
    assert set(view["missing_roles"]) == {"exploration", "reliability"}
    assert set(view["requests"]) == {"exploration", "reliability"}
    assert not view.get("draft")
    for role in view["requests"]:
        t.advise(view["team_id"], 1, advice(view, role))
    reviewed = t.draft(view["team_id"], 1, {"tool": "check_convergence"}, rationale="test")
    assert reviewed["status"] == "awaiting_human_input"


def test_native_fixed_inputs_skip_model_task_but_keep_review(tmp_path):
    action, state = fixed()
    control, context = make_control(tmp_path)
    control.state_path.write_text(json.dumps(state), encoding="utf-8")
    context["allowed_tools"] = ["prepare_local_batch_files"]
    t = team(control)
    start = t.start(question="Prepare registered inputs", target_tool="prepare_local_batch_files")
    assert not start["requests"]
    view = t.draft(start["team_id"], 1, action, rationale="fixed list")
    assert view["status"] == "awaiting_human_input"
    assert "simulation" not in view["requests"]
    assert view["draft"]["action"]["_simulation_program"]["handler"] == "program"
    assert view["execution_approved"] is False


@pytest.mark.parametrize("mode, expected", [
    ("dft_inputs", {"reliability"}),
    ("relax_inputs", {"exploration"}),
    ("unknown", {"exploration", "reliability"}),
])
def test_deferred_local_review_uses_actual_scope(tmp_path, mode, expected):
    control, context = make_control(tmp_path)
    context["allowed_tools"] = ["prepare_local_batch_files"]
    t = team(control)
    start = t.start(question="Prepare inputs", target_tool="prepare_local_batch_files")
    assert not start["requests"]
    action = {"tool": "prepare_local_batch_files", "parameters": {"mode": mode}}
    draft = t.draft(start["team_id"], 1, action, rationale="Scope not yet frozen")
    assert set(draft["requests"]) == expected
    assert not draft.get("draft") and not draft["execution_approved"]


def test_fixed_inputs_still_require_review_for_open_risk(tmp_path):
    action, state = fixed()
    control, context = make_control(tmp_path)
    control.state_path.write_text(json.dumps(state), encoding="utf8")
    context["allowed_tools"] = [action["tool"]]
    context["decision_context"]["reliability_extrapolation_rounds"] = {
        "rounds": [{"direct_sampling_required": True}]
    }
    start = team(control).start(question="Prepare inputs", target_tool=action["tool"])
    assert set(start["requests"]) == {"reliability"}


def test_fixed_draft_cannot_skip_open_risk_via_empty_consult_list(tmp_path):
    action, state = fixed()
    control, context = make_control(tmp_path)
    control.state_path.write_text(json.dumps(state), encoding="utf8")
    context["allowed_tools"] = [action["tool"]]
    context["decision_context"]["reliability_extrapolation_rounds"] = {
        "rounds": [{"direct_sampling_required": True}]
    }
    t = team(control)
    start = t.start(question="Prepare registered inputs", consult=[], human_directed=True)
    view = t.draft(start["team_id"], 1, action, rationale="Pack the prepared scope")
    assert set(view["requests"]) == {"reliability"}
    assert not view.get("draft") and not view["execution_approved"]


def test_first_sampling_consults_both_roles_but_later_allocation_is_scoped(tmp_path):
    control, context = make_control(tmp_path)
    context["allowed_tools"] = ["generate_branches"]
    context["decision_context"]["branch_conditions"] = {"initial_relax_mc_required": True}
    start = team(control).start(question="Choose first sample size", target_tool="generate_branches")
    assert set(start["requests"]) == {"exploration", "reliability"}
    action = {"tool": "generate_branches"}
    assert set(necessary_roles(action, context=context["decision_context"])) == set(start["requests"])
    assert set(necessary_roles(action)) == {"exploration"}


def test_program_isolated_zero_models_and_stale_scope_blocked():
    action, state = fixed()
    proposal = {"raw_action": action}
    original = deepcopy(proposal)
    model = SimulationModel()
    prepared = prepare_proposal(
        proposal, model, state=state, config={}, registry={"prepare_local_batch_files": {}}
    )
    assert proposal == original and not model.calls
    assert "_simulation_plan" not in prepared["raw_action"]
    validate_frozen_plan(prepared["raw_action"], state=state)
    state["tasks"][0]["structure_id"] = "changed"
    with pytest.raises(ValueError, match="simulation_program"):
        validate_frozen_plan(prepared["raw_action"], state=state)


def test_known_blocker_no_model_unknown_exception_diagnosed():
    model = SimulationModel()
    report = inspect_execution(
        {"tool": "prepare_local_batch_files"},
        {"status": "completed", "result": {"status": "blocked", "reason": "missing_manifest"}},
        model,
    )
    assert report["diagnosis_source"] == "program" and not model.calls
    assert report["next"] == "return_to_strategic" and not report["scientific_completion_claimed"]
    inspect_execution(
        {"tool": "prepare_local_batch_files"},
        {"status": "failed", "error": "unexplained contradiction"},
        model,
    )
    assert len(model.calls) == 1 and model.calls[0]["mode"] == "simulation_diagnosis"


def test_ordinary_missing_specialist_fails_closed():
    class Choice(FakeTeam):
        def __call__(self, request):
            value = super().__call__(request)
            if request["mode"] == "autonomous_search":
                return {"tool": "check_convergence"}
            return value

    data = payload()
    data["allowed_tools"] = ["check_convergence", "pause_search"]
    client = Choice()
    client.roles = []
    with pytest.raises(ValueError, match="missing_required_role"):
        request_with_langgraph(client, data)


def test_legacy_no_expert_capability_does_not_fake_consultation():
    data = payload()
    data["allowed_tools"] = ["check_convergence"]
    with pytest.raises(ValueError, match="missing_required_role"):
        request_with_langgraph(lambda _: {"tool": "check_convergence"}, data)


def test_program_approval_rejection_and_receipt_use_existing_chain():
    from phase_agent.tools.workflows.run_tool_step import run_tool_step
    from phase_agent.tools.dispatch.create_tool_registry import create_tool_registry
    from tests.test_event_loop import _session

    action, state = fixed()
    session = _session()
    state["confirmed_config_version"] = session["confirmed_snapshot"]["config_version"]
    calls, model_calls = [], []

    def proposal(request):
        model_calls.append(request["mode"])
        return deepcopy(action)

    registry = create_tool_registry(
        {
            "prepare_local_batch_files": lambda **kw: (
                calls.append(kw) or {"status": "prepared", "submitted": False}
            )
        }
    )
    opts = dict(
        session=session,
        registry=registry,
        invocation_id="fixed-program",
        execution_mode="interactive",
        agent_client=proposal,
    )
    pending = run_tool_step(state, **opts)
    assert pending["status"] == "awaiting_approval", pending
    assert pending["agent_proposal"]["simulation_program"]["handler"] == "program"
    assert not calls and model_calls == ["autonomous_search"]
    completed = run_tool_step(pending["state"], human_feedback="approve", **opts)
    assert completed["execution"]["status"] == "completed", completed
    assert len(calls) == 1 and model_calls == ["autonomous_search"]
    assert completed["simulation_report"]["handling"] == "program"
    replay = run_tool_step(completed["state"], human_feedback="approve", **opts)
    assert len(calls) == 1 and model_calls == ["autonomous_search"], replay

    denied = run_tool_step(state, **{**opts, "invocation_id": "denied"})
    rejected = run_tool_step(
        denied["state"], human_feedback="reject", **{**opts, "invocation_id": "denied"}
    )
    assert not rejected.get("execution") and len(calls) == 1


def test_program_known_missing_input_does_not_request_explanation_model():
    action, state = fixed()
    state["tasks"] = []
    model = SimulationModel()
    with pytest.raises(ValueError, match="unregistered_task"):
        prepare_proposal(
            {"raw_action": action},
            model,
            state=state,
            config={},
            registry={"prepare_local_batch_files": {}},
        )
    assert not model.calls


def test_modern_client_missing_simulation_capability_is_blocked():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="capability_unavailable"):
        prepare_proposal(
            {"raw_action": {"tool": "check_convergence"}},
            SimpleNamespace(supports_expert_advice=True),
            state={},
            config={},
            registry={},
        )


@pytest.mark.parametrize("change", ["config", "model", "task_model", "task_status", "parameters"])
def test_program_source_and_parameter_changes_invalidate(change):
    action, state = fixed()
    prepared = prepare_proposal(
        {"raw_action": action},
        None,
        state=state,
        config={},
        registry={"prepare_local_batch_files": {}},
    )
    frozen = prepared["raw_action"]
    if change == "config":
        state["confirmed_config_version"] = "new"
    elif change == "model":
        state["active_model_version"] = "new"
    elif change == "task_model":
        state["tasks"][0]["model_version"] = "new"
    elif change == "task_status":
        state["tasks"][0]["status"] = "completed"
    else:
        frozen["parameters"]["extra_selection"] = ["new"]
    with pytest.raises(ValueError, match="simulation_program"):
        validate_frozen_plan(frozen, state=state)


def test_cross_stage_roadmap_requires_both_even_when_active_step_is_exploration():
    action = {
        "operation": "generate_branches",
        "tool": "generate_branches",
        "research_plan": {
            "active_step_id": "a",
            "steps": [
                {
                    "step_id": "a",
                    "operation": "generate_branches",
                    "priority": 1,
                    "reason": "explore",
                },
                {
                    "step_id": "b",
                    "operation": "prepare_mlip_training",
                    "priority": 2,
                    "reason": "update",
                },
            ],
        },
    }
    assert set(necessary_roles(action)) == {"exploration", "reliability"}


def test_unresolved_extrapolation_cannot_be_hidden_by_fixed_input_protocol():
    action, state = fixed()
    context = {"reliability_extrapolation_rounds": {"rounds": [{"direct_sampling_required": True}]}}
    assert set(necessary_roles(action, state=state, context=context)) == {"reliability"}


def test_query_answer_does_not_start_consultation():
    calls = []

    def answer(request):
        calls.append(request["mode"])
        return {"kind": "answer", "answer": "Recorded facts only."}

    answer._semantic_dialogue = True
    data = payload()
    data["unified_dialogue"] = True
    result = request_with_langgraph(answer, data)
    assert result["kind"] == "answer" and calls == ["autonomous_search"]


@pytest.mark.parametrize(
    "tool,roles",
    [
        ("generate_branches", {"exploration"}),
        ("select_dft_candidates", {"reliability"}),
        ("update_mlip", {"reliability"}),
    ],
)
def test_native_specific_scientific_choices_block_before_previews(tmp_path, tool, roles):
    control, context = make_control(tmp_path)
    context["allowed_tools"] = [tool]
    t = team(control)
    view = t.start(question="New scientific choice", consult=[])
    result = t.draft(view["team_id"], 1, {"tool": tool}, rationale="proposed choice")
    assert set(result["missing_roles"]) == roles
    assert set(result["requests"]) == roles
    assert not result.get("draft")


def test_old_native_pause_exemption_does_not_call_project_model():
    from phase_agent.runtime.codex.no_project_model import NoProjectModel

    proposal = {"raw_action": {"tool": "pause_search"}}
    assert (
        prepare_proposal(proposal, NoProjectModel(), state={}, config={}, registry={}) == proposal
    )


@pytest.mark.parametrize("stage, mode", [("dft_relax", "dft_inputs"), ("deep_search", "mc_inputs")])
def test_continue_reserved_inputs_without_strategic_or_simulation(tmp_path, stage, mode):
    from phase_agent.tools.workflows.initial_tool_proposal import select_initial_proposal
    from phase_agent.agents.simulation.program_checks import reserved_input_action

    _, state = fixed()
    path = tmp_path / "structure"
    path.write_text("synthetic")
    state["initial_direct_sampling"] = {"status": "completed"}
    if stage == "deep_search":
        state.update(
            dedup_gate={"status": "ready"}, generation_history=[{"model_version": "M"}],
            current_branch_hull_version="h",
            branch_hull_batches={"h": {"model_version": "M", "records": [{"id": "x"}]}},
            phase_diagrams={"mlip": {"status": "completed", "version": "h", "model_version": "M"}},
        )
    task = state["tasks"][0]
    from phase_agent.configuration.defaults.default_budget_rules import default_budget_rules
    from phase_agent.tools.budget.reserve_budget import reserve_budget
    from phase_agent.tools.budget.reserve_dft_actions import reserve_dft_actions

    task.update(task_key="k", stage=stage, planned_relative_cost=3, structure_path=str(path),
                generation_cycle=len(state.get("generation_history") or []))
    if stage == "deep_search":
        state = reserve_budget(state, task_key="k", stage=stage, amount=3,
                               limits=default_budget_rules(), config_version="C", model_version="M")["state"]
    else:
        task["config_version"] = "C"
        state = reserve_dft_actions(state, [dict(action="DFT_RELAX", task_key="k", candidate_id="S",
                                                config_version="C", relative_cost=3)])

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected model call")
    tool = "prepare_local_batch_files"
    registry = {tool: {"handler": forbidden}}
    options = dict(
        current=state, mode="interactive", config={"agent": {"allowed_tools": [tool]}},
        context={"user_message": "继续", "unified_dialogue": True}, decision_state={},
        registry=registry, agent_client=forbidden, invocation_id="fixed", propose=forbidden,
        revise=forbidden, prepare_debug=forbidden, is_verified_second=forbidden,
        mc_block=forbidden, model_failed=lambda a: False, record_id_factory=lambda *a: "fixed",
    )
    def needs_judgment(*args, **kwargs):
        raise RuntimeError("strategic requested")

    for message, native in [("是否应该增加预算？", False), ("继续", True)]:
        def client(*args, **kwargs):
            return forbidden(*args, **kwargs)
        client._codex_structured = native
        with pytest.raises(RuntimeError, match="strategic requested"):
            select_initial_proposal(**{
                **options, "current": deepcopy(state), "decision_state": {},
                "context": {"user_message": message, "unified_dialogue": True},
                "agent_client": client, "propose": needs_judgment,
            })
    result = select_initial_proposal(**options)
    proposal = prepare_proposal(result["proposal"], forbidden, state=state, config={}, registry=registry)
    action = proposal["raw_action"]
    assert action["parameters"]["mode"] == mode
    if stage == "deep_search":
        assert action["target_ids"] == [] and action["parameters"]["expected_task_ids"] == ["T"]
        stale = deepcopy(state)
        stale["phase_diagrams"]["mlip"]["model_version"] = "previous"
        assert reserved_input_action(stale) is None
    else:
        assert action["target_ids"] == ["T"]
    assert action["decision_source"] == "reserved_task_inputs"
    from phase_agent.policies.validate_tool_action import validate_tool_action

    config = {"agent": {"allowed_tools": [tool]}, "budgets": default_budget_rules(),
              "frozen_parameters": []}
    session = {"status": "confirmed", "confirmed_snapshot": {"config_version": "C", "config": config}}
    check = validate_tool_action(action, state, session, registry)
    assert check["valid"], check
    mixed = deepcopy(state)
    mixed["tasks"].append(dict(task, task_id="U", task_key="extra"))
    assert reserved_input_action(mixed) is None
    validate_frozen_plan(action, state=state)
    for changes in (dict(reserved_cost=2), dict(status="released"), dict(model_version="old"),
                    dict(timeout_at="2000-01-01T00:00:00+00:00")):
        changed = deepcopy(state)
        changed["budget_reservations"]["k"].update(changes)
        assert reserved_input_action(changed) is None
        with pytest.raises(ValueError, match="stale_or_blocked"):
            validate_frozen_plan(action, state=changed)


def _advance_round(state, tool, *, dft_handler=None):
    from phase_agent.tools.workflows.run_tool_step import run_tool_step
    from phase_agent.tools.dispatch.create_tool_registry import create_tool_registry
    from phase_agent.agents.strategic.round_budget_review import round_budget_review_errors
    from tests.test_event_loop import _session

    session = _session()
    snapshot = session["confirmed_snapshot"]
    config = snapshot["config"]
    config.update(state.get("confirmed_config") or {})
    config["agent"]["allowed_tools"] = [tool]
    config["mlip"]["version"] = "m1"
    state.update(confirmed_config=config, confirmed_config_version=snapshot["config_version"],
                 post_recovery_next_step_pending=True)
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("fixed handoff must not request a model or execute")
    forbidden.supports_simulation = True
    forbidden._decision_source = "fixed_recovery"
    executed = []
    def execute(**kwargs):
        executed.append(kwargs["action"]["task_key"])
        if dft_handler:
            return dft_handler(**kwargs)
        return {"status": "prepared", "submitted": False}
    opts = dict(session=session, registry=create_tool_registry({tool: execute}),
                context={"unified_dialogue": True, "user_message": "已回传！",
                         "effective_config": config, "config_version": snapshot["config_version"]},
                execution_mode="interactive", agent_client=forbidden, invocation_id="fixed-round")
    result = run_tool_step(state, **opts)
    assert result["status"] == "awaiting_approval", (result["status"], result.get("reason"), result.get("validation"))
    state.update(result["state"])
    action = result["agent_proposal"]["raw_action"]
    assert not calls and not executed and action["decision_source"] == "verified_round"
    completed = run_tool_step(deepcopy(state), human_feedback="approve", **opts)
    assert executed == [action["task_key"]], (completed.get("status"), completed.get("reason"))
    assert completed["execution"]["status"] == "completed", str(completed["execution"])[:500]
    run_tool_step(completed["state"], human_feedback="approve", **opts)
    assert not calls and executed == [action["task_key"]]
    assert not round_budget_review_errors(action, {"round_budget_evidence": {"required": True}})
    validate_frozen_plan(action, state=state)
    return action


@pytest.mark.parametrize("direct", [True, False])
def test_approved_mc_recovery_to_single_point_preview(tmp_path, direct, monkeypatch):
    from tests.test_remote_dft_sampling import _sample
    from phase_agent.tools.workflows.post_mc_dft_policy import register_sampling
    from phase_agent.science.qbc.remote_dft_sampling import INITIAL_DIRECT_POLICY

    from tests.test_phase_quality import sample
    state = sample()
    state["tasks"] = [{"task_id": "mc", "stage": "deep_search", "status": "completed", "model_version": "m1"}]
    row = dict(_sample("a"), model_version="m1", hull_version="h1")
    if direct:
        row.update(dft_sampling_policy=INITIAL_DIRECT_POLICY, sampling_method="direct")
    from hashlib import sha256
    row["selected"] = []
    for entry in state["phase_diagrams"]["mlip"]["entries"]:
        sid = entry["structure_id"]
        entry["is_stable"] = sid != "s2"
        path = tmp_path / (sid + ".vasp")
        from ase import Atoms
        n_na = int(2 * entry["composition"]["Na"])
        symbols = ["Co"] * 2 + ["O"] * 4 + ["Na"] * n_na
        atoms = Atoms(symbols, positions=[[2*(i%2), 2*((i//2)%2), 2*(i//4)] for i in range(len(symbols))],
                      cell=[5, 5, 6 + 0.1 * int(sid[1])], pbc=True)
        atoms.write(path, format="vasp")
        digest = sha256(path.read_bytes()).hexdigest()
        entry.update(structure_sha256=digest, structure_path=str(path), x_Na_per_O2=n_na/2,
                     ehull=0.0 if entry["is_stable"] else 0.12, ehull_unit="eV/atom",
                     composition={"Co": 2, "O": 4, "Na": n_na})
        if entry["is_stable"]:
            row["selected"].append(dict(entry, candidate_id=sid, atom_count=len(atoms), ehull=0.0,
                                        selection_mode="phase_diagram_gs"))
    register_sampling(state, row)
    from phase_agent.tools.workflows.create_dft_selection_handler import create_dft_selection_handler

    batches = []
    def capture_inputs(*, action, context):
        tasks = context["event_state"]["tasks"]
        batches.append([t["structure_id"] for t in tasks if t["task_id"] in action["target_ids"]])
        return {"status": "prepared", "submitted": False, "state": context["event_state"]}

    monkeypatch.setattr("phase_agent.tools.local.prepare_dft_upload_batches.prepare_dft_upload_batches", capture_inputs)
    monkeypatch.setattr("phase_agent.tools.workflows.dft_selection_artifacts.preparation_artifacts", lambda *a: {})
    action = _advance_round(state, "select_dft_candidates", dft_handler=create_dft_selection_handler())
    assert batches == [["s0", "s1", "s3"]]
    params = action["parameters"]
    assert params["prepare_inputs_after_approval"] and params["dft_selection_preview"]["candidate_ids"] == ["s0", "s1", "s3"]
    assert action["budget"] > 0 and len(state["tasks"]) == 1
    state["phase_diagrams"]["mlip"]["version"] = "changed"
    with pytest.raises(ValueError, match="scope_changed"):
        validate_frozen_plan(action, state=state)


def test_first_high_error_round_to_training_manifest():
    from tests.test_dft_comparison_csv import add_result
    from phase_agent.agents.common.post_dft_review import valid_post_dft_review

    state = {"active_model_version": "m1", "confirmed_config": {
        "workflow": {"finetune_min_new_dft": 1}, "mlip_finetune": {"enabled": True},
        "mlip": {"version": "m1"},
    }}
    add_result(state)
    state["tasks"][0]["is_ground_state"] = True
    state["new_dft_records"] = [dict(state["dft_dataset_records"][0], energy=-8.0)]
    action = _advance_round(state, "update_mlip")
    assert valid_post_dft_review(action)
    assert action["parameters"]["prepare_inputs_only"]
    assert action["_training_handoff_authorization"]["submission_approved"] is False
    state["dft_mlip_comparisons"].clear()
    with pytest.raises(ValueError, match="scope_changed"):
        validate_frozen_plan(action, state=state)


def test_fixed_selection_leaves_uncovered_groups_and_history_to_existing_rules():
    from phase_agent.agents.strategic.fixed_round import sampled_action
    from phase_agent.tools.workflows.post_mc_dft_policy import register_sampling
    from tests.test_remote_dft_sampling import _sample, _scoped_sampling_state

    state = _scoped_sampling_state()
    row = _sample("a")
    state["qbc_candidates"] = deepcopy(row["selected"])
    assert sampled_action(state, row) is None
    register_sampling(state, row)
    state["qbc_candidates"].append({"candidate_id": "other", "dft_sampling_evidence": {
        "status": "available", "sampling_evidence_scope": "current_near_hull", "D_candidate_id": "D1",
    }})
    assert sampled_action(state, row) is None
    state["qbc_candidates"].pop()
    assert sampled_action(state, row)["tool"] == "select_dft_candidates"
    state["history_dft_replacements"] = [dict(row["selected"][0], approval_record_id="ok",
                                              sampling_bundle_id="a", model_version="m")]
    assert sampled_action(state, row) is None


def test_training_requires_complete_gs_and_new_data_in_any_epoch():
    from phase_agent.agents.strategic.fixed_round import training_action
    from phase_agent.evidence.post_dft_assessment import post_dft_assessment
    from tests.test_dft_comparison_csv import add_result

    config = {"workflow": {"finetune_min_new_dft": 1}, "mlip_finetune": {"enabled": True}}
    state = {"active_model_version": "m1"}
    add_result(state)
    state["tasks"][0]["is_ground_state"] = True
    assessment = post_dft_assessment(state, config)
    assert training_action(state, assessment)
    for change in (dict(failed_tasks=1),
                   dict(gs_paired_structures=0), dict(gs_sampling_conflict="stale"),
                   dict(minimum_new_dft_records=2), dict(finetune_enabled=False)):
        assert training_action(state, {**assessment, **change}) is None
    assert training_action(dict(state, last_trained_dataset_version="v1"), assessment)
    assert not training_action(dict(state, remote_finetune_jobs={"job": {"original_model_version": "m1"}}), assessment)
    assessment["post_dft_decision_signals"]["gs_error_high"] = False
    assert training_action(state, assessment) is None


@pytest.mark.parametrize("change", [
    {"target_ids": [], "parameters": {"mode": "dft_inputs", "new_scope": True}},
    {"parameters": {"mode": "dft_inputs", "new_scope": True}},
    {"parameters": {"mode": "dft_inputs", "bundle_type": "mc_inputs"}},
])
def test_unbound_dft_cannot_fall_back_to_generic_batch(change):
    from phase_agent.agents.simulation.program_checks import local_batch_input_record

    action, state = fixed()
    assert local_batch_input_record(action, state) == dft_input_record(action, state)
    assert local_batch_input_record({**action, **change}, state) is None


def test_dft_alias_checks_explicit_tasks_but_keeps_all_pending_shortcut():
    from phase_agent.agents.simulation.program_checks import local_batch_input_record

    action, state = fixed()
    action["parameters"]["bundle_type"] = "dft_inputs"
    action["target_ids"] = ["missing"]
    assert local_batch_input_record(action, state)["status"] == "blocked"
    action["target_ids"] = []
    assert local_batch_input_record(action, state)["status"] == "passed"


@pytest.mark.parametrize("unified", [True, False])
def test_mc_choice_resolved_once(monkeypatch, unified):
    from phase_agent.tools.workflows import mc_coverage_choice
    from phase_agent.tools.workflows.run_tool_step import _prepare_tool_proposal

    frame = {"current": {}, "context": {"unified_dialogue": unified}, "invocation_id": "test"}
    calls = []
    monkeypatch.setattr(mc_coverage_choice, "resolve", lambda value: calls.append(value))
    next_field = "pending_execution_policies" if unified else "mode"
    with pytest.raises(KeyError, match=next_field):
        _prepare_tool_proposal(frame)
    assert calls == [frame]


@pytest.mark.parametrize("single,version,expected", [
    (True, "C", "awaiting_approval"),
    (False, "C", "awaiting_human_input"),
    (True, "stale", "awaiting_human_input"),
])
def test_fixed_dft_one_execution_review(tmp_path, monkeypatch, single, version, expected):
    from phase_agent.agents.strategic.codex_team import CodexTeam
    from phase_agent.runtime.codex.team import call_team_tool

    control, context = make_control(tmp_path)
    action, state = fixed()
    action["operation"] = "prepare_dft_inputs"
    context["allowed_tools"].append(action["tool"])
    control.chat_handler.workflow_kwargs = {"config_session": {
        "status": "confirmed", "confirmed_snapshot": {"config_version": version, "config": {}}
    }}
    original = CodexTeam._context
    monkeypatch.setattr(CodexTeam, "_context", lambda self, **kw: {
        **original(self, **kw), "team_state": state,
    })
    calls = []

    def propose(action, **kw):
        calls.append(action)
        return {"reply": {"status": "awaiting_approval", "plan_id": "only-review"}}

    control.propose_codex = propose
    control.pending = lambda: {"count": 1, "pending": []}
    start = call_team_tool(control, "phase_team_start", {
        "question": "Pack pending DFT", "human_directed": True, "consult": [],
    })
    result = call_team_tool(control, "phase_team_draft", {
        "team_id": start["team_id"], "revision": 1, "action": action,
        "rationale": "Existing tasks", **({} if single else {"single_review": False}),
    })
    assert result["status"] == expected
    assert len(calls) == int(expected == "awaiting_approval")
    if calls:
        assert calls[0]["target_ids"] == ["T"]
        events = calls[0]["_decision_team"]["human_review"]
        assert "fixed_input_direction" in {e["kind"] for e in events}
        assert not any(e["kind"] == "human_accept" for e in events)


def test_fixed_review_keeps_high_cost_and_explicit_review():
    from phase_agent.agents.strategic.human_review import fixed_input_review

    action, state = fixed()
    action.update(operation="prepare_dft_inputs", budget=5,
                  _simulation_program=dft_input_record(action, state))
    snapshot = {"config_version": "C", "config": {"workflow": {"human_review_relative_cost": 4}}}
    assert not fixed_input_review(action, snapshot)
    action["budget"] = 0
    assert fixed_input_review(action, snapshot)
    action["human_review_request"] = {"required": True, "reason": "Review uncertain inputs"}
    assert not fixed_input_review(action, snapshot)


@pytest.mark.parametrize("ground_state", [True, False])
def test_mcp_recovery_to_training_review_once(tmp_path, ground_state):
    from tests.test_event_loop import _session
    from tests.test_dft_comparison_csv import add_result
    from phase_agent.runtime.codex.offline import CodexOffline
    from phase_agent.runtime.codex.mcp import CodexMcpServer

    control, _ = make_control(tmp_path)
    handler = control.chat_handler
    session = _session()
    snapshot = session["confirmed_snapshot"]
    config = snapshot["config"]
    config["workflow"]["finetune_min_new_dft"] = 1
    config["mlip_finetune"] = {"enabled": True}
    config["agent"]["allowed_tools"] = ["update_mlip"]
    state = dict(active_model_version="m1", confirmed_config=config,
                 confirmed_config_version=snapshot["config_version"],
                 post_recovery_next_step_pending=True)
    add_result(state)
    state["tasks"][0]["is_ground_state"] = ground_state
    state["new_dft_records"] = [dict(state["dft_dataset_records"][0], energy=-8.)]
    handler.state_path.write_text(json.dumps(state), encoding="utf8")
    handler.workflow = None
    handler.workflow_kwargs = dict(config_session=session, manager=None, phase_references={}, run_config={})
    handler.decision_backend = "codex"
    server = CodexMcpServer(CodexOffline({}, runtime_factory=lambda _: handler))
    with pytest.raises(ValueError, match="separate_repair"):
        server._call_tool("phase_recover", {"advance": True, "prepared_dft_task_count": 1})
    result = server._call_tool("phase_recover", {"advance": True})
    assert not result["submitted"]
    if not ground_state:
        assert result["status"] == "scientific_review_required"
        assert not control.pending()["pending"]
        return
    assert result["status"] == "awaiting_approval"
    plan, = result["pending"]["pending"]
    assert plan["recommended_action"] == "update_mlip"
    again = server._call_tool("phase_recover", {"advance": True})
    assert [p["plan_id"] for p in again["pending"]["pending"]] == [plan["plan_id"]]


def test_recovery_stop_does_not_infer_submission_or_reopen_waived_wait():
    from phase_agent.agents.strategic.fixed_round import recovery_stop

    task = {"stage": "dft_single_point", "status": "pending"}
    state = {"tasks": [task]}
    assert recovery_stop(state)["status"] == "tasks_in_progress"
    task["recovery_wait_waived"] = True
    assert recovery_stop(state)["status"] == "scientific_review_required"


@pytest.mark.parametrize("failed,role,expected", [
    (1, False, "finetune"), (2, False, "review"), (1, True, "review"), (1, None, "review")
])
def test_later_epoch_failure_gate_spans_search_groups(failed, role, expected):
    from phase_agent.agents.strategic.fixed_round import training_action
    from phase_agent.evidence.post_dft_assessment import post_dft_assessment
    from tests.test_dft_comparison_csv import add_result

    state = {"active_model_version": "m1", "last_trained_dataset_version": "old",
             "remote_finetune_jobs": {"old": {"original_model_version": "m0", "activated": True}}}
    config = {"workflow": {"finetune_min_new_dft": 8}, "mlip_finetune": {"enabled": True}}
    for i in range(10 - failed):
        add_result(state, task_id=str(i), group=1 if i == 0 else 2, cell=5+i/20)
        state["tasks"][-1]["is_ground_state"] = i < 2
    for i in range(failed):
        state["tasks"].append(dict(state["tasks"][-1], task_id=f"failed{i}",
                                   status="failed", error="SLURM: DUE TO TIME LIMIT", is_ground_state=role))
    assessment = post_dft_assessment(state, config)
    assert assessment["expected_tasks"] == 10
    assert assessment["gs_paired_structures"] == 2
    assert assessment["post_dft_decision_signals"]["recommended_route_hint"] == expected
    assert bool(training_action(state, assessment)) == (expected == "finetune")
    if expected == "finetune":
        state["new_dft_records"] = list(state["dft_dataset_records"])
        state["confirmed_config"] = config
        assert _advance_round(state, "update_mlip")["parameters"]["prepare_inputs_only"]
