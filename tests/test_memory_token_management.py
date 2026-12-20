from copy import deepcopy
from unittest.mock import patch

from phase_agent.evidence.build_decision_context import build_decision_context
from phase_agent.models.prepare_llm_request import prepare_llm_request
from phase_agent.models.transport_tables import expand_evidence_tables
from phase_agent.tools.workflows.preview_dft_inputs import preview_dft_inputs
from phase_agent.configuration.defaults.default_dft_decision_config import (
    default_dft_decision_config,
)
from phase_agent.tools.workflows.validate_dft_agent_decisions import validate_dft_agent_decisions
from phase_agent.tools.workflows.run_tool_step import run_tool_step


def test_compaction_keeps_all_candidates_memory_versions_and_request():
    rows = [
        {
            "candidate_id": str(i),
            "predicted_Ehull": 0.01,
            "phase": "O3",
            "qbc": {"status": "not_configured"},
            "structure": {"sites": [1] * 100},
            "phase_diagram_version": "h2",
        }
        for i in range(240)
    ]
    memory = {
        "human_system_knowledge": ["预算3000"],
        "physical_priors": ["层状"],
        "frozen_parameter_advice": ["同TM"],
        "search_rules": ["考虑改善幅度"],
    }
    context = {
        "qbc_candidates": rows,
        "long_term_memory": memory,
        "long_term_human_advice": {"items": ["预算3000"], "version": 3},
        "recent_experience": {"rewards": [{"ehull_improvement": 0.02, "batch_id": "b"}]},
    }
    payload = {
        "state": {
            "qbc_candidates": rows,
            "decision_context": context,
            "long_term_memory": memory,
            "user_message": "探索P3",
        },
        "decision_context": context,
    }
    original = deepcopy(payload)
    result = expand_evidence_tables(prepare_llm_request(payload))
    assert payload == original
    assert "qbc_candidates" not in result["state"]
    assert len(result["decision_context"]["qbc_candidates"]) == 240
    assert "structure" not in result["decision_context"]["qbc_candidates"][0]
    assert result["decision_context"]["long_term_memory"] == memory
    assert result["decision_context"]["recent_experience"] == context["recent_experience"]
    assert result["state"]["user_message"] == "探索P3"
    assert (
        result["transport_metrics"]["compacted_chars"]
        < result["transport_metrics"]["original_chars"]
    )


def test_old_scientific_experience_survives_status_messages():
    records = [
        {
            "record_id": "mc",
            "final_action": {
                "tool": "allocate_mc_bohb",
                "reason": "探索",
                "evidence_refs": ["batch:b"],
            },
        }
    ]
    records += [{"record_id": str(i), "final_action": {"tool": "status"}} for i in range(20)]
    context = build_decision_context(
        {
            "action_records": records,
            "qbc_candidates": [{"candidate_id": str(i)} for i in range(240)],
        }
    )
    assert len(context["qbc_candidates"]) == 240
    assert any(row["record_id"] == "mc" for row in context["recent_experience"]["actions"])


def test_soft_coverage_warns_without_replacing_llm_selection(tmp_path):
    from tests.test_dft_input_preview import add_monitor_evidence
    state = {
        "qbc_candidates": [
            {"candidate_id": "a", "phase": "O3", "atom_count": 48},
            {"candidate_id": "b", "phase": "P3", "atom_count": 48},
        ]
    }
    config = {"qbc": default_dft_decision_config()}
    action = {
        "parameters": {
            "decisions": [
                {"candidate_id": "a", "action": "DFT_SINGLE_POINT", "reason": "历史改善优先"}
            ]
        }
    }
    add_monitor_evidence(state, tmp_path)
    preview, error = preview_dft_inputs(action, state, config)
    assert error is None
    assert preview["candidate_ids"] == ["a"]
    assert "P3" in preview["warnings"][0]


def test_configured_trigger_rejects_instead_of_changing_action():
    config = default_dft_decision_config()
    config["extreme_uncertainty"] = {"f_std_max": 0.1, "hard_action": "DFT_SINGLE_POINT"}
    decision = {"candidate_id": "a", "action": "DEFER", "reason": "暂缓"}
    result = validate_dft_agent_decisions(
        {"decisions": [decision]},
        [{"candidate_id": "a", "f_std_max": 1}],
        {},
        config=config,
        config_version="v",
        remaining_budget=3000,
    )
    assert result["accepted"] == []
    assert result["rejected"][0]["action"] == "DEFER"
    assert decision["action"] == "DEFER"


def test_failed_validation_returns_to_llm_and_requires_approval(tmp_path):
    from phase_agent.configuration.session.confirm_config_snapshot import confirm_config_snapshot
    from phase_agent.configuration.session.create_config_draft import create_config_draft
    from phase_agent.tools.dispatch.create_tool_registry import create_tool_registry

    from phase_agent.configuration.defaults.default_layered_search_config import (
        default_layered_search_config,
    )

    from hashlib import sha256
    from tests.test_phase_quality import sample

    path = tmp_path / "candidate.vasp"
    path.write_text("fixture\n1.0\n5 0 0\n0 5 0\n0 0 5\nCo O\n1 2\nDirect\n0 0 0\n.3 .3 .3\n.7 .7 .7\n")
    state = sample()
    state["phase_diagrams"]["mlip"]["entries"][0].update(
        structure_id="a", structure_path=str(path), structure_sha256=sha256(path.read_bytes()).hexdigest(),
        atom_count=3, ehull_unit="eV/atom", ehull=0.0,
    )
    config = default_layered_search_config()
    config["agent"]["allowed_tools"] = ["select_dft_candidates"]
    config["mlip"].update(name="original", version="original")
    action = {
        "tool": "select_dft_candidates",
        "task_key": "select-a",
        "budget": 1,
        "parameters": {"decisions": [{"candidate_id": "a", "action": "DFT_RELAX"}]},
    }
    revised = deepcopy(action)
    revised["parameters"]["decisions"][0]["action"] = "DFT_SINGLE_POINT"
    preview = {"relative_cost": 30, "task_count": 1, "workload": []}
    with (
        patch(
            "phase_agent.agents.strategic.choose_debug_next_action.choose_debug_next_action",
            return_value=None,
        ),
        patch(
            "phase_agent.tools.workflows.run_tool_step.propose_agent_tool_action",
            return_value=action,
        ),
        patch(
            "phase_agent.tools.workflows.attach_dft_preview.preview_dft_inputs",
            side_effect=[(None, "dft_budget"), (preview, None)],
        ),
        patch(
            "phase_agent.tools.workflows.run_tool_step.revise_tool_proposal",
            return_value={"revision_status": "revised", "action": revised},
        ) as revise,
        patch(
            "phase_agent.tools.workflows.dft_template_review.gate_template",
            side_effect=lambda proposal, *args, **kw: (proposal, False),
        ),
        patch(
            "phase_agent.tools.workflows.dft_selection_plot.require_dft_selection_plot",
            return_value=None,
        ),
    ):
        session = confirm_config_snapshot(create_config_draft(config), user_confirmed=True)
        result = run_tool_step(
            {
                "confirmed_config_version": session["confirmed_snapshot"]["config_version"],
                **state,
                "tasks": [{"stage": "deep_search", "model_version": "m1", "status": "completed",
                           "task_id": "mc", "structure_id": "a", "branch_id": "b",
                           "outputs": {"structure_path": str(path)}}],
            },
            session,
            registry=create_tool_registry({"select_dft_candidates": lambda **kw: None}),
            agent_client=lambda p: {},
            execution_mode="interactive",
        )
    assert revise.call_count == 1, result.get("reason")
    assert "dft_validation_feedback" in revise.call_args.kwargs["state"]["decision_context"]
    assert result["status"] == "awaiting_approval", result.get("reason")
    assert not result.get("execution_result")
