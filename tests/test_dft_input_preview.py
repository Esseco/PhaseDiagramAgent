from phase_agent.tools.workflows.preview_dft_inputs import preview_dft_inputs
from phase_agent.configuration.defaults.default_dft_decision_config import (
    default_dft_decision_config,
)
from phase_agent.runtime.agent_api import format_workflow_reply
import pytest
from pathlib import Path


def candidate(candidate_id):
    return {
        "candidate_id": candidate_id,
        "atom_count": 48,
        "phase": "O3",
        "x_Na_per_O2": 0.5,
        "predicted_Ehull": 0.01,
        "geometry_optimization_evidence": {
            "source_task_id": "relax-" + candidate_id,
            "residual_force_ev_per_angstrom": 0.12,
            "force_tolerance_ev_per_angstrom": 0.05,
        },
    }


def add_monitor_evidence(state, tmp_path):
    import hashlib

    state.setdefault("active_model_version", "m1")
    for row in state["qbc_candidates"]:
        if not row.get("structure_path"):
            frame = tmp_path / (row["candidate_id"] + ".vasp")
            frame.write_text(row["candidate_id"], encoding="utf8")
            row["structure_path"] = str(frame)
        digest = hashlib.sha256(Path(row["structure_path"]).read_bytes()).hexdigest()
        row["structure_sha256"] = digest
        state.setdefault("tasks", []).append(
            {
                "task_id": "monitor-" + row["candidate_id"],
                "status": "completed",
                "model_version": state["active_model_version"],
                "outputs": {
                    "structure_checksum": digest,
                    "extrapolation_monitor": {
                        "final_feature_difference": 0.2,
                        "extrapolation_failure": False,
                        "failures": [],
                    },
                },
            }
        )


def test_empty_plan_cannot_be_approved():
    preview, error = preview_dft_inputs({"parameters": {"decisions": []}}, {}, {})
    assert preview is None and error


def test_concrete_plan_has_nonzero_cost(tmp_path):
    config = {"qbc": default_dft_decision_config(), "dft": {"selection": {"max_relax_fraction": 1}}}
    state = {"confirmed_config_version": "v", "qbc_candidates": [candidate("s")]}
    add_monitor_evidence(state, tmp_path)
    action = {
        "parameters": {
            "decisions": [{"candidate_id": "s", "action": "DFT_RELAX", "reason": "凸包基态"}]
        }
    }
    preview, error = preview_dft_inputs(action, state, config)
    assert error is None and preview["task_count"] == 1 and preview["relative_cost"] > 0


def test_validated_replacement_reduces_actual_dft_preview_to_zero(tmp_path):
    config = {"qbc": default_dft_decision_config(), "dft": {"selection": {"max_relax_fraction": 1}}}
    state = {"confirmed_config_version": "v", "qbc_candidates": [candidate("s")]}
    add_monitor_evidence(state, tmp_path)
    action = {"parameters": {"decisions": [{"candidate_id": "s", "action": "DFT_SINGLE_POINT"}],
                              "history_replacements": {"matches": [{"candidate_id": "s", "history_record_id": "B"}]}}}
    preview, error = preview_dft_inputs(action, state, config)
    assert error is None and preview["task_count"] == 0 and preview["relative_cost"] == 0


def test_mixed_selection_previews_only_unmatched_dft(tmp_path):
    config = {
        "qbc": default_dft_decision_config(),
        "history_dft": {"enabled": True},
    }
    state = {"confirmed_config_version": "v", "qbc_candidates": [candidate("reuse"), candidate("new")]}
    add_monitor_evidence(state, tmp_path)
    action = {"parameters": {
        "decisions": [{"candidate_id": cid, "action": "DFT_SINGLE_POINT"} for cid in ("reuse", "new")],
        "history_replacements": {"matches": [{"candidate_id": "reuse", "history_record_id": "B"}]},
    }}
    preview, error = preview_dft_inputs(action, state, config)
    assert error is None and preview["candidate_ids"] == ["new"]
    assert preview["single_point_count"] == 1 and preview["relative_cost"] > 0


def test_history_only_preview_records_unmatched_high_uncertainty_as_gap(tmp_path):
    from phase_agent.tools.workflows.preview_dft_inputs import stale_dft_preview

    config = {
        "history_dft": {"enabled": True},
        "qbc": {**default_dft_decision_config(), "extreme_uncertainty": {"energy_std": 0.01}},
        "budgets": {"stage_limits": {
            "dft_single_point": {"max_tasks": 0}, "dft_relax": {"max_tasks": 0},
        }},
    }
    row = {**candidate("s"), "qbc": {"energy_std": 0.4}}
    state = {"confirmed_config_version": "v", "qbc_candidates": [row]}
    add_monitor_evidence(state, tmp_path)
    action = {
        "tool": "select_dft_candidates",
        "parameters": {"decisions": [{"candidate_id": "s", "action": "DFT_SINGLE_POINT"}]},
    }
    preview, error = preview_dft_inputs(action, state, config)
    assert error is None and preview["history_coverage_gaps"] == ["s"]
    assert preview["total_input_task_count"] == preview["relative_cost"] == 0
    action["parameters"].update(dft_selection_preview=preview, prepare_inputs_after_approval=True)
    assert not stale_dft_preview({"raw_action": action})


def test_chat_names_input_generation(tmp_path):
    state = {
        "workspace_layout": {"workspace_root": str(tmp_path)},
        "confirmed_config_version": "v",
        "analysis_output_directory": str(tmp_path / "analysis_outputs"),
        "upload_layout": {"model_rounds": {"m1": 1}},
        "qbc_candidates": [candidate(f"s{i}") for i in range(3)],
    }
    from hashlib import sha256

    state["active_model_version"] = "m1"
    entries = [
        {"composition": {"O": 2}, "eform_per_O2": 0, "phase": "O3", "is_stable": False},
        {"composition": {"Na": 1, "O": 2}, "eform_per_O2": 0, "phase": "O3", "is_stable": False},
    ]
    for i, row in enumerate(state["qbc_candidates"]):
        frame = tmp_path / (row["candidate_id"] + ".vasp")
        frame.write_text(row["candidate_id"], encoding="utf8")
        digest = sha256(frame.read_bytes()).hexdigest()
        row.update(structure_path=str(frame), structure_sha256=digest)
        entries.append(
            {
                "composition": {"Na": 0.5, "O": 2},
                "eform_per_O2": -0.1 - i * 0.01,
                "phase": "O3",
                "is_stable": False,
                "structure_sha256": digest,
            }
        )
    add_monitor_evidence(state, tmp_path)
    state["phase_diagrams"] = {
        "mlip": {"status": "completed", "model_version": "m1", "version": "h1", "entries": entries}
    }
    action = {
        "tool": "select_dft_candidates",
        "parameters": {
            "decisions": [
                {"candidate_id": f"s{i}", "action": "DFT_SINGLE_POINT", "reason": "凸包校验"}
                for i in range(3)
            ]
        },
    }
    preview, error = preview_dft_inputs(action, state, {"qbc": default_dft_decision_config()})
    assert error is None
    action["parameters"]["dft_input_preview"] = preview
    result = {
        "status": "awaiting_approval",
        "state": state,
        "agent_proposal": {
            "raw_action": action,
            "recommended_action": "select_dft_candidates",
            "action_parameters": action["parameters"],
        },
    }
    text = format_workflow_reply(result, "state.json")
    assert "选中 3 个结构" in text and "DFT单点 3 个" in text
    assert "提交超算属于后续操作" in text
    from phase_agent.tools.workflows.dft_selection_artifacts import proposal_artifacts
    from phase_agent.tools.workflows.branch_review_view import raw_record
    from pathlib import Path
    import json

    artifacts = proposal_artifacts(result["agent_proposal"], state)
    detail = raw_record(json.loads(Path(artifacts["json"]).read_text(encoding="utf-8")))
    assert "DFT 选点" in text
    assert detail["summary"]["selected_count"] == 3
    assert {row["candidate_id"] for row in detail["decisions"]} == {"s0", "s1", "s2"}
    assert detail["input_preview"] == preview


def test_rejected_event_reason_reaches_chat():
    text = format_workflow_reply(
        {
            "status": "rejected",
            "events": [
                {"status": "rejected", "reason": "当前配置只允许最多 10% 的 DFT 候选做结构优化"}
            ],
        },
        "state.json",
    )
    assert "10%" in text and "执行动作被拒绝" not in text


def test_mixed_plan_preserves_single_point_first_policy(tmp_path):
    config = {
        "qbc": default_dft_decision_config(),
        "dft": {"selection": {"max_relax_fraction": 0.1}},
    }
    state = {
        "confirmed_config_version": "v",
        "qbc_candidates": [candidate(f"s{i}") for i in range(10)],
    }
    add_monitor_evidence(state, tmp_path)
    decisions = [
        {
            "candidate_id": f"s{i}",
            "action": "DFT_RELAX" if i == 0 else "DFT_SINGLE_POINT",
            "reason": "凸包校验",
        }
        for i in range(10)
    ]
    preview, error = preview_dft_inputs({"parameters": {"decisions": decisions}}, state, config)
    assert error is None
    assert preview["single_point_count"] == 9 and preview["relax_count"] == 1
    assert len(preview["workload"]) == 2


@pytest.mark.parametrize("missing", ["predicted_Ehull", "geometry_optimization_evidence"])
def test_relax_without_phase_or_geometry_evidence_is_rejected(missing):
    row = candidate("s")
    row.pop(missing)
    state = {"confirmed_config_version": "v", "qbc_candidates": [row]}
    action = {
        "parameters": {
            "decisions": [{"candidate_id": "s", "action": "DFT_RELAX", "reason": "凸包基态"}]
        }
    }
    preview, error = preview_dft_inputs(action, state, {"qbc": default_dft_decision_config()})
    assert preview is None and "dft_relax_requires_hull_and_geometry_evidence" in error
