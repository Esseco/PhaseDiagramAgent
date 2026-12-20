import json
from unittest.mock import patch

from phase_agent.tools.cost.runtime_observation import start_timer, runtime_observation
from phase_agent.tools.remote.run_mlip_batch import run_mlip_batch
from phase_agent.tools.workflows.attach_dft_preview import attach_dft_preview
from phase_agent.tools.state.state_manager import update_state_snapshot
from phase_agent.configuration.defaults.default_dft_decision_config import default_dft_decision_config


def test_runtime_uses_executed_mc_settings():
    result = runtime_observation(start_timer(), {"parameters": {"max_steps": 100, "patience": 20}},
                                 {"max_mc_steps": 80, "patience_steps": 15, "actual_mc_steps": 30})
    assert result["max_mc_steps"] == 80
    assert result["patience"] == 15
    assert result["actual_mc_steps"] == 30


def test_statistics_write_failure_is_nonfatal(tmp_path):
    manifest = tmp_path / "batch" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text("[]")
    with patch("pathlib.Path.write_text", side_effect=OSError("read only")):
        assert run_mlip_batch(manifest) == []


def test_revised_dft_replaces_old_preview_and_cost(tmp_path):
    state = {"qbc_candidates": [{"candidate_id": "s", "atom_count": 40}]}
    from tests.dft_plot_fixture import add_dft_plot_evidence

    from tests.test_dft_input_preview import add_monitor_evidence

    add_dft_plot_evidence(state, tmp_path)
    add_monitor_evidence(state, tmp_path)
    action = {"tool": "select_dft_candidates", "budget": 999,
        "parameters": {"dft_input_preview": {"relative_cost": 999},
                       "decisions": [{"candidate_id": "s", "action": "DFT_SINGLE_POINT"}]}}
    updated, error = attach_dft_preview(action, state, {"qbc": default_dft_decision_config()})
    assert error is None and updated["budget"] == 30
    assert updated["parameters"]["dft_input_preview"]["schema_version"] == 2
    assert action["budget"] == 999


def test_new_history_summaries_keep_full_current_and_legacy():
    old = {"snapshot_id": "legacy", "decision_context": {"legacy_evidence": [1]}}
    state = update_state_snapshot({"state_snapshots": [old],
        "branch_candidates": [{"branch_id": "b"}], "decision_memory": {"long_term_advice": ["keep"]}})
    assert state["state_snapshots"][0]["snapshot_id"] == "legacy"
    assert state["state_snapshots"][0]["decision_context"] == old["decision_context"]
    assert "decision_context" not in state["state_snapshots"][-1]
    assert state["state_snapshots"][-1]["history_format"] == "summary-v1"
    assert state["current_state_snapshot"]["available_branches"] == [{"branch_id": "b"}]


def test_chat_compatibility_import():
    from phase_agent.runtime.agent_api import brief_chat_state
    from phase_agent.runtime.chat_state_presentation import brief_chat_state as implementation
    assert brief_chat_state is implementation


def test_missing_manager_does_not_invent_generation_evidence():
    from phase_agent.tools.state.restore_generation_gate import restore_generation_gate
    source = {"generation_history": [{"summary": {"unique_structures": 1,
              "registered_structures": 1}, "registered_ids": ["unknown"]}]}
    result = restore_generation_gate(source, None)
    assert result == source
    assert "dedup_gate" not in result


def test_template_review_missing_ledger_reports_clear_error():
    import pytest
    from phase_agent.tools.workflows.dft_template_review import create_review
    with pytest.raises(ValueError, match="缺少结构台账"):
        create_review({}, {}, {}, None)
