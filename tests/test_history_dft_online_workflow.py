from copy import deepcopy

import pytest

from phase_agent.tools.workflows.create_dft_selection_handler import create_dft_selection_handler


def test_saved_input_working_copy_detaches_history_ledger():
    from phase_agent.tools.workflows.create_dft_selection_handler import _input_working_state

    original = {"history_dft_replacements": [{"candidate_id": "existing"}]}
    working = _input_working_state({"event_state": original, "_event_state_owned": True,
                                    "saved_input_only": True})
    working["history_dft_replacements"].append({"candidate_id": "new"})
    assert original["history_dft_replacements"] == [{"candidate_id": "existing"}]


def test_post_mc_reuse_settles_exact_sample_scope_without_a_dft_task():
    from phase_agent.science.qbc.remote_dft_sampling import INITIAL_DIRECT_POLICY
    from phase_agent.tools.workflows.post_mc_dft_policy import pending_sampled_frames

    sample = {"candidate_id": "A", "structure_sha256": "geometry"}
    sampling = {
        "bundle_id": "batch", "model_version": "m1", "selected": [sample],
        "dft_sampling_policy": INITIAL_DIRECT_POLICY, "sampling_method": "direct",
    }
    approved = {
        **sample, "model_version": "m1", "sampling_bundle_id": "batch",
        "approval_record_id": "approval",
    }
    state = {"history_dft_replacements": [approved]}
    assert pending_sampled_frames(state, sampling) == []
    assert pending_sampled_frames(state, {**sampling, "bundle_id": "new-batch"}) == [sample]
    assert pending_sampled_frames(state, {**sampling, "model_version": "m2"}) == [sample]


@pytest.mark.parametrize("route", ["all_reused", "history_only", "mixed"])
def test_approved_selection_creates_tasks_only_for_unmatched_candidates(
    tmp_path, monkeypatch, route
):
    from phase_agent.science.history_dft import online
    from phase_agent.tools.workflows import create_dft_selection_handler as selection
    from phase_agent.tools.workflows import (
        dft_selection_plot,
        dft_selection_artifacts,
        post_mc_dft_policy,
    )

    path = tmp_path / "candidate.vasp"
    path.write_text("synthetic structure", encoding="utf8")
    candidate = {"candidate_id": "A", "structure_id": "A", "structure_path": str(path)}
    accepted = {
        "candidate_id": "A",
        "action": "DFT_SINGLE_POINT",
        "task_key": "dft-A",
        "config_version": "c1",
        "relative_cost": 5,
    }
    plan = {
        "pool_version": "p",
        "feature_version": "f",
        "model_version": "m",
        "binding_sha256": "h",
        "matches": [{"candidate_id": "A", "history_record_id": "B"}],
    }
    action = {
        "tool": "select_dft_candidates",
        "task_key": "selection-1",
        "parameters": {"decisions": [accepted], "history_replacements": plan},
    }
    state = {"active_model_version": "m", "qbc_candidates": [candidate]}
    context = {
        "event_state": state,
        "config_version": "c1",
        "approval_record_id": "approved",
        "effective_config": {"qbc": {}, "dft": {}, "budgets": {}},
    }
    if route == "history_only":
        context["effective_config"].update(
            history_dft={"enabled": True},
            budgets={"stage_limits": {
                "dft_single_point": {"max_tasks": 0}, "dft_relax": {"max_tasks": 0},
            }},
        )
        action["parameters"].update(
            prepare_inputs_after_approval=True,
            dft_selection_preview={"history_coverage_gaps": ["unmatched"]},
        )
        action["parameters"]["decisions"].append(
            {**accepted, "candidate_id": "unmatched", "task_key": "dft-unmatched"}
        )
    elif route == "mixed":
        from phase_agent.configuration.defaults.default_budget_rules import default_budget_rules
        from phase_agent.tools.local import prepare_dft_upload_batches as upload

        context["effective_config"]["budgets"] = default_budget_rules()
        fresh_path = tmp_path / "fresh.vasp"
        fresh_path.write_text("the other synthetic structure", encoding="utf8")
        fresh = {"candidate_id": "unmatched", "structure_path": str(fresh_path)}
        state["qbc_candidates"].append(fresh)
        action["parameters"]["decisions"].append(
            {**accepted, "candidate_id": "unmatched", "task_key": "dft-unmatched"}
        )
        action["parameters"]["prepare_inputs_after_approval"] = True

        def prepare_fake(*, action, context, **kwargs):
            assert len(action["target_ids"]) == 1
            return {"status": "prepared", "state": context["event_state"], "submitted": False}

        monkeypatch.setattr(upload, "prepare_dft_upload_batches", prepare_fake)
    monkeypatch.setattr(post_mc_dft_policy, "require_sampled_frames", lambda *args: None)
    monkeypatch.setattr(
        selection, "build_qbc_candidate_metrics", lambda *args, **kwargs: {"metrics": []}
    )
    monkeypatch.setattr(
        selection,
        "validate_dft_agent_decisions",
        lambda proposal, *args, **kwargs: {
            "valid": True,
            "rejected": [],
            "accepted": deepcopy(proposal["decisions"]),
            "global_action": "CONTINUE_DATA_COLLECTION",
        },
    )
    monkeypatch.setattr(selection, "_remaining_dft_budget", lambda *args: 100)
    monkeypatch.setattr(dft_selection_plot, "require_dft_selection_plot", lambda *args: None)
    monkeypatch.setattr(
        dft_selection_artifacts, "preparation_artifacts", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(online, "replacement_preview", lambda *args: deepcopy(plan))
    handler = create_dft_selection_handler(candidates_provider=lambda *args: state["qbc_candidates"])
    result = handler(action=action, context=context)
    if route == "mixed":
        assert result["status"] == "prepared"
        assert [task["object_id"] for task in result["tasks"]] == ["unmatched"]
        parameters = result["tasks"][0]["parameters"]
        assert parameters["kpoints_settings"]["static"]["reciprocal_density"] == 100
        assert parameters["incar_settings"]["static"]["EDIFF_PER_ATOM"] == 5e-5
    else:
        assert result["status"] == "completed" and result["tasks"] == []
        assert not result["state"].get("budget_reservations")
    assert result["state"]["history_dft_replacements"][0]["history_record_id"] == "B"
    assert not result["state"].get("dft_dataset_records")
    if route == "history_only":
        round_record = result["state"]["qbc_selection_history"][-1]
        assert round_record["history_coverage_gaps"] == ["unmatched"]
        assert round_record["accepted"][0]["action"] == "DEFER"
    monkeypatch.setattr(online, "replacement_preview", lambda *args: None)
    rejected = handler(action=action, context=context)
    assert rejected["status"] == "rejected" and "evidence_changed" in rejected["reason"]
    assert not rejected["state"].get("history_dft_replacements")
