import json
from phase_agent.graphs.recovery.batch_recovery_graph import recover_batch_stages
from phase_agent.graphs.node_trace import append_node_trace


def test_partial_restart_and_failure_reports(tmp_path):
    state = {
        "tasks": [
            {"task_id": "r1", "stage": "relax_and_feature", "status": "completed"},
            {"task_id": "r2", "stage": "relax_and_feature", "status": "submitted"},
            {"task_id": "m1", "stage": "deep_search", "status": "failed"},
            {"task_id": "d1", "stage": "dft_single_point", "status": "unknown"},
        ]
    }
    path = tmp_path / "state.json"
    report = recover_batch_stages(state, path)
    assert report["relax_and_feature"]["status"] == "partial"
    assert report["deep_search"]["failed_ids"] == ["m1"]
    assert report["dft_single_point"]["waiting_ids"] == ["d1"]
    assert recover_batch_stages(state, path) == report
    state["tasks"][1]["status"] = "completed"
    state["tasks"][3]["recovery_wait_waived"] = True
    report = recover_batch_stages(state, path)
    assert report["relax_and_feature"]["completed_ids"] == ["r1", "r2"]
    assert report["dft_single_point"]["waived_ids"] == ["d1"]
    assert report["deep_search"]["status"] == "failures_require_review"
    from phase_agent.persistence.compact_checkpoints import CompactSqliteSaver as SqliteSaver
    from phase_agent.graphs.recovery.batch_recovery_graph import build_batch_recovery_graph

    with SqliteSaver.from_conn_string(
        str(tmp_path / "langgraph_batches.sqlite"), maintain_history=False
    ) as saver:
        thread = list(saver.list(None))[0].config["configurable"]["thread_id"]
        assert (
            build_batch_recovery_graph(saver)
            .get_state({"configurable": {"thread_id": thread}})
            .next
            == ()
        )


def test_trace_contains_no_prompt_or_raw_state(tmp_path):
    append_node_trace(
        {
            "state_path": str(tmp_path / "state.json"),
            "prompt": "secret",
            "manual_wait": {"waiting_by_stage": {"deep_search": 2}},
            "recovered_count": 1,
        },
        "collect",
        0.2,
    )
    row = json.loads((tmp_path / "node_trace.jsonl").read_text())
    assert row["elapsed_seconds"] == 0.2 and row["llm_usage"] is None
    assert "secret" not in json.dumps(row)


def test_batch_child_is_visible():
    from phase_agent.graphs.studio_chat_graph import build_studio_graph

    assert "agent|scientific_workflow|observe|batch_recovery" in dict(
        build_studio_graph(lambda *_: "unused").get_subgraphs(recurse=True)
    )


def test_identical_wait_is_read_only_and_uncertain_submission_is_not_waived(tmp_path):
    import sqlite3
    from phase_agent.policies.workflow_policy import active_tasks

    task = {"task_id": "d", "stage": "dft_single_point", "status": "submitted",
            "recovery_wait_waived": True}
    state = {"tasks": [task]}
    path = tmp_path / "state.json"
    assert recover_batch_stages(state, path)["dft_single_point"]["waived_ids"] == ["d"]
    assert active_tasks(state) == [task]
    task["status"] = "submission_unknown"
    report = recover_batch_stages(state, path)
    assert report["dft_single_point"]["waiting_ids"] == ["d"]
    task["status"] = "running"
    task.pop("recovery_wait_waived")
    report = recover_batch_stages(state, path)
    with sqlite3.connect(tmp_path / "langgraph_batches.sqlite") as conn:
        count = conn.execute("SELECT count(*) FROM checkpoints").fetchone()
        assert recover_batch_stages(state, path) == report
        assert conn.execute("SELECT count(*) FROM checkpoints").fetchone() == count
