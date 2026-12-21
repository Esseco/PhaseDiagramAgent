import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from phase_agent.persistence.compact_checkpoints import CompactSqliteSaver, prune_history


def checkpoint(index):
    return {
        "v": 4,
        "id": f"{index:04}",
        "ts": "2026-10-12T00:00:00+00:00",
        "channel_values": {"business": "large-state" * 10000},
        "channel_versions": {"business": index},
        "versions_seen": {},
        "pending_sends": [],
    }


def test_reads_legacy_and_compresses_new_records(tmp_path):
    path = str(tmp_path / "graph.sqlite")
    config = {"configurable": {"thread_id": "project", "checkpoint_ns": ""}}
    with SqliteSaver.from_conn_string(path) as old:
        saved = old.put(config, checkpoint(0), {"source": "input", "step": 0}, {})
    with CompactSqliteSaver.from_conn_string(path) as saver:
        assert saver.get_tuple(saved).checkpoint == checkpoint(0)
        saved = saver.put(
            saved,
            checkpoint(1),
            {"source": "loop", "step": 1, "writes": {"business": "x" * 100000}},
            {},
        )
        saver.put_writes(saved, [("business", "pending" * 10000)], "pending-task")
        data = saver.get_tuple(saved)
        assert data.checkpoint == checkpoint(1)
        assert data.pending_writes[0][2] == "pending" * 10000
        assert data.metadata["writes"]["business"] == "x" * 100000
        assert (
            saver.conn.execute(
                "SELECT length(checkpoint) FROM checkpoints WHERE checkpoint_id='0001'"
            ).fetchone()[0]
            < 3000
        )


def test_retention_preserves_latest_and_pending_writes_per_namespace(tmp_path):
    path = str(tmp_path / "graph.sqlite")
    configs = []
    with CompactSqliteSaver.from_conn_string(path) as saver:
        for namespace in ("", "training"):
            config = {"configurable": {"thread_id": "same", "checkpoint_ns": namespace}}
            for index in range(20):
                config = saver.put(config, checkpoint(index), {"source": "loop", "step": index}, {})
                saver.put_writes(config, [("business", f"pending-{index}")], "task")
            configs.append(config)
    with CompactSqliteSaver.from_conn_string(path) as saver:
        for config in configs:
            data = saver.get_tuple(config)
            assert data.checkpoint["id"] == "0019"
            assert data.pending_writes[0][2] == "pending-19"
        assert saver.conn.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 10
        assert saver.conn.execute("SELECT count(*) FROM writes").fetchone()[0] == 10
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert prune_history(conn) == 0


def test_role_specific_retention_can_shorten_training_history(tmp_path):
    path = str(tmp_path / "training.sqlite")
    config = {"configurable": {"thread_id": "training", "checkpoint_ns": ""}}
    with CompactSqliteSaver.from_conn_string(path, history_keep=3) as saver:
        for index in range(9):
            config = saver.put(config, checkpoint(index), {"source": "loop"}, {})
    with CompactSqliteSaver.from_conn_string(path, history_keep=3) as saver:
        assert saver.conn.execute("SELECT count(*) FROM checkpoints").fetchone()[0] == 3
        assert saver.get_tuple(config).checkpoint["id"] == "0008"


def test_subgraph_retention_is_bounded_and_protects_old_interrupt(tmp_path):
    path = str(tmp_path / "subgraphs.sqlite")
    with CompactSqliteSaver.from_conn_string(path) as saver:
        for index in range(40):
            config = {
                "configurable": {"thread_id": "project", "checkpoint_ns": f"observe:{index:04}"}
            }
            saved = saver.put(config, checkpoint(index), {"source": "loop", "step": index}, {})
            if index == 0:
                saver.put_writes(saved, [("__interrupt__", "pending-approval")], "task")
        root = {"configurable": {"thread_id": "project", "checkpoint_ns": ""}}
        saver.put(root, checkpoint(0), {"source": "loop", "step": 0}, {})
    with CompactSqliteSaver.from_conn_string(path) as saver:
        assert len(list(saver.list({"configurable": {"thread_id": "project"}}))) == 34
        interrupted = saver.get_tuple(
            {"configurable": {"thread_id": "project", "checkpoint_ns": "observe:0000"}}
        )
        assert interrupted.pending_writes[0][2] == "pending-approval"
        assert saver.get_tuple(root) is not None


def test_read_only_session_skips_payload_scan_but_write_collects(tmp_path, monkeypatch):
    from phase_agent.persistence import compact_checkpoints as module

    path = str(tmp_path / "history.sqlite")
    config = {"configurable": {"thread_id": "project", "checkpoint_ns": ""}}
    with CompactSqliteSaver.from_conn_string(path) as saver:
        saved = saver.put(config, checkpoint(1), {"source": "loop"}, {})
    calls = []
    original = module.collect_payloads

    def count(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(module, "collect_payloads", count)
    with CompactSqliteSaver.from_conn_string(path) as saver:
        assert saver.get_tuple(saved).checkpoint == checkpoint(1)
    assert calls == []
    with CompactSqliteSaver.from_conn_string(path) as saver:
        saver.put(saved, checkpoint(2), {"source": "loop"}, {})
    assert calls == [1]


def test_prune_history_retires_superseded_lifecycle_threads_and_collects_payloads(tmp_path):
    from phase_agent.persistence.lifecycle_routes import (
        activate_lifecycle_thread,
        fresh_lifecycle_thread,
    )

    path = str(tmp_path / "lifecycle.sqlite")
    base = "project-scientific-lifecycle-v2"
    old_fresh = fresh_lifecycle_thread(base, "inv-old")
    active_fresh = fresh_lifecycle_thread(base, "inv-new")
    unrelated = "other-project-thread"
    with CompactSqliteSaver.from_conn_string(path, maintain_history=False) as saver:
        saver.put(
            {"configurable": {"thread_id": base, "checkpoint_ns": ""}},
            {**checkpoint(1), "channel_values": {"state": {"tasks": [{"blob": "a" * 5000}]}}},
            {"source": "loop"},
            {},
        )
        saver.put(
            {"configurable": {"thread_id": old_fresh, "checkpoint_ns": ""}},
            {**checkpoint(2), "channel_values": {"state": {"tasks": [{"blob": "b" * 5000}]}}},
            {"source": "loop"},
            {},
        )
        saver.put(
            {"configurable": {"thread_id": active_fresh, "checkpoint_ns": ""}},
            {**checkpoint(3), "channel_values": {"state": {"tasks": [{"blob": "c" * 5000}]}}},
            {"source": "loop"},
            {},
        )
        saver.put(
            {"configurable": {"thread_id": unrelated, "checkpoint_ns": ""}},
            checkpoint(4),
            {"source": "loop"},
            {},
        )
        newer_orphan = fresh_lifecycle_thread(base, "inv-crashed-before-route")
        saver.put(
            {"configurable": {"thread_id": newer_orphan, "checkpoint_ns": ""}},
            checkpoint(5),
            {"source": "loop"},
            {},
        )
        activate_lifecycle_thread(saver.conn, base, active_fresh)
    with CompactSqliteSaver.from_conn_string(path, history_keep=3) as saver:
        threads = {
            row[0] for row in saver.conn.execute("SELECT DISTINCT thread_id FROM checkpoints")
        }
        assert threads == {base, old_fresh, active_fresh, unrelated, newer_orphan}
    with CompactSqliteSaver.from_conn_string(path, maintain_history=False) as saver:
        threads = {
            row[0] for row in saver.conn.execute("SELECT DISTINCT thread_id FROM checkpoints")
        }
        assert threads == {active_fresh, unrelated, newer_orphan}
        assert (
            saver.get_tuple({"configurable": {"thread_id": active_fresh, "checkpoint_ns": ""}})
            is not None
        )
        assert (
            saver.get_tuple({"configurable": {"thread_id": unrelated, "checkpoint_ns": ""}})
            is not None
        )
