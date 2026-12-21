"""Lossless audit and node sharing using synthetic, isolated checkpoints."""

import random
import sqlite3
from threading import RLock

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from phase_agent.persistence.checkpoint_blobs import CheckpointBlobSerde
from phase_agent.persistence.compact_checkpoints import CompressedSerde, collect_payloads


def make(db):
    return CheckpointBlobSerde(CompressedSerde(JsonPlusSerializer()), db, RLock())


def snapshot(rows):
    state = {
        "event_history": rows,
        "decisions": rows.copy(),
        "action_records": rows.copy(),
        "invocations": {row["id"]: row for row in rows},
    }
    response = {"status": "completed", "state": state, "events": [rows[-1]]}
    frame = {"loaded_state": state, "result": response}
    return {"channel_values": {
        "business_frame": frame, "completed_response": response,
        "__start__": {"business_frame": frame},
    }}


def test_appending_audit_preserves_old_checkpoint_and_deduplicates_writes(tmp_path):
    path = tmp_path / "checkpoints.sqlite"
    rows = [{"id": str(i), "payload": random.Random(i).randbytes(80000).hex()} for i in (9, 2)]
    first, second = snapshot(rows[:1]), snapshot(rows)
    with sqlite3.connect(path) as db:
        db.execute("create table checkpoints(type text, checkpoint blob)")
        db.execute("create table writes(type text, value blob)")
        codec = make(db)
        for record in (first, second):
            encoded = codec.dumps_typed(record)
            assert len(encoded[1]) < 2048
            db.execute("insert into checkpoints values (?,?)", encoded)
            writes = codec.dumps_many(record["channel_values"].values())
            db.executemany("insert into writes values (?,?)", list(writes))
        assert db.execute("select count(*) from checkpoint_payloads").fetchone() == (2,)
        assert collect_payloads(db, codec.delegate) == 0
    with sqlite3.connect(path) as db:
        codec = make(db)
        recovered = [codec.loads_typed(r) for r in db.execute("select * from checkpoints order by rowid")]
        assert recovered == [first, second]
        writes = [codec.loads_typed(r) for r in db.execute("select * from writes order by rowid")]
        assert writes == [v for r in (first, second) for v in r["channel_values"].values()]
        channels = recovered[1]["channel_values"]
        state = channels["business_frame"]["loaded_state"]
        assert list(state["invocations"]) == ["9", "2"]
        assert state is channels["completed_response"]["state"]
        state["event_history"][0]["id"] = "edited"
        assert state["decisions"][0]["id"] == "9"
        assert codec.loads_typed(encoded) == second


def test_node_output_survives_write_only_gc_and_detects_damage():
    with sqlite3.connect(":memory:") as db:
        db.execute("create table checkpoints(type text, checkpoint blob)")
        db.execute("create table writes(type text, value blob)")
        codec = make(db)
        payload = {"status": "completed", "result": {"trajectory": "x" * 80000}}
        response = {"status": "completed", "execution": payload, "execution_result": payload}
        encoded = codec.dumps_typed(response)
        db.execute("insert into writes values (?,?)", encoded)
        assert collect_payloads(db, codec.delegate) == 0
        assert db.execute("select count(*) from checkpoint_payloads").fetchone() == (1,)
        assert codec.loads_typed(encoded) == response
        db.execute("update checkpoint_payloads set kind='msgpack',data=X'90'")
        with pytest.raises(ValueError, match="checksum"):
            codec.loads_typed(encoded)


def test_sealed_and_mutable_audits_share_large_rows_and_do_not_alias():
    from phase_agent.graphs.business_checkpoint import checkpoint_frame

    rows = [{"id": i, "label": "note" * 24} for i in range(1100)]
    with sqlite3.connect(":memory:") as db:
        codec = make(db)
        state = {"decisions": rows}
        frame = checkpoint_frame({"loaded_state": state}, seal_lists=True)
        value = {"channel_values": {
            "business_frame": frame,
            "completed_response": {"events": rows, "state": state},
        }}
        encoded = codec.dumps_typed(value)
        assert db.execute("select count(*) from checkpoint_payloads").fetchone() == (2,)
        restored = codec.loads_typed(encoded)["channel_values"]
        assert restored["business_frame"]["loaded_state"] == state
        assert restored["completed_response"] == {"events": rows, "state": state}
        restored["completed_response"]["events"].clear()
        assert restored["business_frame"]["loaded_state"]["decisions"] == rows


def test_convert_old_sqlite_with_audits_and_pending_output(tmp_path):
    from langgraph.checkpoint.sqlite import SqliteSaver
    from phase_agent.persistence.checkpoint_maintenance import compact_sqlite
    from phase_agent.persistence.compact_checkpoints import CompactSqliteSaver

    source, target = tmp_path / "original.sqlite", tmp_path / "packed.sqlite"
    cfg = {"configurable": {"thread_id": "project", "checkpoint_ns": ""}}
    checkpoint = snapshot([{"id": "k", "payload": "x" * 80000}])
    checkpoint.update(v=4, id="0001", ts="2026-01-01T00:00:00Z", channel_versions={},
                      versions_seen={}, pending_sends=[])
    with SqliteSaver.from_conn_string(str(source)) as saver:
        cfg = saver.put(cfg, checkpoint, {}, {})
        saver.put_writes(cfg, [("completed_response", checkpoint["channel_values"]["completed_response"])], "node")
        before = saver.get_tuple(cfg)
    assert compact_sqlite(source, target, preserve_all=True)["verified"]
    with CompactSqliteSaver.from_conn_string(str(target), maintain_history=False) as saver:
        after = saver.get_tuple(cfg)
    assert after.checkpoint == before.checkpoint
    assert after.pending_writes == before.pending_writes


def test_zero_execution_event_remains_readable_without_business_blobs():
    with sqlite3.connect(":memory:") as db:
        codec = make(db)
        event = {"status": "rejected", "proposal_rejection": {"reason": "x" * 80000}}
        response = {"status": "rejected", "submitted": False, "events": [event]}
        kind, data = codec.dumps_typed({"channel_values": {"completed_response": response}})
        header = codec.delegate.loads_typed((kind.removeprefix("phase-cas-v3:"), data))
        assert header["channel_values"]["completed_response"] == response


def test_new_project_defaults_share_history_across_restarts(tmp_path):
    """A fresh scaffold must need neither migration nor an opt-in storage flag."""
    import json
    import runpy
    from pathlib import Path

    from phase_agent.configuration.session.project_scaffold import create_project_scaffold
    from phase_agent.graphs.project.runner import run_search_workflow_graph

    create_project_scaffold(tmp_path)
    entry = runpy.run_path(str(tmp_path / "run_project.py"))
    assert entry["APPLICATION"] == Path(__file__).resolve().parents[1]
    settings = json.loads((tmp_path / "agent_runtime.json").read_text(encoding="utf-8"))
    database = (tmp_path / settings["state_path"]).with_name("langgraph_lifecycle.sqlite")
    assert not database.exists()
    calls = []
    rows = []

    def collect(frame):
        calls.append(len(rows))
        return frame

    def run(request):
        return run_search_workflow_graph(
            checkpoint_path=database,
            project_thread="synthetic-project",
            invocation_id=request,
            initialize=lambda: {
                "_workflow_prepared": True,
                "snapshot": {"config_version": "v1"},
                "loaded_state": snapshot(rows)["channel_values"]["business_frame"]["loaded_state"],
            },
            collect=collect,
            analyze=lambda frame: frame,
            wait=lambda frame: frame,
            assess=lambda frame: frame,
            act=lambda frame, **kwargs: frame,
            finalize=lambda frame: {
                "status": "done", "state": frame["loaded_state"], "events": [rows[-1]]
            },
        )

    for i in range(5):
        request = f"round-{i}"
        rows.append({"id": request, "payload": random.Random(i).randbytes(40000).hex()})
        response = run(request)
        assert response["state"]["decisions"] == rows
        assert run(request) == response
        with sqlite3.connect(database) as db:
            # One new shared payload per receipt, including completed node output.
            assert db.execute("SELECT COUNT(*) FROM checkpoint_payloads").fetchone() == (i + 1,)
    assert calls == [1, 2, 3, 4, 5]


def test_mixed_size_audit_rows_keep_mapping_order_and_payloads():
    rows = [{"id": str(i), "payload": random.Random(i).randbytes(size).hex()}
            for i, size in enumerate([10, 90000, 12, 100000, 5])]
    with sqlite3.connect(":memory:") as db:
        codec = make(db)
        source = snapshot(rows)
        restored = codec.loads_typed(codec.dumps_typed(source))
        assert restored == source
        state = restored["channel_values"]["business_frame"]["loaded_state"]
        assert list(state["invocations"]) == [row["id"] for row in rows]


def test_new_format_rejects_reassigned_invocation_keys_and_reads_v1():
    from phase_agent.persistence.checkpoint_blobs import STATE_FIELDS

    with sqlite3.connect(":memory:") as db:
        codec = make(db)
        legacy = {"state": {STATE_FIELDS: {"tasks": {"inline": ["old"]}}}}
        kind, data = codec.delegate.dumps_typed(legacy)
        assert codec.loads_typed(("phase-cas-v1:" + kind, data)) == {"state": {"tasks": ["old"]}}
        kind, data = codec.dumps_typed({"state": {"invocations": {"a": {"text": "x" * 90000}}}})
        assert kind.startswith("phase-cas-v3:")
        with pytest.raises((ValueError, NotImplementedError)):
            codec.delegate.loads_typed((kind, data))
        header = codec.delegate.loads_typed((kind.removeprefix("phase-cas-v3:"), data))
        header["state"][STATE_FIELDS]["invocations"]["mapping_keys"][0] = "b"
        encoding, tampered = codec.delegate.dumps_typed(header)
        with pytest.raises(ValueError, match="mapping checksum"):
            codec.loads_typed(("phase-cas-v3:" + encoding, tampered))


def test_repeated_sealed_audits_check_chunks_in_one_query():
    from phase_agent.graphs.business_checkpoint import checkpoint_frame

    rows = [{"id": i, "label": "note" * 25} for i in range(2000)]
    value = checkpoint_frame({"loaded_state": {"decisions": rows}}, seal_lists=True)
    with sqlite3.connect(":memory:") as db:
        codec = make(db)
        initial = codec.dumps_typed(value)
        db.commit()
        assert db.execute("SELECT COUNT(*) FROM checkpoint_payloads").fetchone()[0] > 1
        queries = []
        db.set_trace_callback(lambda sql: queries.append(sql) if sql.startswith("SELECT") else None)
        repeated = codec.dumps_typed(value)
        assert db.in_transaction
        assert len(queries) == 1
        assert repeated == initial
        assert codec.loads_typed(repeated)["loaded_state"]["decisions"] == rows


@pytest.mark.parametrize("remove_chunks", ["rollback", "one_chunk_deleted"])
def test_sealed_audits_rebuild_missing_chunks(remove_chunks):
    from phase_agent.graphs.business_checkpoint import checkpoint_frame

    rows = [{"id": i, "label": "note" * 25} for i in range(2000)]
    value = checkpoint_frame({"loaded_state": {"decisions": rows}}, seal_lists=True)
    with sqlite3.connect(":memory:") as db:
        codec = make(db)
        codec._table()
        db.execute("BEGIN")
        encoded = codec.dumps_typed(value)
        if remove_chunks == "rollback":
            db.rollback()
        else:
            identity, = db.execute("SELECT id FROM checkpoint_payloads LIMIT 1").fetchone()
            db.execute("DELETE FROM checkpoint_payloads WHERE id = ?", (identity,))
            db.commit()
        with pytest.raises(ValueError, match="payload missing"):
            codec.loads_typed(encoded)
        retry = codec.dumps_typed(value)
        assert retry == encoded
        assert codec.loads_typed(retry)["loaded_state"]["decisions"] == rows
