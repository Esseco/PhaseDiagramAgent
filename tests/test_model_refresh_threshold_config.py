import importlib
import json
from threading import RLock
from types import SimpleNamespace

import pytest

from phase_agent.runtime.codex.mcp import CodexMcpServer


@pytest.fixture
def project(tmp_path, monkeypatch):
    confirmation = importlib.import_module(
        "phase_agent.configuration.session.confirm_config_snapshot"
    )
    monkeypatch.setattr(confirmation, "validate_search_config", lambda *a, **kw: {"valid": True})
    config = {"mlip": {"framework": "mace"}, "dft": {"marker": 120}}
    snapshot = {"config_version": "old", "config": config}
    session = {
        "status": "confirmed",
        "config": config,
        "confirmed_snapshot": snapshot,
        "draft_revision": 1,
        "dialogue": [],
    }
    state = {
        "confirmed_config": config,
        "confirmed_config_version": "old",
        "active_model_version": "new-model",
        "active_model": {"version": "new-model"},
        "model_refresh": {"new_model_version": "new-model", "status": "approval_required"},
        "tasks": [{"task_id": "historical", "status": "failed", "config_version": "old"}],
        "budget_reservations": {"historical": {"stage": "dft_single_point", "status": "reserved"}},
    }
    paths = [tmp_path / name for name in ("state.json", "config_session.json")]
    for path, body in zip(paths, (state, session), strict=True):
        path.write_text(json.dumps(body), encoding="utf8")
    handler = SimpleNamespace(lock=RLock(), workflow_kwargs={"config_session_path": str(paths[1])})
    control = SimpleNamespace(state_path=paths[0], chat_handler=handler)
    server = CodexMcpServer(codex=SimpleNamespace(control=control))
    return server, state, paths


def call(server, **overrides):
    args = {"expected_config": "old", "expected_model": "new-model", "value": 30, "explicit": True}
    return server._call_tool("phase_bind_model_refresh_threshold", {**args, **overrides})


def test_mcp_binds_only_refresh_threshold(project):
    server, old, paths = project
    result = call(server)
    state, session = (json.loads(path.read_text(encoding="utf8")) for path in paths)
    assert result["status"] == "bound" and result["submitted"] is False
    assert state["confirmed_config_version"] == session["confirmed_snapshot"]["config_version"]
    assert (
        state["confirmed_config"]
        == session["confirmed_snapshot"]["config"]
        == {
            "mlip": {"framework": "mace", "collapse_monitor": {"hull_refresh_threshold": 30.0}},
            "dft": {"marker": 120},
        }
    )
    for key in ("tasks", "budget_reservations", "active_model", "model_refresh"):
        assert state[key] == old[key]
    server._needs_runtime = False
    assert call(server, expected_config=result["to"])["status"] == "already_bound"


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ({"explicit": False}, "unapproved"),
        ({"value": 31}, "unapproved"),
        ({"expected_config": "stale"}, "binding_changed"),
        ({"expected_model": "other"}, "scope_changed"),
    ],
)
def test_mcp_rejects_invalid_binding(project, args, match):
    server, _, paths = project
    originals = [path.read_bytes() for path in paths]
    with pytest.raises(ValueError, match=match):
        call(server, **args)
    assert [path.read_bytes() for path in paths] == originals


def test_mcp_rejects_frozen_plan(project):
    server, state, paths = project
    state["model_refresh"]["plan"] = {"checksum": "frozen"}
    paths[0].write_text(json.dumps(state), encoding="utf8")
    with pytest.raises(ValueError, match="frozen_or_active_work"):
        call(server)


def test_mcp_binds_worker_precision(project):
    server, _, paths = project
    result = call(server, dtype="float32")
    state = json.loads(paths[0].read_bytes())
    assert result["mace_default_dtype"] == "float32"
    assert state["confirmed_config"]["mlip"]["relax_parameters"]["mace_default_dtype"] == "float32"


def test_legacy_refresh_can_explicitly_align_with_initial_limit(project):
    server, _, paths = project
    result = call(server, value=1000)
    state = json.loads(paths[0].read_bytes())
    assert result["status"] == "bound"
    assert state["confirmed_config"]["mlip"]["collapse_monitor"]["hull_refresh_threshold"] == 1000
