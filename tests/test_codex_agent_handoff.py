"""Agent and project Codex can resume the same run without replacing each other's client."""

from pathlib import Path
from threading import RLock
from unittest.mock import Mock, patch

import pytest

from phase_agent.runtime.local_agent_control import LocalAgentControl


@pytest.mark.parametrize("failure", [False, True])
def test_agent_continue_after_codex_proposal_uses_original_model(tmp_path, failure):
    runtime = tmp_path / "agent_runtime.json"
    runtime.write_text('{"execution_mode":"debug","deepseek":{"model":"original"}}', encoding="utf-8")
    original_config = runtime.read_bytes()
    model = Mock(return_value="original Agent continued")

    class Handler:
        def __init__(self):
            self.state_path = Path(tmp_path) / "state.json"
            self.workflow_kwargs = {"agent_client": model}
            self.lock = RLock()

        def _run(self, *args):
            callback = self.workflow_kwargs["agent_client"]
            assert callback is not model
            assert callback({})["tool"] == "pause_search"
            if failure:
                raise RuntimeError("synthetic Codex failure")
            return {"status": "paused", "submitted": False}

        def __call__(self, messages, *, conversation_id):
            return self.workflow_kwargs["agent_client"](messages)

    handler = Handler()
    control = LocalAgentControl(handler)
    snapshot = {"context_version": "V1", "context_digest": "D1", "allowed_tools": ["pause_search"], "decision_context": {}, "state": {}}
    with patch("phase_agent.runtime.codex.context.build_codex_context", return_value=snapshot):
        if failure:
            with pytest.raises(RuntimeError, match="synthetic Codex"):
                control.propose_codex({"tool": "pause_search"}, context_version="V1", context_digest="D1")
        else:
            control.propose_codex({"tool": "pause_search"}, context_version="V1", context_digest="D1")
    assert handler.workflow_kwargs["agent_client"] is model
    model.assert_not_called()
    assert runtime.read_bytes() == original_config
    result = control.propose("继续", conversation_id="original-agent")
    assert result["reply"] == "original Agent continued"
    model.assert_called_once_with([{"role": "user", "content": "继续"}])


def test_codex_resumes_agent_run_and_reviews_pending_action_once(tmp_path):
    from ase import Atoms
    from ase.io import write

    from phase_agent.configuration.defaults.default_layered_search_config import (
        default_layered_search_config,
    )
    from phase_agent.configuration.session.resolve_workspace_paths import default_workspace_storage
    from phase_agent.evidence.project_authority import current_project
    from phase_agent.graphs.dialogue.errors import OpenWebUIRequestError
    from phase_agent.persistence.memory.applicability import memory_scope
    from phase_agent.runtime.agent_api import create_agent_runtime
    from phase_agent.runtime.codex.offline import CodexOffline
    from phase_agent.runtime.project_diagnostics import inspect_runtime
    from phase_agent.tools.step_runner.file_protocol import read_json, write_json
    from phase_agent.tools.workflows.generation_artifacts import artifact_path
    from tests.test_agent_api import OpenWebUIAPITest
    from tests.test_simulation_agent import SimulationModel

    runtime = OpenWebUIAPITest()._runtime_files(tmp_path, history=True)
    session = read_json(tmp_path / "session.json")
    config = session["confirmed_snapshot"]["config"]
    config["storage"] = default_workspace_storage(
        tmp_path,
        path_overrides={"state": tmp_path / "state.json", "ledger": tmp_path / "ledger.json"},
    )
    config["agent"]["allowed_tools"].append("check_convergence")
    defaults = default_layered_search_config()
    for key in ("calculation", "convergence"):
        config[key] = defaults[key]
    write_json(tmp_path / "session.json", session)
    state = tmp_path / "state.json"
    write_json(state, {**read_json(state), "confirmed_config": config})
    ref = tmp_path / "O3.vasp"
    atoms = Atoms(
        "NaFeO2", positions=[[i, i, i] for i in range(4)], cell=[6, 6, 6], pbc=True
    )
    write(ref, atoms, format="vasp")
    write_json(tmp_path / "phase.json", {"O3": ref.name})
    original = {path: path.read_bytes() for path in tmp_path.glob("*.json")}

    client = SimulationModel()
    client.expert_client = client
    factory = "phase_agent.runtime.runtime_clients.create_optional_runtime_client"
    with patch(factory, return_value=client):
        agent = create_agent_runtime(runtime)
        agent([{"role": "user", "content": "新建"}], conversation_id="agent")
        agent([{"role": "user", "content": "分析并建议下一步"}], conversation_id="agent")
    descriptor = agent.state_path.parent / "agent_runtime.json"
    (plan,) = LocalAgentControl(agent).pending()["pending"]
    assert plan["recommended_action"] == "check_convergence"
    binding = {key: plan[key] for key in ("plan_id", "state_version", "proposal_hash")}
    waiting = read_json(agent.state_path)
    assert waiting["action_records"][0]["execution_result"] is None
    assert artifact_path(waiting, "example", {}).is_relative_to(descriptor.parent)
    assert Path(current_project(waiting)["project_path"]) == descriptor.parent
    assert Path(memory_scope(waiting)["project_id"]) == descriptor.parent
    calls = len(client.calls)

    with patch(factory, side_effect=AssertionError("Codex must not load the project model")):
        codex = CodexOffline(descriptor)
        assert codex.handler.state_path == agent.state_path
        assert codex.context()["config_version"] == plan["config_version"]
        assert codex.pending()["pending"] == [plan]
        overview = codex.control.context_overview(publish=False)
        assert Path(overview["detail_sources"]["analysis"]) == descriptor.parent / "analysis_outputs"
        report = codex.control.codex_report(plan["plan_id"])
        assert Path(report["report_path"]).resolve().is_relative_to(descriptor.parent)
        assert waiting["confirmed_config"] == config
        assert codex.advance_round()["status"] == "awaiting_approval"
        with pytest.raises(OpenWebUIRequestError, match="proposal_hash_mismatch"):
            codex.decide("approve", **{**binding, "proposal_hash": "stale"})
        assert read_json(agent.state_path) == waiting
        result = codex.decide("approve", **binding)
        assert result["status"] == "insufficient_evidence"
        assert result["result"]["submitted"] is False
        replay = CodexOffline(descriptor).decide("approve", **binding)
        assert replay["status"] == "already_processed"

    assert len(client.calls) == calls
    with patch(factory, return_value=client):
        restored = create_agent_runtime(descriptor)
    assert restored.workflow_kwargs["agent_client"] is client
    assert restored.workflow_kwargs["phase_references"] == {"O3": str(ref)}
    assert LocalAgentControl(restored).pending()["pending"] == []
    (record,) = read_json(restored.state_path)["action_records"]
    assert record["record_id"] == plan["plan_id"]
    assert all(path.read_bytes() == data for path, data in original.items())
    report = inspect_runtime(descriptor)
    assert report["sections"]["paths"]["available"], report["issues"]
    assert report["sections"]["references"]["data"]["resolved_paths"] == {"O3": str(ref)}
