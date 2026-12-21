"""Regression tests for local decision-path performance and bounded payloads."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from phase_agent.analysis.phase.ensure_phase_identification import ensure_phase_identification
from phase_agent.analysis.phase.identify_result_phase import _portable_classification_scope
from phase_agent.science.mlip.mace_collapse_monitor import compact_monitor_failures
from phase_agent.tools.workflows.apply_scientific_feedback import apply_scientific_feedback
from phase_agent.tools.workflows.lifecycle_recovery import _assess_workflow_round


class _DummyManager:
    STAGES = {"relax_and_feature", "deep_search", "dft_single_point", "dft_relax"}
    stages = STAGES
    stage_labels = {s: s for s in STAGES}

    def __init__(self, structure_id="S1", branch_id="B1", phase="O3"):
        self.boundary = {"P": ["O3", "P2", "O1"]}
        self.data = {
            "system_config": {"species": {"mobile": ["Na"]}, "phase_references": {}},
            "structures": {
                structure_id: {
                    "structure_id": structure_id,
                    "branch_id": branch_id,
                    "stage_history": {},
                }
            },
            "branches": {branch_id: {"P": phase, "structure_ids": [structure_id]}},
        }

    def save(self, _path):
        pass


def test_ensure_phase_identification_reuses_portable_remote_cpu_without_parsing(
    tmp_path, monkeypatch
):
    poscar = tmp_path / "final.vasp"
    poscar.write_bytes(b"dummy poscar bytes for sha256 match\n")
    digest = hashlib.sha256(poscar.read_bytes()).hexdigest()
    manager = _DummyManager()
    portable_scope = _portable_classification_scope(manager, None, configured_phase=None)
    assert portable_scope

    def _forbidden_identify(*_args, **_kwargs):
        raise AssertionError("identify_result_phase should not be called on portable cache hit")

    monkeypatch.setattr(
        "phase_agent.analysis.phase.ensure_phase_identification.identify_result_phase",
        _forbidden_identify,
    )

    state = {
        "tasks": [
            {
                "task_id": "T-remote-1",
                "stage": "relax_and_feature",
                "status": "completed",
                "structure_id": "S1",
                "branch_id": "B1",
                "model_version": "m1",
                "outputs": {
                    "energy": -10.5,
                    "structure_path": str(poscar),
                    "phase_identification": {
                        "status": "identified",
                        "phase": "O3",
                        "method": "fast_layered",
                        "origin": "remote_cpu",
                        "structure_sha256": digest,
                        "classification_scope": "remote-host-only-scope",
                        "portable_classification_scope": portable_scope,
                    },
                },
            }
        ],
        "phase_records": [],
    }
    updated, report = ensure_phase_identification(state, manager, _owned=True)
    assert report["checked_results"] == 1
    assert report["identified_results"] == 1
    assert updated["tasks"][0]["actual_phase"] == "O3"
    assert updated["tasks"][0]["source_phase"] == "O3"
    assert updated["tasks"][0]["phase_identification_status"] == "identified"


def test_ensure_phase_identification_falls_back_when_file_bytes_changed(tmp_path, monkeypatch):
    poscar = tmp_path / "final.vasp"
    poscar.write_bytes(b"modified poscar bytes\n")
    manager = _DummyManager()
    portable_scope = _portable_classification_scope(manager, None, configured_phase=None)
    called = []

    def _fake_identify(task, *_args, **_kwargs):
        called.append(task["task_id"])
        task["actual_phase"] = "P2"
        task["phase_identification_status"] = "identified"
        task["outputs"]["phase_identification"] = {
            "status": "identified",
            "phase": "P2",
            "structure_sha256": hashlib.sha256(poscar.read_bytes()).hexdigest(),
            "classification_scope": "local",
            "portable_classification_scope": portable_scope,
        }
        return task

    monkeypatch.setattr(
        "phase_agent.analysis.phase.ensure_phase_identification.identify_result_phase",
        _fake_identify,
    )

    state = {
        "tasks": [
            {
                "task_id": "T-changed-1",
                "stage": "relax_and_feature",
                "status": "completed",
                "structure_id": "S1",
                "outputs": {
                    "structure_path": str(poscar),
                    "phase_identification": {
                        "status": "identified",
                        "phase": "O3",
                        "origin": "remote_cpu",
                        "structure_sha256": "0" * 64,
                        "classification_scope": "remote-host-only-scope",
                        "portable_classification_scope": portable_scope,
                    },
                },
            }
        ],
        "phase_records": [],
    }
    updated, _ = ensure_phase_identification(state, manager, _owned=True)
    assert called == ["T-changed-1"]
    assert updated["tasks"][0]["actual_phase"] == "P2"


def test_apply_scientific_feedback_skips_redundant_export_and_catalog_when_idle(
    tmp_path, monkeypatch
):
    out_dir = tmp_path / "analysis_outputs"
    out_dir.mkdir()
    (out_dir / "README.md").write_text("# index\n", encoding="utf-8")

    export_calls = []
    catalog_calls = []

    def _fake_export(_state, _directory, *, check_reuse_only=False):
        export_calls.append(check_reuse_only)
        return True if check_reuse_only else None

    def _fake_catalog(*_args, **_kwargs):
        catalog_calls.append(True)

    monkeypatch.setattr(
        "phase_agent.analysis.feedback.dft_result_products.export_dft_products",
        _fake_export,
    )
    monkeypatch.setattr(
        "phase_agent.analysis.feedback.export_dft_products.publish_output_catalog",
        _fake_catalog,
    )
    monkeypatch.setattr("phase_agent.persistence.shared_dft.publish", lambda *_a, **_k: None)
    monkeypatch.setattr("phase_agent.persistence.shared_dft.import_records", lambda *_a, **_k: None)

    state = {"tasks": [], "phase_records": [], "confirmed_config": {}}
    result = apply_scientific_feedback(
        state,
        [],
        manager=_DummyManager(),
        phase_diagram_directory=str(out_dir),
        _owned=True,
    )
    assert result["recorded"] == []
    assert export_calls == [True]
    assert catalog_calls == []


def test_assess_workflow_round_skips_duplicate_export_when_comparisons_unchanged(
    tmp_path, monkeypatch
):
    state_path = tmp_path / "state.json"
    pd_dir = tmp_path / "analysis_outputs"
    pd_dir.mkdir()
    export_calls = []

    def _fake_export(_state, _directory, *, check_reuse_only=False):
        export_calls.append(check_reuse_only)
        return True if check_reuse_only else None

    monkeypatch.setattr(
        "phase_agent.analysis.feedback.export_dft_products.export_dft_products",
        _fake_export,
    )
    monkeypatch.setattr(
        "phase_agent.tools.workflows.lifecycle_recovery._save_runner_state",
        lambda *_a, **_k: None,
    )
    frame = {
        "feedback": {"state": {"tasks": [], "dft_dataset_records": []}},
        "effective_config": {
            "phase_diagram_directory": str(pd_dir),
            "state_path": str(state_path),
        },
        "manager": _DummyManager(),
        "runtime_adapters": {},
        "state_path": str(state_path),
        "idle_exact_feedback_reused": False,
    }
    _assess_workflow_round(frame)
    assert export_calls == [True]


def test_compact_monitor_failures_bounds_large_lists_and_preserves_peak():
    raw = [{"step": i, "score": 55.0 + (200.0 if i == 17 else float(i) * 0.1)} for i in range(400)]
    bounded, total = compact_monitor_failures(raw)
    assert total == 400
    assert len(bounded) == 3
    assert [row["step"] for row in bounded] == [0, 17, 399]
    assert bounded[1]["score"] == pytest.approx(255.0)

    small, small_total = compact_monitor_failures(raw[:2])
    assert small_total == 2
    assert len(small) == 2


def test_archive_state_history_preserves_invocations_as_dict(tmp_path):
    import json

    from phase_agent.persistence.state.archive_history import archive_state_history

    state_path = tmp_path / "state.json"
    state = {
        "event_history": [{"status": "completed", "id": f"e{i}"} for i in range(10)],
        "invocations": {
            "inv-old-1": {"status": "completed", "result": "ok"},
            "inv-old-2": {"status": "completed", "result": "ok"},
            "inv-active": {"status": "pending", "result": None},
            "inv-recent": {"status": "completed", "result": "ok"},
        },
        "pending_execution_policies": {},
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")

    summary = archive_state_history(
        state_path,
        keep_recent_events=2,
        keep_recent_invocations=1,
    )
    assert summary["status"] == "archived"
    assert summary["archived_counts"]["invocations"] == 2

    reloaded = json.loads(state_path.read_text(encoding="utf-8"))
    assert isinstance(reloaded["invocations"], dict)
    assert set(reloaded["invocations"]) == {"inv-active", "inv-recent"}


def test_parent_first_input_record_reads_model_sha256_from_registry_model_dict():
    from phase_agent.agents.simulation.program_checks import parent_first_input_record

    sha = "a" * 64
    state = {
        "confirmed_config_version": "cfg-1",
        "active_model_version": "remote-finetuned-v1",
        "model_registry": {
            "mace-mh-1": {
                "model": {
                    "version": "mace-mh-1",
                    "framework": "mace",
                    "mace_head": "omat_pbe",
                    "model_path": "/hpc/models/mace-mh-1.model",
                    "model_sha256": sha,
                },
                "comparison_model_sha256": None,
            }
        },
    }
    config = {
        "dft": {"parameters": {"encut": 520}},
        "mlip": {"version": "remote-finetuned-v1"},
    }
    action = {
        "tool": "prepare_local_batch_files",
        "operation": "prepare_parent_first_recovery",
        "parameters": {
            "mode": "parent_first_recovery_inputs",
            "confirmed": True,
            "parent_record_ids": ["rec-1"],
            "dft_parameters": {"encut": 520},
        },
    }
    record = parent_first_input_record(action, state, config=config)
    assert record is not None
    assert record["status"] == "passed"
    assert record["unmet_conditions"] == []


def test_dft_environment_error_handles_none_inputs():
    from phase_agent.configuration.schema.python_environments import dft_environment_error

    assert dft_environment_error(None, {}) is None
    assert dft_environment_error({"tool": "select_dft_candidates"}, None) is None


def test_export_parity_plots_handles_rows_missing_keys(tmp_path):
    from phase_agent.analysis.feedback.dft_parity_plots import export_parity_plots

    result = export_parity_plots(
        [{"task_id": "T1"}],
        [{"task_id": "T1", "comparison_status": "completed"}],
        tmp_path,
        "test",
    )
    assert result["status"] == "unavailable"


def test_scheduler_terminal_evidence_accepts_parent_first_dft_workdir():
    from phase_agent.tools.state.scheduler_terminal_evidence import bind_terminal_observations

    state = {
        "tasks": [
            {
                "task_id": "DFT-0708a886edba",
                "stage": "dft_single_point",
                "status": "cancelled",
                "batch_id": "parent-first-b212130de5dde071",
                "input_path": (
                    r"E:\proj\runs\epoch3\evidence\verified_results"
                    r"\parent-first-3c2c50417de8abff\dft\00089-DFT-0708a886edba\task.json"
                ),
                "task_key": "cfg:parent-first-b212130de5dde071:89:sha:DFT_SINGLE_POINT",
                "task_checksum": "a" * 64,
            }
        ]
    }
    obs = [
        {
            "task_id": "DFT-0708a886edba",
            "job_id": "4200171",
            "state": "CANCELLED",
            "workdir": (
                "/hpc/runs/epoch3/calculations/extrapolation-round-02-attempt-02-3c2c50417de8abff"
                "/calculation/inputs/parent-first/00000/work/batch/00089-DFT-0708a886edba"
            ),
            "elapsed": "05:13:55",
            "observed_at": "2026-12-01T21:56:00+08:00",
            "source": "electerm_sacct",
        }
    ]
    updated = bind_terminal_observations(state, obs)
    assert updated["tasks"][0]["scheduler_terminal_evidence"]["job_id"] == "4200171"

    bad = [{**obs[0], "workdir": "/hpc/other/parent-first/00089-DFT-0708a886edba"}]
    with pytest.raises(ValueError, match="scheduler_workdir_task_mismatch"):
        bind_terminal_observations(state, bad)


def test_recovery_dft_failure_settled_accepts_user_cancelled_in_epoch_refresh_v1(tmp_path):
    from phase_agent.agents.reliability.extrapolation_round import recovery_dft_failure_settled

    poscar = tmp_path / "cand.vasp"
    poscar.write_bytes(b"cancelled candidate structure\n")
    digest = hashlib.sha256(poscar.read_bytes()).hexdigest()
    cycle = {
        "scope_id": "epoch_refresh",
        "policy_version": "epoch_refresh_v1",
        "invalid_model_version": "m3",
        "round_evidence_digest": "bound",
        "direct_source_digest": "attempt",
        "selected": [{"candidate_id": "c1", "structure_sha256": digest}],
    }
    task = {
        "task_id": "DFT-cancel-1",
        "object_id": "c1",
        "stage": "dft_single_point",
        "status": "cancelled",
        "recovery_cancelled": True,
        "input_structure_sha256": digest,
        "structure_path": str(poscar),
        "model_version": "m3",
    }
    state = {"extrapolation_recovery_cycle": cycle, "tasks": [task], "dft_dataset_records": []}
    assert recovery_dft_failure_settled(state, cycle) is True

    # Unapproved cancellation without recovery_cancelled=True must still NOT be treated as settled.
    task["recovery_cancelled"] = False
    assert recovery_dft_failure_settled(state, cycle) is False


def test_parent_first_recovery_helper_treats_user_cancelled_as_settled():
    from phase_agent.evidence.parent_first_recovery import _is_settled_dft_task

    assert _is_settled_dft_task({"status": "completed"}) is True
    assert _is_settled_dft_task({"status": "failed"}) is True
    assert _is_settled_dft_task({"status": "timeout"}) is True
    assert _is_settled_dft_task({"status": "cancelled", "recovery_cancelled": True}) is True
    assert _is_settled_dft_task({"status": "cancelled", "recovery_cancelled": False}) is False
    assert _is_settled_dft_task({"status": "running"}) is False
