import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from phase_agent.science.dft.prepare_pycode_relax import prepare_pycode_relax
from phase_agent.tools.remote.finalize_vasp import finalize_vasp


def test_generated_wrapper_preserves_original_workflow_error(tmp_path, monkeypatch):
    source = tmp_path / "source.vasp"
    source.write_text("fake structure")
    folder = tmp_path / "task"

    def generator(directory, structure, **kwargs):
        directory.mkdir()
        (directory / "workflow.py").write_text("pass")
        (directory / "workflow.json").write_text("{}", encoding="utf-8")

    prepare_pycode_relax(
        {"stage": "dft_single_point", "structure_path": str(source), "work_directory": str(folder)},
        manager=SimpleNamespace(data={}),
        generator=generator,
    )
    (folder / "task.json").write_text(json.dumps({"task_id": "t", "stage": "dft_single_point"}))

    def fail(*a, **k):
        raise ValueError("Static output needs WAVECAR for subsequent calculations")

    calls = []
    monkeypatch.setattr("runpy.run_path", fail)
    monkeypatch.setattr(
        "phase_agent.tools.remote.finalize_vasp.finalize_vasp",
        lambda *a, **k: calls.append(k) or {"status": "failed"},
    )
    with pytest.raises(ValueError, match="WAVECAR"):
        exec(
            compile((folder / "workflow.py").read_text(), "workflow.py", "exec"),
            {"__file__": str(folder / "workflow.py")},
        )
    assert calls[0]["exit_code"] == 1
    assert calls[0]["workflow_error"] == {
        "type": "ValueError",
        "message": "Static output needs WAVECAR for subsequent calculations",
    }


def test_finalizer_reports_workflow_failure_and_retains_labels(tmp_path, monkeypatch):
    task = {
        "task_id": "T",
        "task_key": "t",
        "batch_id": "b",
        "stage": "dft_single_point",
        "task_checksum": "original",
        "protocol_version": 1,
        "input_file_version": "v1",
    }
    (tmp_path / "task.json").write_text(json.dumps(task))
    parsed = {
        "status": "failed",
        "converged": False,
        "error": "vasp exited with code 1",
        "outputs": {"energy": -1.0, "xml_complete": True},
    }
    monkeypatch.setattr(
        "phase_agent.tools.remote.finalize_vasp.parse_vasp_result", lambda *a, **k: parsed
    )
    result = finalize_vasp(
        tmp_path,
        exit_code=1,
        calculation_directory=tmp_path,
        workflow_error={
            "type": "ValueError",
            "message": "Static output needs WAVECAR for subsequent calculations",
        },
    )
    assert result["status"] == "failed" and result["converged"] is False
    assert "workflow" in result["error"].lower() and "WAVECAR" in result["error"]
    assert "vasp exited with code 1" not in result["error"]
    assert result["outputs"]["energy"] == -1.0 and result["outputs"]["xml_complete"] is True
    assert result["workflow_exit_code"] == 1


@pytest.mark.parametrize(
    "entry",
    [
        "from mat_core.vasp.workflows.atomate_runner import main",
        "from Process_Vasp.workflows.atomate_runner import main",
        "from Process_Vasp.atomate_runner import main",
        "from atomate_runner import main",
    ],
)
def test_generated_task_carries_authoritative_runner(tmp_path, entry):
    from mat_core.vasp.workflows import atomate_runner

    source = tmp_path / "source.vasp"
    source.write_text("fake geometry")
    target = tmp_path / "input"

    def generator(directory, structure, **kwargs):
        directory.mkdir()
        (directory / "workflow.py").write_text(entry + "\n")
        (directory / "workflow.json").write_text("{}", encoding="utf-8")

    prepare_pycode_relax(
        {"stage": "dft_single_point", "structure_path": str(source), "work_directory": str(target)},
        manager=SimpleNamespace(data={}),
        generator=generator,
    )
    helper = target / "_handoff_atomate_runner.py"
    assert helper.read_bytes() == Path(atomate_runner.__file__).read_bytes()
    code = (target / "atomate_relax.py").read_text()
    assert "from _handoff_atomate_runner import main" in code and entry not in code
    compile(helper.read_text(encoding="utf-8"), "runner.py", "exec")


@pytest.mark.parametrize("stage", ["dft_single_point", "dft_relax"])
@pytest.mark.parametrize("outcomes", [
    ["ok"], ["low", "ok"], ["error", "ok"], ["low", "low"], ["error", "error"],
])
def test_atomate_retry_only_exports_last_attempt(tmp_path, monkeypatch, stage, outcomes):
    from pathlib import Path
    import importlib
    worker = importlib.import_module("phase_agent.tools.remote.finalize_vasp")
    from tests.test_dft_magnetic_diagnostics import result, manager
    from phase_agent.evidence.task_failure_facts import task_failure_facts
    from phase_agent.agents.simulation.dft_recalculation import review
    from pymatgen.core import Structure

    folder = tmp_path / "inputs" / "T"
    source = tmp_path / "sample.vasp"
    Structure.from_dict(result()["outputs"]["structure"]).to(filename=source, fmt="poscar")
    task = {"task_id": "T", "stage": stage, "task_key": "k", "batch_id": "b",
            "structure_id": "S1", "work_directory": str(folder), "structure_path": str(source)}
    prepare_pycode_relax(task, manager=manager())
    (folder / "task.json").write_text(json.dumps(task))
    initial = (folder / "workflow.json").read_bytes()
    calls, exports = [], []

    def run(path, **kwargs):
        directory = Path(path).parent
        config = json.loads((directory / "workflow.json").read_text())
        assert (directory / config["structure_file"]).read_bytes() == source.read_bytes()
        calls.append(config["incar_settings"][config["calculation"]])
        if outcomes[len(calls)-1] == "error":
            (directory / "OUTCAR").write_text("BRMIX: very serious problems")
            raise ValueError("electronic convergence failed")

    def parse(path, **kwargs):
        good = outcomes[len(calls)-1] == "ok"
        value = result(moments=(4.3, 3.6 if good else 2.1, 0))
        value["outputs"].update(final_frame_valid=True, training_frames=[])
        return value

    monkeypatch.setattr("runpy.run_path", run)
    monkeypatch.setattr(worker, "parse_vasp_result", parse)
    monkeypatch.setattr(worker, "export_batch_result", lambda *args: exports.append(args))
    def launch():
        wrapper = folder / "workflow.py"
        exec(compile(wrapper.read_text(), str(wrapper), "exec"), {"__file__": str(wrapper)})
    if outcomes[-1] == "ok":
        launch()
        launch()
    else:
        with pytest.raises((ValueError, RuntimeError)):
            launch()
        with pytest.raises(RuntimeError, match="exhausted"):
            launch()
    data = json.loads((folder / "result.json").read_text())
    assert len(calls) == len(outcomes) == len(data["atomate_attempts"])
    for outcome, attempt in zip(outcomes, data["atomate_attempts"]):
        if outcome == "error":
            assert attempt["diagnostics"]["failure_logs"]["outcar_signals"] == ["BRMIX"]
    assert len(exports) == 1 and (folder / "workflow.json").read_bytes() == initial
    if len(calls) == 2:
        assert calls[1]["AMIX_MAG"] == calls[0]["AMIX_MAG"] / 2
        assert calls[1]["MAGMOM"]["Mn"] == 3.5
    if outcomes[-1] == "ok":
        assert data["status"] == "completed"
        assert data["outputs"]["spin_state_check"]["status"] == "passed"
    else:
        assert data["status"] == "failed" and data["dft_discarded"]
        assert "training_frames" not in data["outputs"] and not (folder / "training.json").exists()
        assert not task_failure_facts({"tasks": [data]})["actionable_failures"]
        with pytest.raises(ValueError, match="exhausted"):
            review({"tasks": [data]}, ["T"])


def test_attempt_logs_are_bounded_and_corrupt_logs_are_optional(tmp_path):
    import gzip
    from phase_agent.tools.remote.finalize_vasp import _failure_logs

    correction = {"handler": {"@class": "VaspErrorHandler"}, "errors": ["brmix"]}
    logs = [{"corrections": []}, {"corrections": [correction] * 6}]
    path = tmp_path / "custodian.json.gz"
    path.write_bytes(gzip.compress(json.dumps(logs).encode()))
    (tmp_path / "OUTCAR.gz").write_bytes(gzip.compress(b"ZBRENT" + b" " * 300000 + b"EDDDAV"))
    evidence = _failure_logs(tmp_path)
    assert evidence["correction_count"] == 6
    assert len(evidence["corrections"]) == 3
    assert evidence["corrections"][-1]["handler"] == "VaspErrorHandler"
    assert evidence["outcar_signals"] == ["EDDDAV"]
    path.write_bytes(b"truncated")
    assert _failure_logs(tmp_path)["custodian.json_unreadable"]
