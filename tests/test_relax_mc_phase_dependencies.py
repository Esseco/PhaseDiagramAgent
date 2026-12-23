from pathlib import Path
import pytest
import importlib.util
import phase_agent

_helpers_path = Path(phase_agent.__file__).parents[1] / "tests/test_relax_mc_batch.py"
_spec = importlib.util.spec_from_file_location("relax_mc_dependency_helpers", _helpers_path)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
package, fake_executor = _helpers.package, _helpers.fake_executor
from phase_agent.tools.relax_mc_batch.run import SlurmIO
from phase_agent.tools.relax_mc_batch.dependencies import advance
from phase_agent.tools.relax_mc_batch.files import read, rebase, coordinator_profile


@pytest.fixture
def tmp_path(tmp_path_factory):
    return tmp_path_factory.mktemp("d")


def run_batch(root, *, submit, io, phase=None):
    # Exercise controllers directly; immutable inventory validation is covered
    # separately by the existing run_batch corruption regression.
    assert submit
    return advance(root, rebase(read(root / "batch.json"), root), io, phase=phase)


class FakeSlurm:
    def __init__(self, root, execute, manager):
        self.root, self.execute, self.manager = root, execute, manager
        self.rows = []
        self.running = set()
        self.missing = False
        self.uncertain = False

    def submit(self, path, *, dependency=None):
        job = str(100 + len(self.rows))
        self.rows.append((job, str(path), dependency))
        if self.uncertain:
            raise RuntimeError("lost receipt")
        if dependency is None and not self.missing:
            state = rebase(read(self.root / "workflow_state.json"), self.root)
            members = [b for b in state["slurm_batches"]
                       if b.get("array_name") == Path(path).stem or b["script_path"] == str(path)]
            assert members
            for batch in members:
                self.execute(batch, state, self.manager)
        return job

    def active(self, ids):
        return set(ids) & self.running


def setup(tmp_path, monkeypatch, **kwargs):
    manager, _, _, _, _, result = package(tmp_path)
    execute, calls = fake_executor(monkeypatch, **kwargs)
    root = Path(result["directory"])
    return root, FakeSlurm(root, execute, manager), calls


def test_single_partition_preview_includes_balanced_gpu_shards(tmp_path):
    from phase_agent.tools.relax_mc_batch.plan import attach_preview, profiles

    _, state, config, context, action = _helpers.fixture(tmp_path, count=13)
    stage_profiles = profiles(config)
    stage_profiles["mlip_gpu"]["partition_pool"] = ["v100m3"]
    config.setdefault("manual_upload", {})["stage_profiles"] = stage_profiles
    preview = attach_preview(action, state, context, config)["parameters"]["relax_mc_preview"]
    assert preview["stage_profiles"]["mlip_gpu"]["partition_pool"] == ["v100m3"]
    assert preview["workload"]["gpu_jobs_upper_by_wave"] == [4, 3, 3, 3]


def test_parallel_phase_dependencies_and_complete_feedback(tmp_path, monkeypatch):
    root, io, calls = setup(tmp_path, monkeypatch)
    first = run_batch(root, submit=True, io=io)
    assert first["status"] == "queued"
    # Two GPU partitions split 13 Relax tasks into 4+4+4+1 at a cap of five.
    assert len(first["gpu_job_ids"]) == 4
    assert io.rows[-1][2] == "afterany:" + ":".join(dict.fromkeys(j.split("_")[0] for j in first["gpu_job_ids"]))
    assert "--partition=p1" in Path(io.rows[-1][1]).read_text()
    assert "--gres" not in Path(io.rows[-1][1]).read_text()
    assert "--partition=p1" in (root / "submit_all.sh").read_text()
    count = len(io.rows)
    assert run_batch(root, submit=True, io=io)["status"] == "queued"
    assert len(io.rows) == count
    for phase in range(4):
        outcome = run_batch(root, submit=True, io=io, phase=phase)
        if phase < 3:
            assert outcome["status"] == "queued", outcome
            assert len(outcome["gpu_job_ids"]) == 3
            assert io.rows[-1][2] == "afterany:" + ":".join(dict.fromkeys(j.split("_")[0] for j in outcome["gpu_job_ids"]))
            count = len(io.rows)
            assert run_batch(root, submit=True, io=io, phase=phase)["status"] == "stale_phase"
            assert len(io.rows) == count
        else:
            assert outcome["status"] == "completed", outcome
    assert len(calls) == 46
    assert len(io.rows) < 17
    assert len([row for row in io.rows if row[2]]) == 4
    assert any("_" in j for j in first["gpu_job_ids"])
    assert read(root / "workflow_state.json")["relax_mc_remote"]["completed_mc_waves"] == [0, 1, 2]
    assert run_batch(root, submit=True, io=io)["submitted"] is False


@pytest.mark.parametrize("missing", [False, True])
def test_failed_or_missing_relax_blocks_mc(tmp_path, monkeypatch, missing):
    root, io, _ = setup(tmp_path, monkeypatch, fail_relax=True)
    io.missing = missing
    run_batch(root, submit=True, io=io)
    count = len(io.rows)
    outcome = run_batch(root, submit=True, io=io, phase=0)
    assert outcome["status"] == "paused", outcome
    assert len(io.rows) == count
    assert (root / "results.zip").is_file()


def test_uncertain_receipt_never_repeats_submission(tmp_path, monkeypatch):
    root, io, _ = setup(tmp_path, monkeypatch)
    io.uncertain = True
    assert run_batch(root, submit=True, io=io)["status"] == "failed"
    state = read(root / "workflow_state.json")
    assert state["slurm_batches"][0]["submission_state"] == "submitting"
    assert not state["slurm_batches"][0].get("job_id")
    assert run_batch(root, submit=True, io=io)["submitted"] is False
    assert len(io.rows) == 1


def test_sbatch_dependency_receipt(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import subprocess

    calls = []

    def capture(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(stdout="234;cluster\n")

    monkeypatch.setattr(subprocess, "run", capture)
    (tmp_path / "job.sh").write_bytes(b"#!/bin/bash\ntrue\n")
    assert SlurmIO().submit(tmp_path / "job.sh", dependency="afterany:1:2") == "234"
    assert calls[0][2] == "--dependency=afterany:1:2"


def test_cpu_profile_rejects_gpu():
    with pytest.raises(ValueError, match="must_not_request_GPU"):
        coordinator_profile(
            {"relax_mc_cpu": {"slurm_options": {"partition": "p1", "gres": "gpu:1"}}}
        )


def test_terminal_analysis_publishes_named_output(tmp_path):
    from phase_agent.tools.relax_mc_batch.upload_driver import publish_output
    import json

    work = tmp_path / "epoch0_RelaxMC_Batch01_input" / "work"
    work.mkdir(parents=True)
    (work / "results.zip").write_bytes(b"verified archive")
    publish_output(work, {"status": "completed"})
    output = tmp_path / "epoch0_RelaxMC_Batch01_output"
    assert (output / "results.zip").read_bytes() == b"verified archive"
    import zipfile

    with zipfile.ZipFile(output / "diagnostics.zip") as archive:
        assert json.loads(archive.read("run_status.json"))["status"] == "completed"
    assert {p.name for p in output.iterdir()} == {"results.zip", "diagnostics.zip"}


def test_missing_cpu_group_receipt_blocks_next_phase(tmp_path, monkeypatch):
    from phase_agent.tools.relax_mc_batch.files import write
    from phase_agent.tools.remote.integrity import file_checksum

    root, io, _ = setup(tmp_path, monkeypatch)
    run_batch(root, submit=True, io=io)
    state = rebase(read(root / "workflow_state.json"), root)
    spec = root / "phase_analysis_0" / "phase_wave.json"
    spec.parent.mkdir(exist_ok=True)
    spec.write_text('{"tasks":[{"task_id":"missing"}]}', encoding="utf8")
    state["relax_mc_remote"]["phase_controllers"]["0"]["phase_groups"] = {
        "spec_relative": "phase_analysis_0/phase_wave.json",
        "spec_checksum": file_checksum(spec),
        "group_count": 1,
        "job_id": "999",
    }
    write(root / "workflow_state.json", rebase(state, root, portable=True))
    count = len(io.rows)
    result = run_batch(root, submit=True, io=io, phase=0)
    assert result["status"] == "failed"
    assert "phase_analysis_group_receipt_missing" in result["reason"]
    assert len(io.rows) == count


@pytest.mark.parametrize("held", [False, True])
def test_recover_initial_relax_to_all_mc_waves(tmp_path, monkeypatch, held):
    import shutil
    from phase_agent.tools.relax_mc_batch.files import write
    from phase_agent.tools.relax_mc_batch.resume_relax import resume_relax
    from phase_agent.tools.relax_mc_batch.upload_driver import prepare_work
    from phase_agent.tools.remote.integrity import file_checksum

    if held:
        defaults = _helpers.default_layered_search_config

        def small_wave_config():
            config = defaults()
            config["mlip"].setdefault("collapse_monitor", {})["initial_relax_threshold"] = 50
            return config

        monkeypatch.setattr(_helpers, "default_layered_search_config", small_wave_config)
    manager, _, _, _, _, package_info = package(tmp_path, count=13 if held else 5)
    directory = tmp_path / "original_input"
    directory.mkdir()
    shutil.copyfile(package_info["upload_archive"], directory / "inputs.zip")
    source = prepare_work(directory)
    execute, calls = fake_executor(monkeypatch)
    io = FakeSlurm(source, execute, manager)
    run_batch(source, submit=True, io=io)
    state = read(source / "workflow_state.json")
    state["relax_mc_remote"]["status"] = "paused"
    if held:
        state["relax_mc_remote"]["initial_submission_recovery"] = {
            "status": "awaiting_relax_review"
        }
    retry = tmp_path / "retry"
    for i, task in enumerate(state["tasks"]):
        path = source / task["result_path"]
        task["calculation_result_path"] = task["result_path"]
        task["status"] = "completed"
        raw = read(path)
        geometry = path.parent / "initial_relaxed.vasp"
        shutil.copyfile(path.parent / "final.vasp", geometry)
        raw["outputs"].update(
            optimizer_converged=True,
            structure_path=str(geometry),
            structure_checksum=file_checksum(geometry),
        )
        raw["result_path"] = str(geometry)
        if held:
            raw.update(
                checks_passed=False,
                result_disposition="excluded_extrapolation_failure",
                relaxation_quality={"status": "rejected", "reason": "extrapolation_failure"},
            )
            raw["outputs"].update(
                extrapolation_monitor=dict(
                    feature_difference_threshold=50,
                    final_feature_difference=300,
                    extrapolation_failure=True,
                    failures=[dict(trigger="final", threshold=50, score=300)],
                ),
                relaxation_observation=dict(
                    identity_scheme="periodic_input_v1",
                    monitor_complete=True,
                    structure_id="hash",
                    extrapolation_failure=True,
                ),
            )
        write(path, raw)
        marker = path.with_name("task.finished.json")
        write(marker, {**read(marker), "result_checksum": file_checksum(path)})
        if held:
            task["status"] = "pending"
            task.pop("calculation_result_path")
            slot = Path(task["input_path"]).parent
            target = (retry / "inputs" / slot.parent.name / slot.name) if i == 0 else source / slot
            target.mkdir(parents=True, exist_ok=True)
            for name in ("result.json", "task.finished.json", "initial_relaxed.vasp"):
                if (path.parent / name).resolve() != (target / name).resolve():
                    shutil.copyfile(path.parent / name, target / name)
            (target / "initial_relax_traj.json").write_text("[{}]")
        elif i == 0:
            task["status"] = "failed"
            shutil.copytree(path.parent, retry / "results" / path.parent.name)
    write(source / "workflow_state.json", state)
    args = dict(
        source=source,
        retry=retry,
        bundle_id=read(source / "batch.json")["bundle_id"],
        archive_sha256=file_checksum(directory / "inputs.zip"),
    )
    if held:
        args["threshold"] = 500
    preview = resume_relax(**args)
    assert preview["relax_count"] == (13 if held else 5)
    dest = tmp_path / "continued_input"
    io.root = dest / "work"
    args.update(destination=dest, expected_digest=preview["result_digest"], io=io)
    before = len(calls)
    if held:
        from contextlib import nullcontext
        from phase_agent.tools.remote import run_mlip_batch as workers

        def local_batch(path, *, inprocess, archive_results):
            assert not archive_results
            saved = rebase(read(io.root / "workflow_state.json"), io.root)
            batch = next(
                b for b in saved["slurm_batches"] if Path(b["upload_directory"]) == path.parent
            )
            worker = read(path.parent / read(path)[0]["input_path"])
            assert worker["worker_job"]["parameters"]["feature_difference_threshold"] == 500
            execute(batch, saved, manager)
            return []

        monkeypatch.setenv("SLURM_JOB_ID", "123")
        monkeypatch.setenv("SLURM_JOB_PARTITION", "v100m3")
        monkeypatch.setenv("SLURM_MEM_PER_NODE", "30720")
        monkeypatch.setattr(workers, "_run_mlip_batch", local_batch)
        monkeypatch.setattr(workers, "_reuse_calculators", nullcontext)
        args.update(io=None, allocated=True)
        outcome = resume_relax(**args)
        assert outcome["status"] == "completed", outcome
        assert read(io.root / "result_summary.json")["completed_mc_waves"] == [0, 1, 2], outcome
        assert len(calls) > before and all(c[0] == "deep_search" for c in calls[before:])
        assert read(source / "workflow_state.json") == state
        return
    assert resume_relax(**args)["status"] == "queued"
    with pytest.raises(FileExistsError):
        resume_relax(**args)
    for phase in (1, 2, 3):
        outcome = run_batch(io.root, submit=True, io=io, phase=phase)
    assert outcome["status"] == "completed", outcome
    assert len(calls) > before and all(c[0] == "deep_search" for c in calls[before:])
    assert (tmp_path / "continued_output" / "results.zip").is_file()
    assert read(source / "workflow_state.json") == state
