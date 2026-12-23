"""Slurm arrays without a cluster, scheduler or scientific data."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from phase_agent.tools.slurm.job_arrays import array_groups, array_script
from phase_agent.tools.remote import submission_dispatcher as dispatch
from phase_agent.tools.remote.submission_handoff import prepare_handoff


def workers(tmp_path, n):
    paths = []
    for i in range(n):
        path = tmp_path / "inputs" / f"case {i}" / "GPU.sh"
        path.parent.mkdir(parents=True)
        path.write_bytes((
            f"#!/bin/bash\n#SBATCH --job-name=old-{i}\n#SBATCH -p v100m3\n"
            "#SBATCH --gres=gpu:1\n#SBATCH --mem=30G\n#SBATCH --output=out\n"
            'printf "%s" "$SLURM_ARRAY_TASK_ID" > result\n'
        ).encode())
        paths.append(path)
    return paths


def test_same_name_shared_parent_and_resume(tmp_path, monkeypatch):
    operation = tmp_path / "batch"
    paths = workers(operation, 40)
    root = Path(prepare_handoff(operation, paths)["folder"])
    monkeypatch.setenv("SLURM_JOB_ID", "fake")
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *a: None))
    monkeypatch.setattr(dispatch.shutil, "which", lambda _: "fake")
    monkeypatch.setattr(dispatch, "preflight_environment", lambda *a, **k: None)
    monkeypatch.setattr(dispatch, "preflight_models", lambda *a: None)
    calls = []

    def submit(command, **kw):
        calls.append(Path(kw["cwd"]) / command[-1])
        return SimpleNamespace(returncode=0, stdout="4451386\n", stderr="")

    monkeypatch.setattr(dispatch.subprocess, "run", submit)
    dispatch.run(root)
    dispatch.run(root)
    assert len(calls) == 1
    assert "#SBATCH --array=1-40" in calls[0].read_text()
    jobs = json.loads((root / ".submitted_jobs.json").read_text())["jobs"]
    assert {row["array_name"] for row in jobs.values()} == {calls[0].stem}
    assert {row["array_task_id"] for row in jobs.values()} == {f"4451386_{i}" for i in range(1, 41)}


def test_resources_dependencies_and_existing_arrays_stay_separate(tmp_path):
    paths = workers(tmp_path, 5)
    paths[2].write_bytes(paths[2].read_bytes().replace(b"30G", b"25G"))
    paths[4].write_bytes(paths[4].read_bytes().replace(b"#!/bin/bash", b"#!/bin/bash\n#SBATCH --array=1-3"))
    assert array_groups((i, p, i == 3) for i, p in enumerate(paths)) == [[0, 1], [2], [3], [4]]


def test_worker_directory_hash_and_bounds(tmp_path):
    bash = shutil.which("bash")
    if os.name == "nt":
        git = shutil.which("git")
        bash = Path(git).parents[1] / "bin/bash.exe" if git else None
    if not bash or not Path(bash).is_file():
        pytest.skip("Bash unavailable")
    paths = workers(tmp_path, 3)
    script = array_script(tmp_path, paths, "relax")

    def run(index):
        return subprocess.run([str(bash), script.name], cwd=tmp_path, check=False,
                              env=dict(os.environ, SLURM_ARRAY_TASK_ID=str(index))).returncode

    assert run(2) == 0
    assert (paths[1].parent / "result").read_text() == "2"
    assert not (paths[0].parent / "result").exists()
    assert run(4) != 0
    paths[0].write_bytes(b"#!/bin/bash\nexit 0\n")
    assert run(1) != 0


def test_site_cap_splits_without_dropping_members(tmp_path, monkeypatch):
    monkeypatch.setenv("PHASE_SLURM_ARRAY_MAX_TASKS", "2")
    groups = array_groups((i, p, "relax") for i, p in enumerate(workers(tmp_path, 5)))
    assert groups == [[0, 1], [2, 3], [4]]


def test_accounting_uses_element_ids_and_deduplicates_raw_ids(tmp_path, monkeypatch):
    from phase_agent.tools.remote import gpu_job_usage as usage

    jobs = {str(i): {"job_id": "123", "array_task_id": f"123_{i}"} for i in (1, 2)}
    (tmp_path / ".submitted_jobs.json").write_text(json.dumps({"jobs": jobs}))
    saved = []
    monkeypatch.setattr(usage, "save", lambda root, row: saved.append(row["job_id"]))
    monkeypatch.setattr(usage, "result_root", lambda p: p)

    def accounting(command, **kwargs):
        assert "123_1,123_2" in command
        rows = [f"{123+i}|12|gres/gpu=1|COMPLETED|test|123_{i}" for i in (1, 1, 2, 3)]
        return SimpleNamespace(stdout="\n".join(rows))

    monkeypatch.setattr(usage.subprocess, "run", accounting)
    assert usage.collect(tmp_path) == 2
    assert saved == ["124", "125"]


def test_wave_tail_shares_parent_and_only_pending_worker_retries(tmp_path, monkeypatch):
    from phase_agent.tools.relax_mc_batch import run

    monkeypatch.setattr(run, "checkpoint", lambda *args: None)
    paths = workers(tmp_path, 3)
    times = ["02:00:00", "02:00:00", "00:30:00"]
    for path, time in zip(paths, times):
        path.write_bytes(path.read_bytes().replace(b"#SBATCH -p", f"#SBATCH --time={time}\n#SBATCH -p".encode()))
    run._share_wave_time({("deep_search", "v100m3"): list(zip(paths, times))})
    batches = [dict(stage="deep_search", script_path=p, batch_id=str(i)) for i, p in enumerate(paths)]
    calls = []
    io = SimpleNamespace(submit=lambda p: calls.append(p) or str(123 + len(calls)))
    args = (tmp_path, {"relax_mc_remote": {"phase": 1}}, None, io, batches, {"bundle_id": "MC"})
    run.submit_batches(*args)
    assert len(calls) == 1
    assert "#SBATCH --time=02:00:00" in calls[0].read_text()
    assert {b["array_name"] for b in batches} == {calls[0].stem}
    assert [b["job_id"] for b in batches] == ["124_1", "124_2", "124_3"]
    run.submit_batches(*args)
    assert len(calls) == 1
    batches[-1] = dict(stage="deep_search", script_path=paths[-1], batch_id="retry")
    run.submit_batches(*args)
    assert calls[1:] == [paths[-1]]
    assert [b["job_id"] for b in batches] == ["124_1", "124_2", "125"]
