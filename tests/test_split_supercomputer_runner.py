import json

from phase_agent.tools.slurm.slurm_batch_runner import SlurmBatchRunner
from phase_agent.tools.slurm.run_slurm_array_task import run_slurm_array_task
from phase_agent.tools.step_runner.advise_next_actions import advise_next_actions
from phase_agent.tools.step_runner.confirm_action_plan import confirm_action_plan
from phase_agent.tools.step_runner.file_protocol import write_json
from phase_agent.tools.step_runner.prepare_confirmed_plan import prepare_confirmed_plan
from phase_agent.tools.step_runner.recover_results import recover_results
from phase_agent.tools.step_runner.scheduler_adapter import MockSchedulerAdapter
from phase_agent.tools.step_runner.submit_prepared_jobs import submit_prepared_jobs


def _task(index, stage, model="m1"):
    return {
        "task_id": f"T{index:04d}", "task_key": f"K{index:04d}",
        "object_id": f"S{index:04d}", "structure_id": f"S{index:04d}",
        "stage": stage, "status": "pending", "model_version": model,
        "parameters": {"fixed": True},
    }


def _state(tasks):
    return {
        "confirmed_config_version": "config-1", "tasks": tasks,
        "pending_tasks": list(tasks),
        "budget_reservations": {
            row["task_key"]: {"status": "reserved", "reserved_cost": 1.0,
                              "stage": row["stage"]} for row in tasks
        },
        "reserved_relative_cost": float(len(tasks)),
    }


def test_stage_batch_sizes_and_compatibility(tmp_path):
    tasks = (
        [_task(i, "relax_and_feature") for i in range(1, 206)]
        + [_task(250, "relax_and_feature", model="m2")]
        + [_task(i, "deep_search") for i in range(300, 341)]
        + [_task(i, "dft_single_point") for i in range(500, 503)]
    )
    state = _state(tasks)
    runner = SlurmBatchRunner(
        tmp_path / "jobs", worker_command=["worker"],
        stage_batch_sizes={"relax_and_feature": 100, "deep_search": 20,
                           "dft_single_point": 1},
        dispatcher=lambda task: {"status": "pending", "outputs": {"generator": "atomate"}},
        stage_profiles={"dft": {"stages": ["dft_single_point"], "vasp_command": "vasp_std"}},
    )
    sizes = []
    while True:
        result = runner.prepare(state); state = result["state"]
        if result["status"] == "no_tasks":
            break
        sizes.append(len(result["batch"]["task_ids"]))
    assert sizes == [100, 100, 5, 1, 20, 20, 1, 1, 1, 1]


def test_plan_prepare_submit_are_idempotent(tmp_path):
    summary_path = tmp_path / "summary.json"
    write_json(summary_path, {"summary_id": "summary-1", "config_version": "config-1"})
    calls = []
    def client(payload):
        calls.append(payload)
        return {"actions": [{"tool": "run_calculation_stage"}], "reason": "test"}
    first = advise_next_actions(summary_path, tmp_path / "plans", agent_client=client,
                                config_version="config-1", node_role="login")
    second = advise_next_actions(summary_path, tmp_path / "plans", agent_client=client,
                                 config_version="config-1", node_role="login")
    assert first["plan"]["plan_id"] == second["plan"]["plan_id"]
    assert len(calls) == 1
    confirm_action_plan(first["plan_path"], user_confirmed=True, node_role="login")
    state_path = tmp_path / "state.json"; write_json(state_path, _state([_task(1, "deep_search")]))
    runner = SlurmBatchRunner(tmp_path / "jobs", worker_command=["worker"],
                              stage_batch_sizes={"deep_search": 20})
    prepared = prepare_confirmed_plan(state_path, first["plan_path"], batch_runner=runner,
                                      expected_config_version="config-1", node_role="compute")
    repeated = prepare_confirmed_plan(state_path, first["plan_path"], batch_runner=runner,
                                      expected_config_version="config-1", node_role="compute")
    assert len(prepared["batches"]) == 1
    assert repeated["status"] == "already_prepared_or_no_tasks"
    scheduler = MockSchedulerAdapter()
    submitted = submit_prepared_jobs(state_path, scheduler=scheduler, node_role="login")
    repeated_submit = submit_prepared_jobs(state_path, scheduler=scheduler, node_role="login")
    assert len(submitted["submitted"]) == 1
    assert repeated_submit["status"] == "nothing_to_submit"
    assert len(scheduler.submissions) == 1


def test_partial_and_duplicate_recovery_settle_once(tmp_path):
    state_path = tmp_path / "state.json"; summary_path = tmp_path / "summary.json"
    runner = SlurmBatchRunner(tmp_path / "jobs", worker_command=["worker"],
                              stage_batch_sizes={"deep_search": 20})
    state = runner.prepare(_state([_task(1, "deep_search"), _task(2, "deep_search")]))["state"]
    write_json(state_path, state)
    run_slurm_array_task(
        state["slurm_batches"][0]["manifest_path"], 0,
        executor=lambda task: {"status": "completed", "actual_cost": 0.7},
    )
    first = recover_results(state_path, summary_path, result_collector=runner,
                            config_version="config-1", node_role="compute")
    second = recover_results(state_path, summary_path, result_collector=runner,
                             config_version="config-1", node_role="compute")
    assert first["results_found"] == 1
    assert first["state"]["budget_usage"]["total_relative_cost"] == 0.7
    assert second["results_found"] == 0
    assert second["state"]["budget_usage"]["total_relative_cost"] == 0.7


def test_dft_confirmation_is_per_batch_and_invalidated_on_change(tmp_path):
    class Scheduler:
        def __init__(self):
            self.calls = []

        def submit(self, script_path):
            self.calls.append(script_path)
            return {"status": "submitted", "job_id": str(len(self.calls))}

    path = tmp_path / "jobs.json"
    jobs = []
    for i in range(2):
        root = tmp_path / str(i)
        (root / "task").mkdir(parents=True)
        (root / "submit.sbatch").write_text("script")
        (root / "manifest.json").write_text("[]")
        (root / "task/POSCAR").write_text("original")
        jobs.append({"batch_id": str(i), "backend": "atomate_vasp",
                     "script_path": str(root / "submit.sbatch"),
                     "manifest_path": str(root / "manifest.json"), "status": "prepared"})
    write_json(path, {"slurm_batches": jobs})
    scheduler = Scheduler()

    def send(code=None):
        return submit_prepared_jobs(path, scheduler=scheduler, node_role="login", confirm_dft=code)

    pending = send()
    assert pending["status"] == "dft_confirmation_required" and not scheduler.calls
    pending["state"]["slurm_batches"][0]["checksum"] = "changed"
    write_json(path, pending["state"])
    updated = send(pending["confirmation_code"])
    assert not scheduler.calls
    (tmp_path / "0/task/POSCAR").write_text("changed")
    refreshed = send(updated["confirmation_code"])
    assert not scheduler.calls and refreshed["confirmation_code"] != updated["confirmation_code"]
    next_batch = send(refreshed["confirmation_code"])
    assert len(scheduler.calls) == 1 and next_batch["batch_id"] == "1"
    assert send(refreshed["confirmation_code"])["status"] == "dft_confirmation_required"
    assert len(scheduler.calls) == 1
    assert send(next_batch["confirmation_code"])["status"] == "submitted"
    assert len(scheduler.calls) == 2


def test_explicit_dft_marker_and_changed_parameters_require_new_confirmation():
    from phase_agent.tools.step_runner.submit_prepared_jobs import dft_submission_check

    batch = {"batch_id": "b", "task_ids": ["t"], "requires_dft_confirmation": True}
    state = {"tasks": [{"task_id": "t", "parameters": {"ENCUT": 500}}]}
    code = dft_submission_check(state, batch, None)["confirmation_code"]
    state["tasks"][0]["parameters"]["ENCUT"] = 600
    assert dft_submission_check(state, batch, code)["confirmation_code"] != code


def test_submission_packages_import_in_either_order():
    import subprocess
    import sys
    from pathlib import Path

    for first, second in (("step_runner", "remote"), ("remote", "step_runner")):
        subprocess.run(
            [sys.executable, "-B", "-c",
             f"from phase_agent.tools import {first}, {second}; "
             "assert callable(step_runner.submit_prepared_jobs) and callable(remote.submit_remote)"],
            cwd=Path(__file__).resolve().parents[1], check=True,
        )
