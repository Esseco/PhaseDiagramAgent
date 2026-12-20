from copy import deepcopy

from phase_agent.analysis.convergence.mlip_relaxation import relaxation_failure, reject_relaxation
from phase_agent.science.mlip.initial_feature_warning import initial_relax_view
from phase_agent.science.mlip.slurm_executor import execute_mlip_task


def test_initial_feature_warning_and_replay(tmp_path, monkeypatch):
    task = dict(
        stage="relax_and_feature",
        structure_id="s",
        relax_mc_bundle_id="bundle",
        initial_feature_warning=True,
        result_path=str(tmp_path / "result.json"),
        worker_job=dict(operation="relax", model_path="fake", structure_path="initial.vasp"),
    )
    output = dict(
        status="completed",
        optimizer_converged=True,
        mlip_name="MACE",
        relaxation_observation=dict(monitor_complete=True, extrapolation_failure=True),
        extrapolation_monitor=dict(
            extrapolation_failure=True,
            final_feature_difference=201.0,
            failures=[dict(metric="mace_element_mean_l1_l2", score=201.0)],
        ),
    )
    monkeypatch.setattr(
        "phase_agent.science.mlip.slurm_executor.run_mace_worker", lambda job: output
    )
    result = execute_mlip_task(task)
    assert relaxation_failure(result) is None
    assert result["outputs"]["extrapolation_monitor"]["feature_warning"]
    raw = execute_mlip_task({**task, "initial_feature_warning": False})
    assert relaxation_failure(raw) == "extrapolation_failure"
    original = deepcopy(raw)
    assert initial_relax_view(task, raw) == result
    assert raw == original
    for override in (
        {"stage": "deep_search"},
        {"parameters": {"model_refresh_operation": "relax"}},
        {"relax_mc_bundle_id": None},
    ):
        assert initial_relax_view({**task, **override}, raw) is raw
    reject_relaxation(raw, "optimizer_not_converged")
    assert initial_relax_view(task, raw) is raw
    output["optimizer_converged"] = False
    assert execute_mlip_task(task)["checks_passed"] is False
