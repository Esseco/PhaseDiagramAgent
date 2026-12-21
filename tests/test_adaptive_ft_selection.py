import numpy as np
import pytest

from phase_agent.science.qbc.remote_dft_sampling import adaptive_ft_indices
from phase_agent.science.training.joint_sampling import selection_figure
from phase_agent.configuration.defaults.default_layered_search_config import default_layered_search_config


def select(qbc, quota=4, fixed=1):
    return adaptive_ft_indices(
        np.array([[0.], [9.], [1.], [3.]]), np.array([5., 1., 1., 1.]), None,
        [{"f_std_max": v / 1000} for v in qbc], quota=quota, fixed=fixed,
        policy={"min_count": 2, "force_std_max_mev_a": 5}, seed=0, power=2,
    )


def test_base_not_prefiltered_then_remaining_high_risk_only():
    assert select([1, 5, 8, 3]) == [0, 2]
    assert select([1, 5, 8, 3], fixed=2) == [2]
    assert select([1, 5, 8, 3], quota=1) == [0]
    assert select([1, 5, 8, 3], fixed=0) == [0, 1, 2]


@pytest.mark.parametrize("qbc", [[0]*4, [1, 2, np.nan, 5], [1, 2, -1, 5]])
def test_invalid_committee(qbc):
    with pytest.raises(ValueError):
        select(qbc)


def test_four_roles():
    fig = selection_figure(["history", "pool", "protected", "new_ft", "pt_train", "pt_valid"],
                           dict(pc1=range(6), pc2=range(6), explained_variance_ratio=[1]), "Test")
    assert fig.axes[0].get_legend_handles_labels()[1] == [
        "Candidate pool (4)", "Previous DFT (1)", "Current PT (2)", "Current FT (2)"
    ]


def test_new_project_monitor():
    monitor = default_layered_search_config()["mlip"]["collapse_monitor"]
    assert monitor["feature_difference_threshold"] == 1000


def test_calibration_requires_exact_model_single_point_and_geometry(tmp_path):
    from phase_agent.analysis.feedback.qbc_calibration import paired_errors, publish_qbc

    candidate = dict(model_version="m", structure_sha256="s", f_std_max=.006, force_qbc_members=3)
    task = dict(stage="dft_single_point", model_version="m", task_id="t", input_structure_sha256="s")
    state = dict(qbc_candidates=[candidate], tasks=[task])
    forces = [dict(model_version="m", task_id="t", comparison_status="completed",
                   force_abs_error_eV_per_A=v) for v in [.1, .2, 0.]]
    pairs = paired_errors(state, "m", forces)
    assert pairs[0]["force_std_max_mev_a"] == 6
    assert pairs[0]["force_mae_mev_a"] == pytest.approx(100)
    publish_qbc(tmp_path, pairs)
    assert (tmp_path / "qbc_error.png").is_file()
    for overrides in [dict(model_version="other"), dict(stage="dft_relax"),
                      dict(input_structure_sha256="other")]:
        state["tasks"] = [{**task, **overrides}]
        assert not paired_errors(state, "m", forces)
    state["tasks"] = [task]
    candidate["force_qbc_members"] = 1
    assert not paired_errors(state, "m", forces)


def test_loss_from_single_attributable_log(tmp_path):
    from phase_agent.tools.remote.collect_training_results import loss_history
    from phase_agent.analysis.feedback.training_parity import _publish_loss

    model = tmp_path / "com_1"
    model.mkdir()
    assert not loss_history(tmp_path, ["com_1"])
    (model / "m_train.txt").write_text(
        '{"epoch":1,"mode":"opt","loss":4}\n{"epoch":1,"mode":"opt","loss":2}\n'
        '{"epoch":1,"mode":"eval","loss":5}\n'
    )
    history = loss_history(tmp_path, ["com_1"])
    assert [r["loss"] for r in history] == [3, 5]
    assert _publish_loss(tmp_path, history)
    assert (tmp_path / "loss.png").is_file()


def test_default_minimum_counts_new_gs_but_not_historical_centers():
    n = 130
    features = np.arange(n, dtype=float)[:, None]
    # 20 new GS + 80 ordinary picks, then all remaining high-risk points.
    def choose(qbc, cap):
        return adaptive_ft_indices(
            features, np.ones(n), np.arange(-40, 0, dtype=float)[:, None],
            [{"f_std_max": v} for v in qbc], quota=cap - 20, fixed=20,
            policy={"force_std_max_mev_a": 5}, seed=0, power=2,
        )

    low = np.full(n, .005)
    base = choose(low, 130)
    assert len(base) == 80
    high = sorted(set(range(n)) - set(base))[:12]
    low[high] = .006
    extended = choose(low, 130)
    assert extended[:80] == base
    assert set(extended[80:]) == set(high)
    assert len(choose(low, 105)) == 85
