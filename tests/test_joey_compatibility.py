"""Smoke tests for the scientific environment shared with Joey_repo."""

import numpy as np
import pytest

from phase_agent.science.qbc.remote_dft_sampling import select_weighted_kmeans_pp


def test_layered_mc_and_occupation_backend():
    from mlip_kit.layered_mc import LayeredOxide_MCOrderingClass, plan_ordering_search
    from mlip_kit.layered_mc.occupation_history import decode_snapshot, encode_snapshot

    assert callable(LayeredOxide_MCOrderingClass)
    assert callable(plan_ordering_search)
    assert callable(decode_snapshot) and callable(encode_snapshot)


@pytest.mark.parametrize("fps", [True, False])
@pytest.mark.parametrize("power", [1024, 2])
def test_weighted_selection_uses_finite_relative_scores(fps, power):
    with np.errstate(over="raise", invalid="raise"):
        result = select_weighted_kmeans_pp(
            np.array([[2.0], [3.0]]), np.ones(2),
            reference_features=np.array([[0.0]]), n_select=1,
            fps=fps, distance_power=power, seed=0,
        )
    assert result == [1]


def test_exhausted_weights_still_spread_samples():
    # The only weighted point duplicates the reference. Fall back to distances.
    result = select_weighted_kmeans_pp(
        np.array([[0.0], [2.0], [3.0]]), np.array([1.0, 0.0, 0.0]),
        reference_features=np.array([[0.0]]), n_select=1, distance_power=1024,
    )
    assert result == [2]
