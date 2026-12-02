"""The shipped MACE collapse monitor matches mlip_kit and reuses the attached calculator."""

import numpy as np
import pytest
from ase import Atoms

from phase_agent.science.mlip.mace_collapse_monitor import (
    HULL_REFRESH_THRESHOLD,
    INITIAL_RELAX_THRESHOLD,
    MaceCollapseMonitor,
)


class FakeMace:
    def __init__(self, committee=False):
        self.calls = 0
        self.committee = committee

    def get_descriptors(self, atoms, invariants_only=True, num_layers=-1):
        self.calls += 1
        pos = atoms.get_positions()
        values = np.column_stack([pos[:, 0], pos[:, 1] * 0.5, np.zeros(len(atoms))])
        return [values, values * 9] if self.committee else values

    def get_forces(self, atoms=None):
        return np.zeros((len(atoms), 3))


def _pair(shift):
    init = Atoms(
        "NaCoO2", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], cell=[8] * 3, pbc=True
    )
    final = init.copy()
    final.positions[:, 0] += shift
    return init, final


@pytest.mark.parametrize("committee", [False, True])
def test_monitor_matches_mlip_kit_and_reuses_attached_calculator(committee):
    from mlip_kit.al.monitoring import assess_structure_collapse

    assert (INITIAL_RELAX_THRESHOLD, HULL_REFRESH_THRESHOLD) == (50.0, 20.0)
    calc = FakeMace(committee)
    init, final = _pair(8.0)
    final.calc = calc

    def loader():
        raise AssertionError("must reuse the relaxing calculator, not load a second model")

    refresh = MaceCollapseMonitor(init, threshold=20.0, calculator_loader=loader)
    score = refresh.check_final(final)
    expected = assess_structure_collapse(init, final, calculator=FakeMace(), tier="hull_refresh")
    assert score == pytest.approx(expected["score"])
    assert refresh.failures and refresh.failures[0]["threshold"] == 20.0

    initial = MaceCollapseMonitor(init, threshold=50.0, calculator_loader=loader)
    assert initial.check_final(final) == pytest.approx(score)
    assert initial.failures == []


def test_monitor_loads_model_only_when_no_mace_calculator_attached():
    loads = []
    init, final = _pair(1.0)

    def loader():
        loads.append(1)
        return FakeMace()

    monitor = MaceCollapseMonitor(init, threshold=20.0, calculator_loader=loader)
    monitor.check_final(final)
    monitor.check_final(final)
    assert loads == [1]
    with pytest.raises(RuntimeError, match="requires_mace_calculator"):
        MaceCollapseMonitor(init, threshold=20.0).check_final(final)
