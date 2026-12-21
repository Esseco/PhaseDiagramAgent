"""MACE element-mean Δ(L1+L2) collapse monitor shipped with phase_agent.

Same metric as ``mlip_kit.al.monitoring.assess_structure_collapse``: per-atom
invariant MACE descriptors are averaged per element, concatenated in sorted
element order, and the initial/current vectors are compared with L1 + L2.
It lives here so HPC workers need only ``mace`` (already a preflight module),
not an extra ``mlip_kit`` installation. Descriptors reuse the calculator that is
already attached to the relaxing atoms, so no second model is loaded.
"""

import math

import numpy as np

INITIAL_RELAX_THRESHOLD = 50.0
HULL_REFRESH_THRESHOLD = 20.0
FORCE_JUMP_EV_PER_ANGSTROM = 1.0


def element_mean_vector(atoms, descriptors, elements):
    descriptors = np.asarray(descriptors, dtype=float)
    if descriptors.ndim != 2 or descriptors.shape[0] != len(atoms) or not len(atoms):
        raise ValueError(f"Expected one descriptor per atom, got shape {descriptors.shape}")
    symbols = np.asarray(atoms.get_chemical_symbols())
    blocks = np.full((len(elements), descriptors.shape[1]), 1e11, dtype=float)
    for index, element in enumerate(elements):
        mask = symbols == element
        if mask.any():
            blocks[index] = descriptors[mask].mean(axis=0)
    return blocks.ravel()


def l1_l2_distance(vector_a, vector_b):
    diff = np.asarray(vector_b, dtype=float) - np.asarray(vector_a, dtype=float)
    return float(np.linalg.norm(diff, ord=1) + np.linalg.norm(diff, ord=2))


def _descriptors(calculator, atoms):
    values = calculator.get_descriptors(atoms, invariants_only=True, num_layers=-1)
    if isinstance(values, list):  # committee calculator: use the main model
        values = values[0]
    return np.asarray(values, dtype=float)


class MaceCollapseMonitor:
    """Relaxation step callback; records failures above ``threshold``."""

    def __init__(self, initial_atoms, *, threshold, calculator_loader=None):
        if isinstance(threshold, bool) or not math.isfinite(float(threshold)) or threshold <= 0:
            raise ValueError("invalid_mace_collapse_threshold")
        self.initial_atoms = initial_atoms.copy()
        self.threshold = float(threshold)
        self.calculator_loader = calculator_loader
        self.previous_force = None
        self.failures = []
        self._calculator = None
        self._initial = {}

    def _calculator_for(self, atoms):
        if self._calculator is None:
            attached = getattr(atoms, "calc", None)
            if callable(getattr(attached, "get_descriptors", None)):
                self._calculator = attached
            elif self.calculator_loader is not None:
                self._calculator = self.calculator_loader()
            else:
                raise RuntimeError("mace_collapse_monitor_requires_mace_calculator")
        return self._calculator

    def score(self, atoms):
        calculator = self._calculator_for(atoms)
        elements = tuple(
            sorted(
                set(self.initial_atoms.get_chemical_symbols()) | set(atoms.get_chemical_symbols())
            )
        )
        if elements not in self._initial:
            self._initial[elements] = element_mean_vector(
                self.initial_atoms, _descriptors(calculator, self.initial_atoms), elements
            )
        current = element_mean_vector(atoms, _descriptors(calculator, atoms), elements)
        value = l1_l2_distance(self._initial[elements], current)
        if not math.isfinite(value):
            raise ValueError("invalid MACE descriptors for collapse monitor")
        return value

    def __call__(self, atoms):
        forces = np.asarray(atoms.get_forces(), dtype=float)
        if forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
            raise ValueError("collapse monitor requires finite atomic forces")
        maximum = float(np.linalg.norm(forces, axis=1).max())
        previous, self.previous_force = self.previous_force, maximum
        if previous is None or maximum - previous <= FORCE_JUMP_EV_PER_ANGSTROM:
            return None
        return self._check(
            atoms,
            {
                "previous_force_ev_per_angstrom": previous,
                "force_ev_per_angstrom": maximum,
                "force_increase_ev_per_angstrom": maximum - previous,
                "trigger": "force_jump",
            },
        )

    def check_final(self, atoms):
        return self._check(atoms, {"trigger": "final"})

    def _check(self, atoms, evidence):
        value = self.score(atoms)
        if value > self.threshold:
            self.failures.append(
                {
                    "score": value,
                    "threshold": self.threshold,
                    "metric": "mace_element_mean_l1_l2",
                    **evidence,
                }
            )
        return value


class RefreshFeatureRecorder(MaceCollapseMonitor):
    """Use the relaxation calculator only at the two endpoints, without classification."""

    def __init__(self, initial_atoms):
        self.initial_atoms = initial_atoms.copy()
        self.failures = []
        self._calculator = None
        self.calculator_loader = None
        self._initial = {}

    def __call__(self, atoms):
        return None

    def check_final(self, atoms):
        return self.score(atoms)


def compact_monitor_failures(failures):
    """Return (bounded_failures, total_count) keeping first, peak-score, and final entries."""
    items = list(failures or [])
    total = len(items)
    if total <= 3:
        return items, total
    peak_idx = max(
        range(total),
        key=lambda i: (
            float(items[i].get("score", float("-inf")))
            if isinstance(items[i], dict)
            else float("-inf")
        ),
    )
    chosen = sorted({0, peak_idx, total - 1})
    return [items[i] for i in chosen], total


def mace_collapse_monitor_factory(threshold, *, calculator_loader=None):
    return lambda atoms: MaceCollapseMonitor(
        atoms, threshold=threshold, calculator_loader=calculator_loader
    )
