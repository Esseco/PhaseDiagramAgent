import pytest

from phase_agent.persistence.ledger.result_validation import (
    InvalidScientificResult,
    validate_result_binding,
)
from phase_agent.tools.state.reconcile_task_results import reconcile_task_results


@pytest.mark.parametrize(
    ("dtype", "error", "accepted"),
    [("float32", 2.4e-6, True), ("float32", 6e-6, False), ("float64", 2.4e-6, False)],
)
def test_refresh_energy_validation_uses_registered_worker_precision(dtype, error, accepted):
    prior = {
        "task_id": "refresh",
        "task_key": "key",
        "model_version": "model",
        "structure_id": "structure",
        "model_refresh_id": "frozen-plan",
        "stage": "relax_and_feature",
        "status": "pending",
        "parameters": {"model_refresh_operation": "predict", "mace_default_dtype": dtype},
    }
    result = {
        **{k: prior[k] for k in ("stage", "structure_id", "task_id", "task_key", "model_version")},
        "status": "completed",
        "outputs": {
            "mlip_name": "MACE",
            "mlip_version": "model",
            "energy": -432.0,
            "energy_per_atom": -6.0 + error,
            "energy_unit": "eV",
            "composition": {"Na": 18, "Co": 18, "O": 36},
        },
    }
    if accepted:
        validate_result_binding(result, prior)
    else:
        with pytest.raises(InvalidScientificResult, match="result_energy_per_atom_mismatch"):
            validate_result_binding(result, prior)
    state = reconcile_task_results({"tasks": [prior]}, [result])["state"]
    assert (state["tasks"][0]["status"] == "completed") is accepted
