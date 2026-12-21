"""Validate result values before mutating scientific ledgers; no model evaluation."""

from math import isfinite, isclose
from numbers import Real


class InvalidScientificResult(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def history_refresh_composition(result, *, bound_task=None):
    """Read the approved frame before any scientific ledger mutation."""
    task = result if bound_task is None else bound_task
    if bound_task is not None and result.get("history_replacement_ids") and not task.get("history_replacement_ids"):
        raise InvalidScientificResult("history_replacement_binding_mismatch:history_replacement_ids")
    if not task.get("history_replacement_ids") or result.get("status") != "completed":
        return None
    for key in ("history_replacement_ids", "structure_path", "input_structure_sha256"):
        if bound_task is not None and key in result and result[key] != task.get(key):
            raise InvalidScientificResult("history_replacement_binding_mismatch:" + key)
    from collections import Counter
    import hashlib
    from pathlib import Path
    from ase.io import read

    path = Path(task.get("structure_path") or "")
    try:
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != task.get("input_structure_sha256"):
            raise InvalidScientificResult("history_replacement_input_unavailable_or_changed")
        composition = dict(Counter(read(path).get_chemical_symbols()))
    except InvalidScientificResult:
        raise
    except (OSError, ValueError, RuntimeError, IndexError, KeyError, TypeError) as error:
        raise InvalidScientificResult("history_replacement_input_unavailable_or_changed") from error
    output = (result.get("outputs") or {}).get("composition")
    if output and output != composition:
        raise InvalidScientificResult("history_replacement_composition_mismatch")
    return composition


def validate_scientific_result(result, *, bound_task=None):
    if not isinstance(result, dict):
        raise InvalidScientificResult("result_object_required")
    for key in (
        "task_id",
        "task_key",
        "structure_id",
        "stage",
        "status",
        "model_version",
        "config_version",
    ):
        if result.get(key) is not None and not isinstance(result[key], str):
            raise InvalidScientificResult("result_identifier_required:" + key)
    for key in (
        "runtime_observation",
        "parameters",
        "worker_job",
        "job_accounting",
        "scheduler_accounting",
    ):
        if result.get(key) is not None and not isinstance(result[key], dict):
            raise InvalidScientificResult("result_object_required:" + key)
    for key in ("actual_mc_steps", "requested_max_mc_steps", "max_mc_steps"):
        value = result.get(key)
        if value is not None:
            try:
                valid = not isinstance(value, bool) and isfinite(float(value)) and float(value) >= 0
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                raise InvalidScientificResult("result_nonnegative_steps_required:" + key)
    for key in ("actual_cost", "estimated_cost"):
        value = result.get(key)
        if isinstance(value, Real) and (not isfinite(value) or value < 0):
            raise InvalidScientificResult("result_finite_nonnegative_cost_required:" + key)
    outputs = result.get("outputs")
    if outputs is not None and not isinstance(outputs, dict):
        raise InvalidScientificResult("result_outputs_object_required")
    outputs = outputs or {}
    history_refresh_composition(result, bound_task=bound_task)
    for key in (
        "phase_identification",
        "qbc",
        "spin_state_check",
        "magnetic_check",
    ):
        if outputs.get(key) is not None and not isinstance(outputs[key], dict):
            raise InvalidScientificResult("result_output_object_required:" + key)
    summary = outputs.get("pool_summary")
    if summary is not None and (
        not isinstance(summary, list) or any(not isinstance(row, dict) for row in summary)
    ):
        raise InvalidScientificResult("result_output_object_list_required:pool_summary")
    for key in ("energy", "energy_per_atom"):
        value = outputs.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
        ):
            raise InvalidScientificResult("result_finite_" + key + "_required")
    if (
        outputs.get("energy") is not None
        and result.get("stage")
        in {"relax_and_feature", "deep_search", "dft_single_point", "dft_relax"}
        and outputs.get("energy_unit") != "eV"
    ):
        raise InvalidScientificResult("result_energy_unit_eV_required")
    composition = outputs.get("composition")
    if composition is not None:
        if (
            not isinstance(composition, dict)
            or not composition
            or any(
                isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v < 0
                for v in composition.values()
            )
            or not any(v > 0 for v in composition.values())
        ):
            raise InvalidScientificResult("result_valid_composition_required")
        from pymatgen.core import Element

        try:
            for symbol in composition:
                Element(symbol)
        except (ValueError, TypeError, KeyError):
            raise InvalidScientificResult("result_valid_elements_required") from None
        task = result if bound_task is None else bound_task
        parameters = task.get("parameters") or {}
        # FP32 MACE can report a total and per-atom energy from separate reductions.
        fp32_refresh = (
            task.get("model_refresh_id")
            and task.get("stage") == "relax_and_feature"
            and parameters.get("model_refresh_operation") in {"predict", "relax"}
            and parameters.get("mace_default_dtype") == "float32"
            and outputs.get("mlip_name") == "MACE"
            and task.get("model_version")
            and outputs.get("mlip_version") == task["model_version"]
        )
        if (
            outputs.get("energy") is not None
            and outputs.get("energy_per_atom") is not None
            and not isclose(
                float(outputs["energy"]) / sum(composition.values()),
                float(outputs["energy_per_atom"]),
                abs_tol=5e-6 if fp32_refresh else 1e-6,
                rel_tol=1e-8,
            )
        ):
            raise InvalidScientificResult("result_energy_per_atom_mismatch")


def validate_result_binding(result, prior):
    for key in ("mp_reference_id", "mp_reference_protocol", "mp_reference_repo",
                "mp_reference_composition", "mp_material_id"):
        if key in result and result[key] != prior.get(key):
            raise InvalidScientificResult("result_binding_mismatch:" + key)
    validate_scientific_result(result, bound_task=prior)
    for key in ("task_key", "structure_id", "stage", "config_version", "model_version"):
        if prior.get(key) is not None and key in result and prior[key] != result[key]:
            raise InvalidScientificResult("result_binding_mismatch:" + key)
    if prior.get("energy_repair_source_model_version"):
        for key in ("energy_basis_repair_id", "energy_repair_source_task_id",
                    "energy_repair_source_record_id", "energy_repair_source_model_version",
                    "input_structure_sha256", "model_sha256", "parent_decision_id"):
            if key in result and result[key] != prior.get(key):
                raise InvalidScientificResult("result_binding_mismatch:" + key)
    validate_scientific_result({**prior, **result}, bound_task=prior)
