"""Explicit local MLIP selection and loading boundary.

The application stores the selected framework and weights. Heavy model
imports remain inside the worker environment.
"""

from __future__ import annotations


def model_spec(model: dict | None, *, model_path=None):
    model = dict(model or {})
    framework = str(model.get("framework") or model.get("type") or "mace").lower()
    name = model.get("model_name") or model.get("name") or model.get("version")
    path = model_path or model.get("model_path")
    return {
        "framework": framework,
        "model_name": name,
        "model_path": path,
        "device": model.get("device", "cpu"),
        "head": model.get("mace_head") or model.get("head"),
        "default_dtype": model.get("mace_default_dtype", "float64"),
    }


def create_calculator(model: dict | None, *, model_path=None):
    from mlip_kit.md.calculators import create_mlip_calculator
    from mlip_kit.md.model_config import model_config

    spec = model_spec(model, model_path=model_path)
    framework = spec["framework"]
    path = spec["model_path"]
    preset = spec["model_name"] or framework
    options = {"model_path": str(path)} if path is not None else {}
    if framework == "mace":
        if path is not None:
            # A named trained model is usually a version label, not a Joey preset.
            preset = framework
            options["head"] = spec["head"]
        elif not spec["model_name"]:
            raise ValueError("mlip.model_path_or_model_name_required")
        elif spec["head"] is not None:
            options["head"] = spec["head"]
        options["default_dtype"] = spec["default_dtype"]
    selected = model_config(preset, **options)
    if selected["type"] != framework:
        raise ValueError("mlip.framework_model_mismatch")
    if "device" in selected:
        selected["device"] = spec["device"]
    return create_mlip_calculator(selected)


def validate_model_selection(config: dict) -> list[str]:
    model = config.get("mlip") or {}
    spec = model_spec(model)
    errors = []
    if spec["framework"] not in {"mace", "sevennet", "chgnet", "orb", "nep"}:
        errors.append(f"mlip.framework_unsupported:{spec['framework']}")
    if spec["framework"] != "mace" and (config.get("mlip_finetune") or {}).get("enabled"):
        errors.append("mlip.finetune_requires_mace")
    return errors
