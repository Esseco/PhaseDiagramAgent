"""Use the same stacking classifier locally and in frozen remote runtimes."""

from pathlib import Path

if Path(__file__).with_name("_frozen_registry.py").is_file():
    from . import _frozen_registry as registry
else:
    from mat_core.struct.layered import phase as registry

STACKING_VERSION = registry.STACKING_VERSION


def identify_layered_phase_fast(structure, *, cation="Na", layer_tolerance=0.08):
    result = registry.classify_layered_phase(
        structure, mobile_ion=cation, layer_tol=layer_tolerance
    )
    return {
        "phase": result["phase_with_layers"],
        "method": STACKING_VERSION,
        "cation_layer_types": result["layer_types"],
        "ambiguous_sites": result["site_types"].count("X"),
        "reason": result["reason"],
    }


def review_o_stacking(structure, *, cation="Na"):
    """Report O1/O3 family only when supported by the periodic interfaces."""
    result = identify_layered_phase_fast(structure, cation=cation)
    phase = result["phase"]
    return {**result, "stacking": f"{phase}-like" if phase in ("O1", "O3") else "unknown"}
