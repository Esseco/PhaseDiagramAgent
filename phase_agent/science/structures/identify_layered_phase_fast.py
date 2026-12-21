"""Use the same stacking classifier locally and in frozen remote runtimes."""

from hashlib import sha256
from pathlib import Path

if Path(__file__).with_name("_frozen_registry.py").is_file():
    from . import _frozen_registry as registry
else:
    from mat_core.struct.layered import phase as registry

STACKING_VERSION = registry.STACKING_VERSION
STACKING_ADAPTER_SHA256 = sha256(Path(__file__).read_bytes()).hexdigest()
STACKING_REGISTRY_SHA256 = sha256(Path(registry.__file__).read_bytes()).hexdigest()


def _is_op2(report):
    """Recognize a two-gap repeat with compatible observed ion coordination."""
    gaps = report["layer_types"]
    mappings = report.get("registry", ())
    sites = set(report["site_types"])
    return (
        report["phase"] == "OP"
        and report["reason"] == "mixed_or_long_period"
        and len(gaps) >= 2
        and len(gaps) % 2 == 0
        and set(gaps[:2]) == {"O", "P"}
        and gaps == gaps[:2] * (len(gaps) // 2)
        and len(mappings) == len(gaps)
        and mappings == mappings[:2] * (len(mappings) // 2)
        and tuple(mappings[0][i] for i in mappings[1]) == (0, 1, 2)
        and sites == {"O", "P"}
    )


def identify_layered_phase_fast(structure, *, cation="Na", layer_tolerance=0.08):
    result = registry.classify_layered_phase(
        structure, mobile_ion=cation, layer_tol=layer_tolerance
    )
    op2 = _is_op2(result)
    return {
        "phase": "OP2" if op2 else result["phase_with_layers"],
        "method": STACKING_VERSION,
        "cation_layer_types": result["layer_types"],
        "ambiguous_sites": result["site_types"].count("X"),
        "reason": None if op2 else result["reason"],
    }


def review_o_stacking(structure, *, cation="Na"):
    """Report O1/O3 family only when supported by the periodic interfaces."""
    result = identify_layered_phase_fast(structure, cation=cation)
    phase = result["phase"]
    return {**result, "stacking": f"{phase}-like" if phase in ("O1", "O3") else "unknown"}
