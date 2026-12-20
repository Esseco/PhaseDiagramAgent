"""Confirmed INCAR overrides for the layered-oxide search project."""

import math
from copy import deepcopy


def mp_sampling_parameters(parameters):
    """Fill reciprocal density and electronic tolerance for active-learning DFT."""
    from pymatgen.io.vasp.sets import MPRelaxSet, MPStaticSet

    result = deepcopy(parameters or {})
    incars = result["incar_settings"] = result.get("incar_settings") or {}
    meshes = result["kpoints_settings"] = result.get("kpoints_settings") or {}
    for stage, input_set in (("relax", MPRelaxSet), ("static", MPStaticSet)):
        incar = incars[stage] = incars.get(stage) or {}
        if incar.get("EDIFF") is None and incar.get("EDIFF_PER_ATOM") is None:
            incar["EDIFF_PER_ATOM"] = input_set.CONFIG["INCAR"]["EDIFF_PER_ATOM"]
        if incar.get("KSPACING") is None and not meshes.get(stage):
            density = (
                MPStaticSet().reciprocal_density if stage == "static"
                else MPRelaxSet.CONFIG["KPOINTS"]["reciprocal_density"]
            )
            meshes[stage] = {"reciprocal_density": density}
    return result


def layered_oxide_incar(settings=None, *, static=False, structure_path=None):
    settings = dict(settings or {})
    if "EDIFF_PER_ATOM" in settings:
        rate = settings.pop("EDIFF_PER_ATOM")
        if rate is not None and settings.get("EDIFF") is None:
            from pymatgen.core import Structure

            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or (
                not math.isfinite(rate) or rate <= 0
            ):
                raise ValueError("EDIFF_PER_ATOM must be a positive finite number")
            if structure_path is None:
                raise ValueError("EDIFF_PER_ATOM requires the input structure")
            # Supply the total explicitly so the generator's inherited EDIFF
            # cannot take precedence over the requested per-atom criterion.
            settings["EDIFF"] = rate * len(Structure.from_file(structure_path))
    return {
        **settings,
        "NELM": (settings or {}).get("NELM", 200),
        **({"ENCUT": 520} if static else {}),
        "ALGO": "Normal",
        "ISMEAR": (settings or {}).get("ISMEAR", 0),
        "SIGMA": (settings or {}).get("SIGMA", 0.05),
        "AMIX": (settings or {}).get("AMIX", 0.2),
        "BMIX": (settings or {}).get("BMIX", 0.0001),
        "AMIX_MAG": (settings or {}).get("AMIX_MAG", 0.8),
        "BMIX_MAG": (settings or {}).get("BMIX_MAG", 0.0001),
    }
