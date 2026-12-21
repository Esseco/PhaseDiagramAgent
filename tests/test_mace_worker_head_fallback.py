import sys
from types import ModuleType

from phase_agent.science.mlip.mace_worker import run_mace_worker


def test_old_mh1_task_without_head_uses_omat_pbe(tmp_path, monkeypatch):
    from ase import Atoms
    from ase.io import write

    initial = tmp_path / "initial.vasp"
    write(initial, Atoms("NaO", positions=[[0, 0, 0], [2, 2, 2]], cell=[4, 4, 4], pbc=True))
    monkeypatch.setattr("phase_agent.science.mlip.mace_worker._extrapolation_monitor_factory", lambda: lambda atoms: object())
    captured = {}
    module = ModuleType("mlip_kit.md.relax.mace_relax")
    def relax(structure, model, **kwargs):
        captured.update(kwargs)
        from pymatgen.core import Lattice, Structure
        Structure(Lattice.cubic(4), ["Na", "O"], [[0, 0, 0], [.5, .5, .5]]).to(
            filename=kwargs["output_path"], fmt="poscar")
        return {"status": "completed"}
    module.relax_structure_mace = relax
    monkeypatch.setitem(sys.modules, module.__name__, module)
    result = run_mace_worker({"operation": "relax", "structure_path": str(initial),
        "model_path": "/models/mace-mh-1.model", "model_version": "mace-mh-1",
        "output_directory": str(tmp_path), "parameters": {}})
    assert captured["head"] == "omat_pbe"
    assert result["status"] == "completed"


def test_packaged_relax_import_and_missing_backend_before_dispatch(tmp_path, monkeypatch):
    import pytest
    from phase_agent.science.mlip.mace_worker import preflight_mace_relax
    from phase_agent.tools.remote.manual_upload_runner import _bundle_mc_backend
    from phase_agent.tools.relax_mc_batch import run

    monkeypatch.setitem(sys.modules, "Process_MLIP", None)
    _bundle_mc_backend(tmp_path)
    assert (tmp_path / "mc_backend/mlip_kit/md/relax/mace_relax.py").is_file()
    preflight_mace_relax()
    monkeypatch.setitem(sys.modules, "mlip_kit.md.relax.mace_relax", None)
    monkeypatch.setattr(run, "validate_frozen_inputs", lambda root: None)
    (tmp_path / "batch.json").write_text('{"config":{"mlip":{"framework":"mace"}}}')
    with pytest.raises(RuntimeError, match="mace_relax_backend_preflight_failed"):
        run.run_batch(tmp_path, submit=True, io=object())


def test_frozen_mc_imports_without_legacy_repositories(tmp_path):
    import subprocess
    from phase_agent.tools.remote.manual_upload_runner import _bundle_mc_backend

    _bundle_mc_backend(tmp_path)
    subprocess.run(
        [sys.executable, "-I", "-c", """
import sys
from pathlib import Path
for name in ("Process_MLIP", "Process_AL_MC", "Process_Phasediagram", "Process_Vasp"):
    sys.modules[name] = None
root = Path("mc_backend").resolve()
sys.path.insert(0, str(root))
from mlip_kit.layered_mc import engine, plan_ordering_search
from mlip_kit.md.relax.mace_relax import relax_structure_mace as joey_relax
from mat_core.struct.analysis.framework_check import check_structure
assert Path(engine.__file__).resolve().is_relative_to(root)
assert engine.check_structure is check_structure
assert Path(sys.modules[joey_relax.__module__].__file__).resolve().is_relative_to(root)
assert callable(plan_ordering_search)
"""],
        cwd=tmp_path,
        check=True,
    )
