"""Reuse the installed Py-Code atomate2 relax generator without running VASP."""

from pathlib import Path
from phase_agent.science.dft.incar_policy import layered_oxide_incar


def prepare_pycode_relax(task, *, manager, generator=None, comparison_model=None):
    stages = {"dft_relax": "relax", "dft_single_point": "static"}
    if task.get("stage") not in stages:
        raise ValueError("Py-Code 接口只支持 DFT 优化或单点")
    calculation = stages[task["stage"]]
    parameters = dict(task.get("parameters") or {})
    unknown = set(parameters) - {"incar_settings", "kpoints_settings"}
    if unknown:
        raise ValueError(f"未支持的 DFT 参数：{sorted(unknown)}")
    record = manager.data.get("structures", {}).get(task.get("structure_id")) or {}
    source = Path(task.get("structure_path") or record.get("source_path") or "")
    if not source.is_file():
        raise FileNotFoundError(f"DFT 所选结构不存在：{source}")
    incar = dict(parameters.get("incar_settings") or {})
    if any(stage not in {"relax", "static"} for stage in incar):
        raise ValueError("仅允许 relax/static 阶段 INCAR 参数")
    incar = {
        calculation: {
            **layered_oxide_incar(incar.get(calculation), static=calculation == "static"),
            "GGA": None,
        }
    }
    if calculation == "static":
        incar[calculation].update({"NSW": 0, "IBRION": -1})
    kpoints = dict(parameters.get("kpoints_settings") or {})
    if any(stage not in {"relax", "static"} for stage in kpoints):
        raise ValueError("仅允许 relax/static 阶段 KPOINTS 参数")
    kpoints = {calculation: kpoints.get(calculation) or {}}
    if generator is None:
        from mat_core.vasp.inputs.generation import generate_atomate_input

        generator = generate_atomate_input
    directory = Path(task["work_directory"])
    generator(
        directory,
        source,
        calculation=calculation,
        incar_settings=incar,
        kpoints_settings=kpoints,
        job_name=f"DFT-{calculation}",
    )
    if calculation == "static":
        import json

        workflow_config = directory / "workflow.json"
        settings = json.loads(workflow_config.read_text(encoding="utf-8"))
        settings["run_vasp_kwargs"] = {
            "static": {"max_errors": 2, "custodian_kwargs": {"max_errors_per_job": 2}}
        }
        workflow_config.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    if comparison_model:
        import json

        model = {
            key: comparison_model.get(key)
            for key in ("version", "name", "model_path", "mace_head", "environment", "model_sha256")
            if comparison_model.get(key) is not None
        }
        model.setdefault("version", task.get("model_version"))
        (directory / "comparison_model.json").write_text(
            json.dumps(model, indent=2), encoding="utf-8"
        )
    workflow = directory / "workflow.py"
    code = workflow.read_text(encoding="utf-8")
    entries = (
        "from mat_core.vasp.workflows.atomate_runner import main",
        "from Process_Vasp.workflows.atomate_runner import main",
        "from Process_Vasp.atomate_runner import main",
        "from atomate_runner import main",
    )
    if any(entry in code for entry in entries):
        # Freeze the locally validated runner; the remote runtime may be older.
        from mat_core.vasp.workflows import atomate_runner

        (directory / "_handoff_atomate_runner.py").write_bytes(
            Path(atomate_runner.__file__).read_bytes()
        )
        for entry in entries:
            code = code.replace(entry, "from _handoff_atomate_runner import main")
        workflow.write_text(code, encoding="utf-8", newline="\n")
    workflow.rename(directory / "atomate_relax.py")
    workflow.write_text(
        '''"""Run one Py-Code relaxation and export the task result."""
import runpy
from pathlib import Path
from phase_agent.tools.remote.finalize_vasp import finalize_vasp
from phase_agent.tools.cost.runtime_observation import start_timer, runtime_observation
import json

root = Path(__file__).resolve().parent
exit_code = 0
workflow_error = None
timer = start_timer()
try:
    runpy.run_path(str(root / "atomate_relax.py"), run_name="__main__")
except BaseException as error:
    exit_code = 1
    workflow_error = {"type": type(error).__name__, "message": str(error)}
    raise
finally:
    task = json.loads((root / "task.json").read_text(encoding="utf-8"))
    runtime = runtime_observation(timer, task, {})
    result = finalize_vasp(root, exit_code=exit_code, runtime=runtime, workflow_error=workflow_error)
    if result["status"] != "completed" and exit_code == 0:
        raise RuntimeError("DFT relaxation failed or did not converge")
''',
        encoding="utf-8",
        newline="\n",
    )
    return {
        "generator": "atomate",
        "backend": "pycode_atomate2_relax" if calculation == "relax" else "pycode_atomate2_static",
        "status": "pending",
        "calculation_directory": str(directory),
    }
