"""Prepare DFT inputs with the mat-core atomate2 generator."""

from pathlib import Path
from phase_agent.science.dft.incar_policy import layered_oxide_incar


def default_atomate_script(script):
    """Apply the BJ profile only to a newly generated mat-core task copy."""
    from phase_agent.tools.slurm.hpc_policy import directives, inspect_job, site_rules

    options, script = directives(script)
    profile = site_rules("BJ")["profiles"]["vasp"]
    if all(options.get(k) == profile[k] for k in ("partition", "gres")):
        if "mem" in options:
            script = script.replace(
                f"#SBATCH --mem={options['mem']}\n", f"#SBATCH --mem={profile['mem']}\n", 1
            )
        if "/etc/profile.d/modules.sh" not in script:
            script = script.replace(
                "\nmodule load ",
                "\nif ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi\nmodule load ",
                1,
            )
        script = script.replace(
            "/bin/activate\nconda activate ", "/etc/profile.d/conda.sh\nconda activate ", 1
        )
        inspect_job(script, site="BJ", strict=True)
    return script


def prepare_pycode_relax(task, *, manager, generator=None, comparison_model=None):
    stages = {"dft_relax": "relax", "dft_single_point": "static"}
    if task.get("stage") not in stages:
        raise ValueError("DFT 输入生成仅支持优化或单点")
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
            **layered_oxide_incar(
                incar.get(calculation), static=calculation == "static", structure_path=source
            ),
            "GGA": None,
        }
    }
    if calculation == "static":
        incar[calculation].update({"NSW": 0, "IBRION": -1})
    kpoints = dict(parameters.get("kpoints_settings") or {})
    if any(stage not in {"relax", "static"} for stage in kpoints):
        raise ValueError("仅允许 relax/static 阶段 KPOINTS 参数")
    kpoints = {calculation: kpoints.get(calculation) or {}}
    use_default = generator is None
    if use_default:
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
    if use_default and not task.get("reviewed_submit_script"):
        script = directory / "submit_gpu.sh"
        body = default_atomate_script(script.read_bytes())
        script.write_text(body, encoding="utf-8", newline="\n")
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
        # Normalize historical entry names and freeze the mat-core runner for remote execution.
        from mat_core.vasp.workflows import atomate_runner

        (directory / "_handoff_atomate_runner.py").write_bytes(
            Path(atomate_runner.__file__).read_bytes()
        )
        for entry in entries:
            code = code.replace(entry, "from _handoff_atomate_runner import main")
        workflow.write_text(code, encoding="utf-8", newline="\n")
    workflow.rename(directory / "atomate_relax.py")
    system = manager.data.get("system_config") or {}
    policy = {
        "is_layered_oxide": system.get("is_layered_oxide", not task.get("mp_reference_id")),
        "dft_magnetic_abs_ranges": system.get("dft_magnetic_abs_ranges", {}),
    }
    workflow.write_text(
        "from pathlib import Path\n"
        "from phase_agent.tools.remote.finalize_vasp import finalize_vasp, run_atomate_task\n"
        f"run_atomate_task(Path(__file__).resolve().parent, {policy!r})\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "generator": "atomate",
        "backend": "pycode_atomate2_relax" if calculation == "relax" else "pycode_atomate2_static",
        "status": "pending",
        "calculation_directory": str(directory),
    }
