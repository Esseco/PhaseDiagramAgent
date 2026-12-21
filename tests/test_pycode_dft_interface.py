from types import SimpleNamespace
import pytest
from phase_agent.science.dft.prepare_pycode_relax import prepare_pycode_relax


def test_relax_uses_selected_path_and_gga_none(tmp_path):
    source = tmp_path / "selected.vasp"
    source.write_text("selected")
    target = tmp_path / "task"
    received = {}
    def generator(directory, structure, **kwargs):
        received.update(kwargs)
        assert structure == source
        directory.mkdir()
        (directory / "workflow.py").write_text("pass")
        (directory / "workflow.json").write_text("{}")
        (directory / "submit_gpu.sh").write_bytes(b"#!/bin/bash\n#SBATCH --mem=12G\n")
    output = prepare_pycode_relax({"stage": "dft_relax", "structure_path": str(source),
        "work_directory": str(target)}, manager=SimpleNamespace(data={}), generator=generator)
    assert (target / "submit_gpu.sh").read_bytes() == b"#!/bin/bash\n#SBATCH --mem=12G\n"
    assert received["calculation"] == "relax"
    assert received["incar_settings"]["relax"]["GGA"] is None
    settings = received["incar_settings"]["relax"]
    assert settings["ALGO"] == "Normal"
    assert {key: settings[key] for key in ("AMIX", "BMIX", "AMIX_MAG", "BMIX_MAG")} == {
        "AMIX": 0.2, "BMIX": 0.0001, "AMIX_MAG": 0.8, "BMIX_MAG": 0.0001}
    assert output["backend"] == "pycode_atomate2_relax"
    compile((target / "workflow.py").read_text(), "workflow.py", "exec")


def test_single_point_is_not_relaxed(tmp_path):
    source = tmp_path / "selected.vasp"
    source.write_text("selected")
    received = {}
    def generator(directory, structure, **kwargs):
        received.update(kwargs)
        directory.mkdir()
        (directory / "workflow.py").write_text("pass")
        (directory / "workflow.json").write_text("{}")
    result = prepare_pycode_relax({"stage": "dft_single_point", "structure_path": str(source),
        "work_directory": str(tmp_path / "task")}, manager=SimpleNamespace(data={}), generator=generator)
    assert received["calculation"] == "static"
    assert received["incar_settings"]["static"]["NSW"] == 0
    assert received["incar_settings"]["static"]["IBRION"] == -1
    assert received["incar_settings"]["static"]["ALGO"] == "Normal"
    import json
    settings = json.loads((tmp_path / "task" / "workflow.json").read_text())
    assert settings["run_vasp_kwargs"]["static"] == {
        "max_errors": 2, "custodian_kwargs": {"max_errors_per_job": 2}}
    assert result["backend"] == "pycode_atomate2_static"


def test_legacy_atomate_incar_policy(tmp_path):
    from phase_agent.science.dft.create_atomate_workflow import generate_dft_workflow_with_atomate
    from pymatgen.io.vasp.inputs import Incar
    def writer(workflow, directory):
        Incar({"ENCUT": 520, "ALGO": "Fast"}).write_file(directory / "INCAR")
        return [str(directory / "INCAR")]
    result = generate_dft_workflow_with_atomate(None, calculation_type="singlepoint",
        work_directory=tmp_path, workflow_factory=lambda *args, **kwargs: {}, input_writer=writer)
    assert result["status"] == "pending"
    incar = Incar.from_file(tmp_path / "INCAR")
    assert incar["ALGO"] == "Normal"
    assert incar["AMIX_MAG"] == 0.8
    assert incar["ENCUT"] == 520


def test_real_pycode_generator_supports_static(tmp_path):
    import json
    from pymatgen.core import Lattice, Structure
    from mat_core.vasp.inputs.generation import generate_atomate_input
    source = tmp_path / "test.vasp"
    Structure(Lattice.cubic(4), ["Na", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]).to(filename=source, fmt="poscar")
    directory = tmp_path / "static"
    generate_atomate_input(directory, source, calculation="static",
                          incar_settings={"static": {"NSW": 0, "ALGO": "Normal"}})
    assert json.loads((directory / "workflow.json").read_text())["calculation"] == "static"
    script = (directory / "workflow.py").read_text()
    compile(script, "workflow.py", "exec")
    assert ('from atomate_runner import main' in script
            or 'from mat_core.vasp.workflows.atomate_runner import main' in script
            or 'from Process_Vasp.workflows.atomate_runner import main' in script)
    runner_path = directory / "atomate_runner.py"
    if not runner_path.is_file():
        import inspect
        from pathlib import Path
        from mat_core.vasp.workflows import atomate_runner
        runner_path = Path(inspect.getfile(atomate_runner))
    runner = runner_path.read_text(encoding="utf-8")
    assert '"static": ["static"]' in runner
    compile(runner, "atomate_runner.py", "exec")


def test_static_explicit_nelm_overrides_default():
    from phase_agent.science.dft.incar_policy import layered_oxide_incar

    assert layered_oxide_incar({"NELM": 150}, static=True)["NELM"] == 150
    assert layered_oxide_incar({}, static=True)["NELM"] == 200


def test_relax_nelm_default_and_explicit_override():
    from phase_agent.science.dft.incar_policy import layered_oxide_incar

    assert layered_oxide_incar({}, static=False)["NELM"] == 200
    assert layered_oxide_incar({"NELM": 180}, static=False)["NELM"] == 180
    assert layered_oxide_incar({"NELM": 180}, static=True)["NELM"] == 180


@pytest.mark.parametrize("repeat", [1, 3])
@pytest.mark.parametrize("stage", ["relax", "static"])
def test_sampling_inputs_use_mp_mesh_density_and_scaled_ediff(tmp_path, repeat, stage):
    import json

    from pymatgen.core import Lattice, Structure
    from pymatgen.io.vasp.sets import MPRelaxSet, MPStaticSet
    from phase_agent.science.dft.incar_policy import mp_sampling_parameters

    source = tmp_path / "selected.vasp"
    structure = Structure(Lattice.cubic(4), ["Na", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    structure.make_supercell([repeat, 1, 1])
    structure.to(filename=source, fmt="poscar")
    target = tmp_path / "task"
    input_set = MPStaticSet(structure) if stage == "static" else MPRelaxSet(structure)
    prepare_pycode_relax(
        {
            "stage": "dft_single_point" if stage == "static" else "dft_relax",
            "structure_path": str(source),
            "work_directory": str(target),
            "parameters": mp_sampling_parameters({}),
        },
        manager=SimpleNamespace(data={}),
    )
    config = json.loads((target / "workflow.json").read_text(encoding="utf-8"))
    settings = config["incar_settings"][stage]
    assert settings["EDIFF"] == pytest.approx(input_set.incar["EDIFF"])
    density = input_set.reciprocal_density if stage == "static" else 64
    assert config["kpoints_settings"][stage] == {"reciprocal_density": density}
    assert "EDIFF_PER_ATOM" not in settings
