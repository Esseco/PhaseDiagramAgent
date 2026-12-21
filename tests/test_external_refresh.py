import json
from zipfile import ZipFile
import pytest
from pymatgen.core import Structure, Lattice
from pymatgen.io.vasp import Poscar
from phase_agent.runtime.codex.external_refresh import (
    force_evidence, import_refresh, PhaseDataManager, digest, checksum,
)
from phase_agent.tools.remote.transfer_bundle import create_bundle


def test_force_replay_requires_same_geometry_and_decision():
    row = dict(structure_sha256="h", initial_fmax=0.15, atom_count=1,
               initial_energy_eV=-3, status="converged")
    sample = dict(input_sha256="h", forces_unit="eV/angstrom",
                  forces=[[0, 0, .15]], fmax=.15, energy=-3)
    import numpy as np
    vec = np.array([[.09, .12, 0]], dtype=np.float32)
    replay = sample | dict(forces=vec.tolist(), fmax=float(np.linalg.norm(vec, axis=1).max()))
    assert force_evidence(row, replay, "m", .01)["relaxed"]
    with pytest.raises(ValueError):
        force_evidence(row, replay | dict(fmax=replay["fmax"] + 1e-8), "m", .01)
    assert force_evidence(row, sample, "m", .01)["relaxed"]
    with pytest.raises(ValueError):
        force_evidence(row, sample, "m", .02)
    for change in [dict(input_sha256="x"), dict(energy=-2), dict(forces=[[0,0,float("nan")]]),
                   dict(forces=[]), dict(fmax=.4)]:
        with pytest.raises(ValueError):
            force_evidence(row, sample | change, "m", .01)


def test_external_force_join(tmp_path, monkeypatch):
    monkeypatch.setattr("phase_agent.science.structures.identify_layered_phase_fast."
                        "identify_layered_phase_fast", lambda _: {"phase": "O3"})
    m = PhaseDataManager(dict(P=["O1","O3"], H={}, TM_ratio={"Mn":1}))
    directory = tmp_path / ".phase"
    directory.mkdir()
    path = directory / "state.json"
    entries, records, results, frames = [], [], [], {}
    parent = tmp_path / "source.zip"
    with ZipFile(parent, "w") as z:
        csv = "id,source,task,sha\n"
        for n in range(4):
            k = "k" + str(n)
            species = ["Mn", "O", "O"] + (["Na"] if n else [])
            phase = "O3" if n else "O1"
            m.data["branches"][k] = dict(P=phase, structure_ids=[])
            size = len(species)
            atoms = Structure(Lattice.cubic(5+n), species, [[i/size]*3 for i in range(size)])
            raw = str(Poscar(atoms)).encode()
            h = digest(raw)
            csv += f"{k},MC,t,{h}\n"
            z.writestr("parent/"+k+".vasp",raw)
            s = Poscar.from_str(raw.decode()).structure
            comp = s.composition.as_dict()
            entries.append(dict(structure_id=k, branch_id=k, phase=phase, source_version="old",
                                composition=comp, structure=s.as_dict(), ehull=0 if not n else .002))
            records.append(dict(entries[-1], model_version="old", record_id=k, energy=-5,
                                source_structure_id="original-" + k, source_task_id="t",
                                energy_method="mlip", status="completed", energy_unit="eV"))
            status = ["converged","single","converged","unconverged"][n]
            force = .15 if n>=2 else .02
            results.append(dict(id=k, model_sha256="m", head="target_head", structure_sha256=h,
                                atom_count=size, composition=comp, energy_eV=-6, final_sha=h,
                                operation="predict" if n else "relax", status=status, delta=.1,
                                initial_fmax=force, initial_energy_eV=-6, final_fmax=.04))
            if status=="converged":
                z.writestr("refresh/"+k+".vasp",raw)
            if n in (1,2):
                frames[k] = dict(input_sha256=h, forces=[[force,0,0]]*size, energy=-6,
                                 forces_unit="eV/angstrom", fmax=force)
        z.writestr("parent/merged.csv",csv)
        z.writestr("refresh/results.json",json.dumps(results))
    (directory/"ledger.json").write_text(json.dumps(m.data))
    state = dict(active_model_version="new", confirmed_config_version="cfg", tasks=[],
                 active_model=dict(version="new", model_sha256="m", mace_head="target_head",
                                   mace_default_dtype="float32", collapse_monitor={"hull_refresh_threshold":100}),
                 upload_layout=dict(model_rounds={"old":1,"new":2}), analysis_output_directory=str(tmp_path),
                 phase_records=records, phase_diagrams={}, phase_diagrams_by_model={},
                 model_refresh=dict(status="approval_required", old_model_version="old", new_model_version="new",
                                    old_diagram=dict(model_version="old",entries=entries)))
    path.write_text(json.dumps(state))
    scope = tmp_path/"scope.json"
    scope.write_text(json.dumps(dict(archive_sha256=checksum(parent), model_sha256="m",
                                    frames={k:dict(sha=v["input_sha256"]) for k,v in frames.items()})))
    file = tmp_path/"forces.json"
    file.write_text(json.dumps(dict(job="job", scope_sha256=checksum(scope), model_sha256="m", frames=frames)))
    archive = tmp_path/"forces.zip"
    create_bundle(tmp_path,[file],archive,kind="results",binding=dict(scope_sha256=checksum(scope)))
    prior = dict(candidate="new", archive=str(parent), archive_sha256=checksum(parent),
                 refresh=dict(excluded=["k3"]))
    def run(apply):
        return import_refresh(path,json.loads(path.read_bytes()),checksum(path),prior,
                              scope_path=scope,force_archive=archive,force_sha256=checksum(archive),
                              job_id="job",apply=apply)
    before = path.read_bytes()
    corrupted = json.loads(before)
    corrupted["phase_records"][0]["source_task_id"] = "foreign-task"
    path.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="parent_identity"):
        run(False)
    corrupted["phase_records"].append(corrupted["phase_records"][0])
    path.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="parent_scope"):
        run(False)
    path.write_bytes(before)
    assert run(False)["preview_only"]
    assert path.read_bytes() == before
    result = run(True)
    assert result["coverage"]["refreshed"]==3
    assert result["coverage"]["partial"]
    snapshots = (path.read_bytes(), (directory / "ledger.json").read_bytes())
    assert run(True) == result
    assert snapshots == (path.read_bytes(), (directory / "ledger.json").read_bytes())



def test_external_refresh_pack_view_is_scoped_and_read_only():
    from phase_agent.tools.relax_mc_batch.plan import _external_refresh_view, _latest_diagram_history
    from phase_agent.analysis.phase.mc_snapshot import is_current_model_only_hull

    coverage = {"partial": True}
    receipt = dict(version="v", entries=1, coverage=coverage)
    state = dict(model_refresh=dict(status="completed", new_model_version="m",
                 refresh_hull_version="v", external_receipt=receipt))
    diagram = dict(status="completed", model_version="m", version="v",
                   entries=[dict(source_version="m")], refresh_coverage=coverage)
    view, hull = _external_refresh_view(state, diagram, "m")
    assert is_current_model_only_hull(view, hull, "m")
    assert "energy_policy" not in diagram and "hull_source_policy" not in state["model_refresh"]
    for change in [dict(version="other"), dict(entries=[]), dict(mixed_model_versions=True),
                   dict(entries=[dict(source_version="old")]), dict(refresh_coverage={})]:
        with pytest.raises(ValueError, match="latest_hull_not_ready"):
            _latest_diagram_history(*_external_refresh_view(state, diagram | change, "m"), "m")
