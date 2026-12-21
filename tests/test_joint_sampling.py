import csv
import json
import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from pymatgen.io.ase import AseAtomsAdaptor

from phase_agent.science.qbc.remote_dft_sampling import (
    INITIAL_DIRECT_POLICY, run_remote_dft_sampling, verify_remote_dft_sampling,
)
from phase_agent.science.training.joint_sampling import cached_features, history_inputs
from phase_agent.science.training.prepare_pt_replay import joint_pool, sha256, split_geometry_id


def atoms(i):
    return Atoms("NaMnO2", positions=[[0,0,0],[2,2,2],[1,2,0],[2,0,1]],
                 cell=[5 + i / 100, 5, 5], pbc=True)


def test_joint_direct_and_handoff(tmp_path):
    old, gs, hold = atoms(0), atoms(1), atoms(2)
    path = tmp_path / "gs.vasp"
    write(path, gs, format="vasp")
    spec = history_inputs(dict(fingerprint="frozen", train=[dict(id="h", structure=old)],
                               valid=[dict(geometry_id=split_geometry_id(hold))], test=[]))
    state = dict(tasks=[dict(stage="relax_and_feature", status="completed",
                             task_id="r", result_path="result.json")],
                 phase_diagrams={"mlip": dict(entries=[dict(is_stable=True, structure_id="g",
                    structure_path=str(path), structure_sha256=sha256(path))])})
    frames = [{"structure": AseAtomsAdaptor.get_structure(atoms(i)).as_dict()} for i in range(60)]
    (tmp_path / "initial_relax_traj.json").write_text(json.dumps(frames))
    fixed = {"sha256": "test", "head": "test"}
    manifest = dict(joint_sampling=spec, config={"direct": {"fixed_features": fixed}},
                    dft_sampling_policy=INITIAL_DIRECT_POLICY)

    def extract(batch, model_path):
        return [[a.cell[0,0], np.sin(30*a.cell[0,0])] for a in batch]

    result = run_remote_dft_sampling(tmp_path, state, manifest, target=4, feature_extractor=extract)
    assert result["gs_count"] == 1 and result["direct_count"] == 3
    assert result["candidate_pool_count"] == 58
    info = result["joint_selection"]
    assert info["pt_target"] == 20 and info["valid_count"] == 2
    assert info["roles"]["new_ft"] == 3
    assert "history" not in info["roles"] and "train" not in spec
    assert len(list(csv.DictReader((tmp_path / "joint_selection.csv").open()))) == 59
    assert (tmp_path / "joint_selection.png").stat().st_size > 1000
    verify_remote_dft_sampling(tmp_path, state, snapshot=state["phase_diagrams"]["mlip"])
    from ase.io import read
    ft = [read(tmp_path / r["structure_path"]) for r in result["selected"]]
    policy = dict(joint_selection=info, fixed_features=fixed, method="direct", pt_target=20)
    pool = joint_pool(policy, ft, [hold])
    assert len(pool) == 22
    with pytest.raises(ValueError, match="reselect"):
        joint_pool(policy, ft[:-1], [hold])
    with pytest.raises(ValueError, match="overlapping"):
        joint_pool(policy, ft, [next(iter(pool.values()))])


def test_cache_bound_to_geometry_and_feature_version(tmp_path):
    class Encoder:
        version = "mh"
        calls = 0
        def describe(self, a):
            self.calls += 1
            return {"global": np.array([a.cell[0, 0]])}
    encoder = Encoder()
    path = tmp_path / "all.npz"
    for _ in range(2):
        cached_features(path, encoder, [atoms(1)])
    assert encoder.calls == 1
    with pytest.raises(ValueError):
        cached_features(path, encoder, [atoms(2)])
    encoder.version = "other"
    with pytest.raises(ValueError):
        cached_features(path, encoder, [atoms(1)])

def test_only_approved_training_slot_can_be_replaced():
    from phase_agent.science.training.multihead_replay import bind_replacements
    info = dict(selection_order="trajectory_first", history="pool",
                ft_ids=["gs", "query"], trajectory_ft={"a": "query"})
    row = dict(sampling_bundle_id="b", candidate_id="a", geometry_id="query",
               pool_version="pool", history_geometry_id="history")
    state = {"history_dft_replacements": [row]}
    result = bind_replacements(info, {"bundle_id": "b"}, state)
    assert result["ft_ids"] == ["gs", "history"]
    assert info["ft_ids"] == ["gs", "query"]
    row["candidate_id"] = "protected"
    with pytest.raises(ValueError):
        bind_replacements(info, {"bundle_id": "b"}, state)

def test_reuse_prior_matrix_by_identity(tmp_path):
    from types import SimpleNamespace
    encoder = SimpleNamespace(version="v1", describe=lambda a: {"global": [a.cell[0,0]]})
    path = tmp_path / "old.npz"
    old = cached_features(path, encoder, [atoms(i) for i in range(5)])
    actual = cached_features(None, encoder, [atoms(4), atoms(1)], previous=path)
    np.testing.assert_array_equal(actual, old[[4, 1]])
    with pytest.raises(ValueError, match="Incomplete"):
        cached_features(None, encoder, [atoms(7)], previous=path)
