import hashlib
import json
from types import SimpleNamespace
from threading import Lock

import pytest

from phase_agent.runtime.codex.external_single_points import review, register


@pytest.fixture
def case(tmp_path):
    file = tmp_path / "frame.vasp"
    file.write_text(
        "NaMnO2\n1\n3 0 0\n0 3 0\n0 0 9\nNa Mn O\n1 1 2\nDirect\n0 0 0\n0 0 .5\n0 0 .25\n0 0 .75\n"
    )
    key = hashlib.sha256(file.read_bytes()).hexdigest()
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps(dict(bundle_id="batch", model_version="v", selected=[])))
    entry = dict(
        structure_path=str(file),
        structure_sha256=key,
        source_version="v",
        structure_id="s",
        is_stable=True,
        phase="O3",
        composition=dict(Na=1, Mn=1, O=2),
        normalized_total_energy=-10.0,
    )
    snapshot = dict(version="h", status="completed", model_version="v", entries=[entry])
    batch = dict(
        status="completed",
        import_checksum="b" * 64,
        model_version="v",
        remote_dft_sampling=dict(status="accepted", result_path=str(pool)),
    )
    state = dict(
        active_model_version="v",
        active_model=dict(version="v", sha256="m" * 64, mace_head="main"),
        phase_diagrams_by_model={"v": snapshot},
        relax_mc_batches={"batch": batch},
        confirmed_config={},
    )
    plan = dict(
        inputs={"ft": "f" * 64}, script_sha256="a" * 64, job="123", sources={key: "release"}
    )
    item = dict(
        sha256=key,
        source="release",
        origin="release/1",
        label_sha256="d" * 64,
        energy=-10.004,
        mlip_energy=-10.0,
        forces=[[0.01, 0, 0]] * 4,
        mlip_forces=[[0, 0, 0]] * 4,
        moments=[0, 3.5, 0, 0],
    )
    report = dict(
        schema="external-sp-v1",
        bundle_id="batch",
        return_sha256="b" * 64,
        model_sha256="m" * 64,
        head="main",
        model_version="v",
        hull_version="h",
        job="123",
        inputs=plan["inputs"],
        script_sha256="a" * 64,
        energy_unit="eV",
        forces_unit="eV/angstrom",
        rows=[item],
    )
    plan["labels"] = {key: dict(origin="release/1", label_sha256="d" * 64, converged=True)}
    return state, tmp_path, report, "e" * 64, plan


def test_review_only(case):
    result = review(*case)
    assert result["ground_state"]["fraction"] == 1
    assert result["metrics"]["energy_per_atom"]["mae"] == pytest.approx(0.001)
    assert "external_single_point_receipts" not in case[0]


@pytest.mark.parametrize(
    "key", ["model_sha256", "head", "hull_version", "script_sha256", "job", "return_sha256"]
)
def test_stale(case, key):
    case[2][key] = "different"
    with pytest.raises(ValueError):
        review(*case)


@pytest.mark.parametrize(
    "key,value",
    [
        ("forces", [[0, 0, 0]]),
        ("mlip_energy", float("nan")),
        ("moments", [0, 1.0, 0, 0]),
        ("source", "train"),
        ("converged", False),
        ("origin", "release/2"),
        ("label_sha256", "c" * 64),
        ("sha256", "a" * 64),
    ],
)
def test_bad_row(case, key, value):
    case[2]["rows"][0][key] = value
    with pytest.raises(ValueError):
        review(*case)


def test_register_once(case):
    state, root, report, _, plan = case
    path = root / ".phase" / "state.json"
    path.parent.mkdir()
    path.write_text(json.dumps(state))
    control = SimpleNamespace(state_path=path, chat_handler=SimpleNamespace(lock=Lock()))
    args = {}
    for name, payload in [("plan", plan), ("evidence", report)]:
        p = root / (name + ".json")
        p.write_text(json.dumps(payload))
        args[name + "_path"] = str(p)
        args[name + "_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    assert register(control, **args)["status"] == "preview"
    assert json.loads(path.read_bytes()) == state
    assert register(control, **args, commit=True)["status"] == "registered"
    saved = json.loads(path.read_bytes())
    assert saved["external_single_point_receipts"]["batch"]["count"] == 1
    assert "tasks" not in saved and "user_accepted_convergence" not in saved
    assert register(control, **args, commit=True)["status"] == "already_registered"

    with pytest.raises(ValueError, match="checksum"):
        register(control, **{**args, "plan_sha256": "a" * 64}, commit=True)
    assert saved == json.loads(path.read_bytes())


def test_mixed_hull(case):
    case[0]["phase_diagrams_by_model"]["v"]["entries"][0]["source_version"] = "previous"
    with pytest.raises(ValueError, match="hull"):
        review(*case)


def test_reference_excluded_from_overall(case):
    state, root, report, _, plan = case
    entries = state["phase_diagrams_by_model"]["v"]["entries"]
    train = root / "train.vasp"
    train.write_bytes((root / "frame.vasp").read_bytes().replace(b"0 0 .25", b"0 0 .26"))
    key = hashlib.sha256(train.read_bytes()).hexdigest()
    entries.append(
        dict(entries[0], structure_path=str(train), structure_sha256=key, structure_id="train")
    )
    report["rows"].append(
        dict(
            report["rows"][0],
            source="train",
            origin="train/2",
            label_sha256="c" * 64,
            sha256=key,
            energy=-10.02,
        )
    )
    plan["labels"][key] = dict(origin="train/2", label_sha256="c" * 64, converged=True)
    plan["sources"][key] = "train"
    result = review(*case)
    assert result["references"] == result["count"] == 1
    assert result["metrics"]["energy_per_atom"]["mae"] == pytest.approx(0.001)
    assert result["ground_state"]["validated"] == 2
    train.write_bytes((root / "frame.vasp").read_bytes().replace(b"NaMnO2", b"duplicate"))
    new = hashlib.sha256(train.read_bytes()).hexdigest()
    entries[-1]["structure_sha256"] = report["rows"][-1]["sha256"] = new
    plan["labels"][new] = plan["labels"].pop(key)
    plan["sources"][new] = plan["sources"].pop(key)
    with pytest.raises(ValueError, match="duplicate_geometry"):
        review(*case)


def test_reject_unconverged_label(case):
    next(iter(case[4]["labels"].values()))["converged"] = False
    with pytest.raises(ValueError, match="label_source"):
        review(*case)


def test_outside_sampling_path(case):
    with pytest.raises(ValueError, match="sampling_path"):
        review(case[0], case[1] / "other", *case[2:])


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows extended paths")
def test_mixed_windows_namespaces(case):
    state, root, *_ = case
    sampling = state["relax_mc_batches"]["batch"]["remote_dft_sampling"]
    entry = state["phase_diagrams_by_model"]["v"]["entries"][0]
    prefix = "\\\\?\\"
    sampling["result_path"] = prefix + sampling["result_path"]
    entry["structure_path"] = prefix + entry["structure_path"]
    assert review(*case)["ground_state"]["fraction"] == 1
    other = root / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="sampling_path"):
        review(state, other, *case[2:])
