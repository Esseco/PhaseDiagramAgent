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


def test_native_prediction_precision():
    import numpy as np
    from phase_agent.analysis.convergence.independent_evidence import _same_prediction

    a = np.float32(-600)
    b = np.nextafter(a, np.float32(0))
    assert _same_prediction(float(b) / 90, float(a), 90, True)
    assert not _same_prediction(float(b) / 90, float(a), 90, False)
    assert not _same_prediction(float(np.nextafter(b, np.float32(0))) / 90, float(a), 90, True)


@pytest.fixture
def external_case(case):
    from zipfile import ZipFile

    state, root, report, _, plan = case

    def save(name, obj):
        path = root / name
        path.write_text(json.dumps(obj))
        return str(path), hashlib.sha256(path.read_bytes()).hexdigest()

    h = state["phase_diagrams_by_model"]["v"]
    h.update(
        energy_basis_id="basis",
        parent_version="p",
        archive_csv_path=str(root / "phase_diagram_mlip_h.csv"),
    )
    h["entries"][0].update(record_id="a", original_energy=-10.0)
    other = root / "other.vasp"
    other.write_text("MnO2\n1\n3 0 0\n0 3 0\n0 0 9\nMn O\n1 2\nDirect\n0 0 .5\n0 0 .25\n0 0 .75\n")
    key = hashlib.sha256(other.read_bytes()).hexdigest()
    h["entries"].append(
        dict(
            h["entries"][0],
            structure_path=str(other),
            structure_sha256=key,
            structure_id="t",
            record_id="b",
            composition={"Mn": 1, "O": 2},
        )
    )
    row = report["rows"][0]
    report["rows"].append(
        dict(
            row,
            sha256=key,
            forces=row["forces"][1:],
            mlip_forces=row["mlip_forces"][1:],
            moments=row["moments"][1:],
        )
    )
    plan["labels"][key] = dict(next(iter(plan["labels"].values())))
    plan["sources"][key] = "release"
    save("phase_diagram_mlip_h.json", h)
    save("phase_diagram_mlip_p.json", dict(h, version="p"))
    state["relax_mc_batches"]["batch"].update(
        formal_recovery_status="accepted",
        result_summary=dict(
            bundle_id="batch", model_version="v", failed_task_ids=[], completed_mc_waves=[0]
        ),
    )
    state["active_model"].update(mace_default_dtype="float32", training_provenance_complete=False)
    archive = root / "split.zip"
    splits = dict(train=1, valid=1, test=1)
    inputs = {}
    with ZipFile(archive, "w") as z:
        z.writestr(
            "receipt.json",
            json.dumps(
                dict(
                    head="main",
                    job="1",
                    dtype="float32",
                    main_seed=1,
                    members=[dict(seed=1, sha256="m" * 64)],
                    split={k: [k] for k in splits},
                )
            ),
        )
        for i, k in enumerate(splits):
            raw = f'1\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3\nNa 0 0 {i}\n'
            z.writestr("ft_" + k + ".xyz", raw)
            inputs["ft_" + k] = hashlib.sha256(raw.encode()).hexdigest()
    plan["inputs"] = report["inputs"] = inputs
    intake = dict(
        candidate="v",
        scope=dict(model_sha256="m" * 64),
        archive=str(archive),
        job="1",
        splits=splits,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        split_sha256=inputs,
    )
    state["candidate_models"] = {"v": dict(heldout_intake=intake)}
    state["tasks"] = [
        dict(
            task_id=k,
            structure_id=k,
            status="completed",
            model_version="v",
            outputs=dict(phase_identification=dict(status="unknown")),
        )
        for k in ("s", "t", "bad")
    ]
    state["model_refresh"] = dict(
        status="completed",
        new_model_version="v",
        handoff_status="complete",
        outside_boundary_count=0,
        discarded_task_ids=["bad"],
        deferred=1,
        partial=True,
        refreshed=2,
        task_ids=["s", "t", "bad"],
    )
    rules = dict(
        stable_feedback_cycles=1,
        stable_model_update_epochs=1,
        minimum_recent_dft_checks=1,
        minimum_ground_state_dft_fraction=1.0,
        gs_only_convergence_mode=False,
        hull_change_tolerance=0.001,
        final_energy_mae_tolerance=0.005,
        final_force_rmse_tolerance=0.1,
        ground_state_energy_mae_tolerance=0.003,
        ground_state_force_rmse_tolerance=0.05,
    )
    state["confirmed_config"]["convergence"] = dict(rules, final_force_rmse_tolerance=0.05)
    state["confirmed_config_version"] = "c"
    config, _ = save("rules.json", dict(config=dict(convergence=rules)))
    path = root / ".phase" / "state.json"
    path.parent.mkdir()
    path.write_text(json.dumps(state))
    control = SimpleNamespace(state_path=path, chat_handler=SimpleNamespace(lock=Lock()))
    ep, eh = save("report.json", report)
    pp, ph = save("plan.json", plan)
    register(
        control, evidence_path=ep, evidence_sha256=eh, plan_path=pp, plan_sha256=ph, commit=True
    )
    return control, dict(bundle_id="batch", rules_path=config, excluded_task_ids=["bad"])


def test_scoped_acceptance(external_case):
    from phase_agent.runtime.codex.external_convergence import review_convergence

    control, args = external_case
    raw = control.state_path.read_bytes()
    preview = review_convergence(control, **args)
    assert preview["criteria_satisfied"] and not preview["converged"]
    with pytest.raises(ValueError, match="stale"):
        review_convergence(control, **args, accept_digest="a" * 64)
    assert raw == control.state_path.read_bytes()
    result = review_convergence(control, **args, accept_digest=preview["preview_digest"])
    assert result["status"] == "finished"
    saved = json.loads(control.state_path.read_bytes())
    assert saved["user_accepted_convergence"] and saved["model_refresh"]["partial"]
    assert saved["active_model"]["training_provenance_complete"] is False


@pytest.mark.parametrize(
    "bad",
    ["excluded", "pending", "digest", "hull", "failed", "limit", "parent", "tolerance", "flags"],
)
def test_fail_closed(external_case, bad):
    from phase_agent.runtime.codex.external_convergence import review_convergence

    control, args = external_case
    s = json.loads(control.state_path.read_bytes())
    from pathlib import Path

    if bad in ("parent", "flags"):
        p = control.state_path.parent.parent / "phase_diagram_mlip_p.json"
        parent = json.loads(p.read_bytes())
        parent["entries"][0].update(
            {"normalized_total_energy": -12} if bad == "parent" else {"is_stable": False}
        )
        p.write_text(json.dumps(parent))
    if bad == "tolerance":
        p = Path(args["rules_path"])
        rules = json.loads(p.read_bytes())
        rules["config"]["convergence"]["hull_change_tolerance"] = 1
        p.write_text(json.dumps(rules))
    if bad == "excluded":
        args["excluded_task_ids"] = []
    if bad == "pending":
        s["tasks"][0]["status"] = "pending"
    if bad == "digest":
        s["candidate_models"]["v"]["heldout_intake"]["archive_sha256"] = "a" * 64
    if bad == "hull":
        s["phase_diagrams_by_model"]["v"]["entries"][0]["phase"] = "O1"
    if bad == "failed":
        s["relax_mc_batches"]["batch"]["result_summary"]["failed_task_ids"] = ["task"]
    if bad == "limit":
        s["confirmed_config"]["convergence"]["final_energy_mae_tolerance"] = 0.001
    control.state_path.write_text(json.dumps(s))
    with pytest.raises(ValueError):
        review_convergence(control, **args)


def test_training_frame_cannot_count_as_fresh(external_case, monkeypatch):
    from phase_agent.runtime.codex import external_convergence as module

    control, args = external_case
    monkeypatch.setattr(module, "_matches", lambda *_: True)
    with pytest.raises(ValueError, match="split_overlap"):
        module.review_convergence(control, **args)


def test_external_consent_does_not_extend_to_new_round():
    from phase_agent.analysis.convergence.check_global_convergence import check_global_convergence

    state = dict(
        user_accepted_convergence=True,
        external_convergence_acceptance="a" * 64,
        model_update_epochs=[
            dict(model_version="next", hull_change=0, ground_state_unchanged=True)
        ],
        final_frame_dft_errors=[dict(error_ev_per_atom=0.001)],
    )
    rules = dict(
        stable_model_update_epochs=1,
        minimum_recent_dft_checks=1,
        hull_change_tolerance=0.001,
        final_energy_mae_tolerance=0.005,
    )
    assert check_global_convergence(state, rules=rules)["status"] == "numerical_criteria_satisfied"
