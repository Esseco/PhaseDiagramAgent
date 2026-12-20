import pytest
from pathlib import Path
from tempfile import TemporaryDirectory

from ase import Atoms
from ase.io import write
from phase_agent.science.mlip import mace_worker


@pytest.mark.parametrize("limit", [500.0, 1000.0])
def test_mh1_mc_uses_mace_monitor(monkeypatch, limit):
    monkeypatch.setattr(mace_worker, "_mace_monitor_factory", lambda path, **kw: kw["threshold"])
    assert mace_worker._threshold_monitor_factory(limit) == limit


def test_refresh_rejects_legacy_initial_only_threshold(tmp_path):
    limit = 50.0
    with pytest.raises(ValueError, match="model_refresh_feature_threshold"):
        mace_worker.run_mace_worker({
            "operation": "relax",
            "output_directory": str(tmp_path),
            "model_path": "mace-mh-1.model",
            "parameters": {"model_refresh_operation": True, "feature_difference_threshold": limit},
        })


@pytest.mark.parametrize("save_relax_traj", [False, True])
def test_standalone_worker_installs_monitor_and_preserves_evidence(monkeypatch, save_relax_traj):
    from mlip_kit.md.relax import mace_relax as module

    with TemporaryDirectory() as folder:
        root = Path(folder)
        source = root / "input.vasp"
        atoms = Atoms(
            "NaCoO2",
            positions=[[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0]],
            cell=[5, 5, 5],
            pbc=True,
        )
        write(source, atoms, format="vasp")
        captured_steps = []
        seen_thresholds = []

        class Monitor:
            def __init__(self):
                self.failures = []

            def __call__(self, frame):
                captured_steps.append(frame.positions[0, 0])

            def check_final(self, frame):
                self.failures.append({"score": 2.0})
                return 2.0

        sentinel = Monitor()

        def fake_mace_factory(model_path, **kwargs):
            seen_thresholds.append(kwargs["threshold"])
            return lambda initial: sentinel

        monkeypatch.setattr(mace_worker, "_mace_monitor_factory", fake_mace_factory)

        def fake_relax(structure, model_path, **kwargs):
            callback = kwargs["step_callback"]
            if not save_relax_traj:
                assert callback is sentinel
            callback(atoms)
            updated = atoms.copy()
            updated.positions[0, 0] = 0.1
            callback(updated)
            write(kwargs["output_path"], atoms, format="vasp")
            return {
                "optimizer_converged": False,
                "extrapolation_monitor": {
                    "final_feature_difference": callback.check_final(atoms),
                    "extrapolation_failure": bool(callback.failures),
                    "failures": list(callback.failures),
                },
            }

        monkeypatch.setattr(module, "relax_structure_mace", fake_relax)
        result = mace_worker.run_mace_worker(
            {
                "operation": "relax",
                "structure_path": str(source),
                "output_directory": str(root),
                "model_path": "/fake",
                "model_version": "m",
                "parameters": {"save_relax_traj": save_relax_traj},
            }
        )
        assert captured_steps == [0.0, 0.1]
        saved = mace_worker._read_json(root / "initial_relax_traj.json")
        if save_relax_traj:
            assert [frame["structure"]["sites"][0]["xyz"][0] for frame in saved] == pytest.approx([0.0, 0.1])
        else:
            assert saved is None
        assert result["extrapolation_monitor"]["extrapolation_failure"] is True
        assert result["optimizer_converged"] is False and Path(result["structure_path"]).is_file()


def test_mc_initial_failure_preserves_failed_frame(monkeypatch):
    import mlip_kit.layered_mc
    from mlip_kit.layered_mc.engine import InitialExtrapolationFailure

    with TemporaryDirectory() as folder:
        root = Path(folder)
        frame = root / "extrapolation_000000.vasp"
        frame.write_text("frame", encoding="utf8")
        evidence = {
            "structure_path": str(frame),
            "structure_checksum": "checksum",
            "extrapolation_monitor": {"extrapolation_failure": True},
        }

        class Runner:
            MC_ENERGY_BASIS = "main_model"

            def __init__(self, **kwargs):
                assert kwargs["relaxation_monitor_factory"] is not None

            def run(self, **kwargs):
                raise InitialExtrapolationFailure(evidence)

        monkeypatch.setattr(mlip_kit.layered_mc, "LayeredOxide_MCOrderingClass", Runner)
        monkeypatch.setattr(mace_worker, "_extrapolation_monitor_factory", lambda: object())
        result = mace_worker.run_mace_worker(
            {
                "operation": "mc",
                "structure_path": "input.vasp",
                "output_directory": str(root),
                "model_path": "/fake",
                "model_version": "m",
                "parameters": {},
            }
        )
        assert result["status"] == "failed" and result["extrapolation_failures"] == [evidence]
        assert result["structure_path"] == str(frame)


@pytest.mark.parametrize("threshold", [20.0, 30.0, 500.0, 1000.0])
def test_mace_refresh_and_initial_thresholds(monkeypatch, threshold):
    from mlip_kit.md.relax import mace_relax as module
    from phase_agent.configuration.defaults.default_layered_search_config import (
        default_layered_search_config,
    )
    from phase_agent.evidence.dft_extrapolation import candidate_extrapolation
    from phase_agent.tools.remote.integrity import file_checksum

    cfg = default_layered_search_config()
    assert cfg["mlip"]["collapse_monitor"] == {
        "backend": "mace_element_mean_l1_l2",
        "feature_difference_threshold": 1000.0,
    }

    with TemporaryDirectory() as folder:
        root = Path(folder)
        source = root / "input.vasp"
        atoms = Atoms(
            "NaCoO2",
            positions=[[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0]],
            cell=[5, 5, 5],
            pbc=True,
        )
        write(source, atoms, format="vasp")
        seen = []

        def fake_mace_factory(model_path, **kwargs):
            seen.append(kwargs["threshold"])
            return lambda initial: object()

        monkeypatch.setattr(mace_worker, "_mace_monitor_factory", fake_mace_factory)

        def fake_relax(structure, model_path, **kwargs):
            write(kwargs["output_path"], atoms, format="vasp")
            return {
                "optimizer_converged": False,
                "extrapolation_monitor": {
                    "extrapolation_failure": False,
                    "failures": [],
                    "final_feature_difference": 15.0,
                },
            }

        monkeypatch.setattr(module, "relax_structure_mace", fake_relax)
        res_refresh = mace_worker.run_mace_worker(
            {
                "operation": "relax",
                "structure_path": str(source),
                "output_directory": str(root / "refresh"),
                "model_path": "/fake.model",
                "model_version": "m",
                "parameters": {
                    "model_refresh_operation": True,
                    "feature_difference_threshold": threshold,
                },
            }
        )
        assert res_refresh["extrapolation_monitor"]["feature_difference_threshold"] == threshold
        res_init = mace_worker.run_mace_worker(
            {
                "operation": "relax",
                "structure_path": str(source),
                "output_directory": str(root / "init"),
                "model_path": "/fake.model",
                "model_version": "m",
                "parameters": {"feature_difference_threshold": 50.0},
            }
        )
        assert res_init["extrapolation_monitor"]["feature_difference_threshold"] == 50.0
        assert seen == [threshold, 50.0]

        sha = file_checksum(res_refresh["structure_path"])
        verdict = candidate_extrapolation(
            {
                "structure_path": res_refresh["structure_path"],
                "structure_sha256": sha,
                "model_version": "m",
            },
            {
                "active_model_version": "m",
                "tasks": [
                    {
                        "model_version": "m",
                        "status": "completed",
                        "parameters": {"model_refresh_operation": True, "feature_difference_threshold": threshold},
                        "outputs": {
                            "structure_checksum": sha,
                            "extrapolation_monitor": res_refresh["extrapolation_monitor"],
                        },
                    }
                ],
            },
        )
        assert verdict == {"status": "normal", "reason": "exact_frame_monitor"}
