from pathlib import Path
from tempfile import TemporaryDirectory

from ase import Atoms
from ase.io import write
from phase_agent.science.mlip import mace_worker


def test_standalone_worker_installs_monitor_and_preserves_evidence(monkeypatch):
    from Process_AL_MC import relax as module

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
        sentinel = object()
        seen_thresholds = []

        def fake_mace_factory(model_path, **kwargs):
            seen_thresholds.append(kwargs["threshold"])
            return lambda initial: sentinel

        monkeypatch.setattr(mace_worker, "_mace_monitor_factory", fake_mace_factory)

        def fake_relax(structure, model_path, **kwargs):
            assert kwargs["step_callback"] is sentinel
            write(kwargs["output_path"], atoms, format="vasp")
            return {
                "optimizer_converged": False,
                "extrapolation_monitor": {
                    "extrapolation_failure": True,
                    "final_feature_difference": 2.0,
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
                "parameters": {},
            }
        )
        assert result["extrapolation_monitor"]["extrapolation_failure"] is True
        assert result["optimizer_converged"] is False and Path(result["structure_path"]).is_file()


def test_mc_initial_failure_preserves_failed_frame(monkeypatch):
    import Process_AL_MC
    from Process_AL_MC.MC_sample import InitialExtrapolationFailure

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

        monkeypatch.setattr(Process_AL_MC, "LayeredOxide_MCOrderingClass", Runner)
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


def test_mace_two_tier_thresholds_50_and_20_supported(monkeypatch):
    from Process_AL_MC import relax as module
    from phase_agent.configuration.defaults.default_layered_search_config import (
        default_layered_search_config,
    )
    from phase_agent.evidence.dft_extrapolation import candidate_extrapolation
    from phase_agent.tools.remote.integrity import file_checksum

    cfg = default_layered_search_config()
    assert cfg["mlip"]["collapse_monitor"] == {
        "backend": "mace_element_mean_l1_l2",
        "initial_relax_threshold": 50.0,
        "hull_refresh_threshold": 20.0,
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
                    "feature_difference_threshold": 20.0,
                },
            }
        )
        assert res_refresh["extrapolation_monitor"]["feature_difference_threshold"] == 20.0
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
        assert seen == [20.0, 50.0]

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
                        "parameters": {"model_refresh_operation": True},
                        "outputs": {
                            "structure_checksum": sha,
                            "extrapolation_monitor": res_refresh["extrapolation_monitor"],
                        },
                    }
                ],
            },
        )
        assert verdict == {"status": "normal", "reason": "exact_frame_monitor"}
