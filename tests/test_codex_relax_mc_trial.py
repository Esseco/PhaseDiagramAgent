from gzip import compress
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pytest

from phase_agent.runtime.codex.relax_mc_trials import import_trial, read_trials
from phase_agent.tools.remote.transfer_bundle import local_path


def test_relax_mc_trial_is_registered_with_verified_evidence():
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        runtime = root / "agent_runtime.json"
        runtime.write_text('{"ledger_path":"ledger.json"}', encoding="utf-8")
        ledger = root / "ledger.json"
        ledger_source = '{"branches":{"B-abcd":{}}}'
        ledger.write_text(ledger_source, encoding="utf-8")
        model = root / "model"
        model.write_bytes(b"synthetic model")
        model_sha = sha256(model.read_bytes()).hexdigest()
        report = root / "report.json"
        report.write_text(
            '{"threshold":30,"checked":1,"extrapolation_failures":0,'
            '"checked_relaxed":1,"hull_status":"complete"}',
            encoding="utf-8",
        )
        tasks = json.dumps(
            {
                "sha256": model_sha,
                "model": "/cluster/test.model",
                "head": "target_head",
                "dtype": "float32",
                "max_steps": 40,
                "pool_size": 1,
                "feature_difference_threshold": 50,
                "tasks": [
                    {
                        "index": 0,
                        "branch_id": "B-abcd",
                        "task_id": "REFRESH-a",
                        "phase": "O3",
                        "x_na": 0.5,
                    }
                ],
            }
        ).encode()
        folder = "runs/00_B-abcd"
        filename = "rank_000_step_0001.vasp"
        member = f"{folder}/pool/{filename}"
        structure = b"synthetic VASP structure"
        pool = [
            {
                "rank": 0,
                "step": 1,
                "structure_file": filename,
                "energy_main_model_per_atom": -3,
                "structure_check": {"status": "passed"},
            }
        ]
        result = {
            "status": "completed",
            "segment_complete": True,
            "feature_difference_threshold": 50,
            "actual_mc_steps": 1,
            "pool_summary": pool,
            "structure_path": f"/cluster/trial/{member}",
            "structure_checksum": sha256(structure).hexdigest(),
        }
        archive = root / "external.zip"
        with ZipFile(archive, "w") as zip_file:
            zip_file.writestr("tasks.json", tasks)
            zip_file.writestr(f"{folder}/result.json", json.dumps(result))
            zip_file.writestr(
                f"{folder}/pool/pool_summary.json.gz", compress(json.dumps(pool).encode())
            )
            zip_file.writestr(member, structure)
        args = {
            "archive_path": str(archive),
            "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
            "model_path": str(model),
            "model_sha256": model_sha,
            "refresh_report_path": str(report),
            "tasks_sha256": sha256(tasks).hexdigest(),
            "remote_workdir": "/cluster/trial",
            "scheduler_rows": ["123|123_0|test|COMPLETED|0:0"],
        }
        with pytest.raises(ValueError, match="do not cover"):
            import_trial(runtime, **{**args, "scheduler_rows": []})
        assert read_trials(runtime) == []
        record = import_trial(runtime, **args)
        assert record["candidate_count"] == 1
        trial = read_trials(runtime, trial_id=record["trial_id"], include_candidates=True)
        assert local_path(trial["candidates"][0]["structure_path"]).read_bytes() == structure
        assert import_trial(runtime, **args)["status"] == "already_registered"
        assert ledger.read_text(encoding="utf-8") == ledger_source


def test_formal_refresh_checks_frozen_input_and_return_identity():
    from phase_agent.runtime.codex.formal_trial_intake import verify_refresh

    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        frozen, archive = (root / name for name in ("inputs.zip", "results.zip"))
        poscar = b"structure"
        task_id = "REFRESH-a"
        digest = sha256(poscar).hexdigest()
        with ZipFile(frozen, "w") as bundle:
            bundle.writestr("input/initial.vasp", poscar)
            bundle.writestr(
                "input/task.json",
                json.dumps(
                    {
                        "task_id": task_id,
                        "model_version": "old",
                        "structure_id": "S-a",
                        "input_structure_sha256": digest,
                        "worker_job": {"operation": "relax"},
                    }
                ),
            )
        base = f"results/refresh/00/{task_id}"
        structure = f"{base}/evaluated.vasp"
        summary = {
            "task_id": task_id,
            "structure_id": "S-a",
            "operation": "relax",
            "status": "completed",
            "monitor_complete": True,
            "relaxed": True,
            "extrapolation_failure": False,
            "energy": -3,
            "structure_path": f"/cluster/{structure}",
        }
        worker = {
            "status": "completed",
            "energy": -3,
            "structure_path": f"/cluster/{structure}",
            "structure_checksum": digest,
            "mlip_version": "NaCoO2_test",
            "relaxation_observation": {
                "structure_id": "periodic-fingerprint",
                "identity_scheme": "periodic_input_v1",
                "monitor_complete": True,
                "extrapolation_failure": False,
            },
            "extrapolation_monitor": {
                "extrapolation_failure": False,
                "feature_difference_threshold": 30,
            },
        }
        report = {
            "threshold": 30,
            "checked": 1,
            "checked_relaxed": 1,
            "extrapolation_failures": 0,
            "hull_status": "complete",
            "hull_eligible": 1,
            "stable": [{}],
        }
        files = {
            f"{base}/summary.json": json.dumps(summary).encode(),
            f"{base}/worker_result.json": json.dumps(worker).encode(),
            structure: poscar,
            "results/hull.csv": b"phase\nO3\n",
            "results/test_report.json": json.dumps(report).encode(),
        }
        manifest = {
            "model_sha256": digest,
            "task_count": 1,
            "root": "/cluster",
            "refresh_inputs_sha256": sha256(frozen.read_bytes()).hexdigest(),
            "files_sha256": {name: sha256(payload).hexdigest() for name, payload in files.items()},
        }
        with ZipFile(archive, "w") as bundle:
            for name, data in files.items():
                bundle.writestr(name, data)
            bundle.writestr("manifest.json", json.dumps(manifest))
        result = verify_refresh(
            frozen, archive, expected_parent="old", model_sha=digest, threshold=30
        )
        assert (result["checked"], result["checked_relaxed"], result["extrapolation_failures"]) == (
            1,
            1,
            0,
        )
        with pytest.raises(ValueError, match="archive identity mismatch"):
            verify_refresh(frozen, archive, expected_parent="new", model_sha=digest, threshold=30)
