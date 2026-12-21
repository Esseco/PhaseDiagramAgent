"""Create the same integrity envelope for independently executed VASP tasks."""

import argparse
import json
from pathlib import Path
from phase_agent.tools.remote.integrity import file_checksum, payload_checksum
from phase_agent.tools.remote.export_batch_result import export_batch_result
from phase_agent.science.dft.parse_vasp_result import parse_vasp_result


def resolve_calculation_directory(root):
    """Use the authoritative checkpoint, never a stale earlier attempt."""
    root = Path(root).resolve()
    checkpoint = root / "workflow_state.json"
    if checkpoint.is_file():
        config = json.loads((root / "workflow.json").read_text(encoding="utf-8"))
        stage = config.get("calculation")
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        entry = (state.get("stages") or {}).get(stage) or {}
        if not entry.get("directory"):
            raise ValueError("Workflow checkpoint has no current calculation directory")
        directory = (root / entry["directory"]).resolve()
        if root not in directory.parents and directory != root:
            raise ValueError("Calculation directory is outside this task")
        if any(
            (directory / name).is_file()
            for name in (
                "vasprun.xml",
                "vasprun.xml.gz",
                "vasprun.xml.bz2",
                "vasprun.xml.xz",
            )
        ):
            return directory
        outputs = _vasp_directories(directory)
        if len(outputs) > 1:
            raise ValueError(
                "Multiple nested calculations in current checkpoint; refusing ambiguous result"
            )
        return next(iter(outputs)) if outputs else directory
    outputs = _vasp_directories(root)
    if len(outputs) > 1:
        raise ValueError("Multiple attempts without checkpoint; refusing ambiguous result")
    return next(iter(outputs)) if outputs else root


def _vasp_directories(root):
    return {
        path.parent
        for path in root.rglob("vasprun.xml*")
        if path.name in {"vasprun.xml", "vasprun.xml.gz", "vasprun.xml.bz2", "vasprun.xml.xz"}
    }


def _retry_inputs(root, system):
    """Start the second atomate job from the same geometry, without restart files."""
    from shutil import copyfile
    from phase_agent.science.dft.magnetic_constraints import magnetic_abs_ranges

    config = json.loads((root / "workflow.json").read_text(encoding="utf-8"))
    stage = config["calculation"]
    source = root / config["structure_file"]
    if stage not in {"static", "relax"} or source.resolve().parent != root:
        raise ValueError("invalid_atomate_retry_input")
    settings = config["incar_settings"][stage]
    settings["AMIX_MAG"] = float(settings.get("AMIX_MAG") or 0.8) / 2
    # Preserve explicit per-site seeds, noncollinear settings and total spin constraints.
    if (not settings.get("LNONCOLLINEAR") and not settings.get("LSORBIT")
            and settings.get("ISPIN", 2) == 2 and settings.get("NUPDOWN") is None
            and settings.get("MAGMOM") is None):
        from pymatgen.io.vasp.sets import MPRelaxSet

        ranges = magnetic_abs_ranges(overrides=system.get("dft_magnetic_abs_ranges", {}))
        seeds = dict(MPRelaxSet.CONFIG["INCAR"]["MAGMOM"])
        for symbol, (low, high) in ranges.items():
            if system.get("is_layered_oxide") or symbol in system.get("dft_magnetic_abs_ranges", {}):
                seeds[symbol] = (low + high) / 2
        settings["MAGMOM"] = seeds
    target = root / "magnetic_retry"
    target.mkdir()
    for path in (source, root / "atomate_relax.py", root / "_handoff_atomate_runner.py"):
        if path.exists():
            copyfile(path, target / path.name)
    _write(target / "workflow.json", config)
    return target


def run_atomate_task(directory, system):
    """One registered task, at most two workflow attempts and one result envelope."""
    import runpy
    from types import SimpleNamespace
    from filelock import FileLock
    from phase_agent.science.dft.spin_acceptance import apply_dft_spin_standard
    from phase_agent.tools.cost.runtime_observation import start_timer, runtime_observation

    root = Path(directory).resolve()
    task = json.loads((root / "task.json").read_text(encoding="utf-8"))
    timer = start_timer()
    with FileLock(str(root / ".atomate_task.lock"), timeout=0):
        marker = root / "task.finished.json"
        journal = root / "atomate_attempts.json"
        if marker.is_file():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if (saved.get("task_checksum") != (task.get("task_checksum") or payload_checksum(task))
                    or saved["result_checksum"] != file_checksum(root / "result.json")):
                raise ValueError("atomate_result_identity_changed")
            if saved["status"] != "completed":
                raise RuntimeError("DFT attempts exhausted")
            return
        if journal.exists():
            raise RuntimeError("interrupted_atomate_task_requires_reconciliation")
        manager = SimpleNamespace(data={"system_config": system})
        history = []
        work = root
        for attempt in (1, 2):
            history.append({"attempt": attempt, "status": "running"})
            _write(journal, history)
            error = None
            try:
                runpy.run_path(str(work / "atomate_relax.py"), run_name="__main__")
            except Exception as exc:
                error = exc
            calculation, result = _read_calculation(work, int(error is not None), None)
            result.update(stage=task["stage"], structure_id=task.get("structure_id"))
            if error is not None:
                result.update(status="failed", error=f"{type(error).__name__}: {error}"[:4000])
            if result.get("status") == "completed":
                result = apply_dft_spin_standard(result, manager)
                outputs = result["outputs"]
                spin = outputs["spin_state_check"]
                if spin["status"] not in {"passed", "not_applicable"}:
                    result.update(status="failed", error="magnetic_check:" + spin["reason"])
                elif not outputs.get("training_ready") or not outputs.get("final_frame_valid"):
                    result.update(status="failed", error="invalid_final_training_frame")
            outputs = result.get("outputs") or {}
            history[-1].update(status=result["status"], error=result.get("error"),
                               diagnostics={k: outputs[k] for k in ("failure_logs", "electronic_converged",
                                            "ionic_converged", "electronic_steps", "xml_complete") if k in outputs},
                               spin=(result.get("outputs") or {}).get("spin_state_check"))
            _write(journal, history)
            if result["status"] == "completed" or attempt == 2 or task.get("retry_of"):
                break
            try:
                work = _retry_inputs(root, system)
            except (KeyError, OSError, TypeError, ValueError) as exc:
                history[-1]["retry_blocked"] = str(exc)
                _write(journal, history)
                break
        result["atomate_attempts"] = history
        if result["status"] != "completed":
            # Failed ionic steps must not leak into the cumulative training dataset.
            outputs = result.get("outputs") or {}
            result.update(converged=False, checks_passed=False,
                          dft_discarded=attempt == 2 or bool(task.get("retry_of")),
                          outputs={k: outputs[k] for k in ("magnetic_check", "spin_state_check",
                                   "magnetic_moments", "converged", "ionic_converged",
                                   "electronic_steps", "electronic_converged", "xml_complete",
                                   "failure_logs") if k in outputs})
        finalize_vasp(root, exit_code=int(error is not None),
                      workflow_error={"type": type(error).__name__, "message": str(error)} if error else None,
                      runtime=runtime_observation(timer, task, result), parsed=(calculation, result))
        if error is not None:
            raise error
        if result["status"] != "completed":
            raise RuntimeError(result.get("error") or "DFT attempts exhausted")


def _failure_logs(directory):
    """Only inspect this attempt. A corrected error is not a terminal diagnosis."""
    import gzip
    import zlib

    evidence = {}
    for name in ("custodian.json", "OUTCAR"):
        path = Path(directory) / name
        if not path.is_file():
            path = path.with_suffix(path.suffix + ".gz")
        if not path.is_file() or path.is_symlink():
            continue
        try:
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rb") as stream:
                if name == "custodian.json":
                    jobs = json.loads(stream.read(2_000_001))
                    corrections = jobs[-1]["corrections"]
                    if not isinstance(corrections, list):
                        raise ValueError
                    evidence["correction_count"] = len(corrections)
                    evidence["corrections"] = [
                        {"handler": str((c.get("handler") or {}).get("@class"))[:80],
                         "errors": [str(e)[:120] for e in (c.get("errors") or [])[:5]]}
                        for c in corrections[-3:]
                    ]
                else:
                    # Keep only explicit VASP diagnostics, including compressed runs.
                    if path.suffix != ".gz":
                        stream.seek(max(0, path.stat().st_size - 262144))
                    tail = b""
                    while chunk := stream.read(262144):
                        tail = tail[-262144:] + chunk
                    tail = tail[-262144:].upper()
                    evidence["outcar_signals"] = [
                        token for token in ("ZBRENT", "ZHEGV", "BRMIX", "EDDDAV",
                                            "VERY BAD NEWS", "OUT OF MEMORY")
                        if token.encode() in tail
                    ]
        except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, AttributeError, IndexError):
            evidence[name + "_unreadable"] = True
    return evidence


def _read_calculation(root, exit_code, calculation_directory):
    try:
        calculation = (
            Path(calculation_directory).resolve()
            if calculation_directory
            else resolve_calculation_directory(root)
        )
        result = parse_vasp_result(calculation, exit_code=exit_code)
        if exit_code or result.get("status") == "failed":
            result.setdefault("outputs", {})["failure_logs"] = _failure_logs(calculation)
    except (ValueError, OSError) as error:
        result = {
            "status": "failed",
            "converged": False,
            "actual_cost": None,
            "error": f"Result directory resolution failed: {error}",
            "outputs": {},
        }
        calculation = root
    return calculation, result


def finalize_vasp(
    directory, *, exit_code=0, calculation_directory=None, runtime=None, workflow_error=None, parsed=None
):
    root = Path(directory).resolve()
    task = json.loads((root / "task.json").read_text(encoding="utf-8"))
    calculation, result = parsed or _read_calculation(root, exit_code, calculation_directory)
    if workflow_error is not None:
        detail = {
            "type": str(workflow_error.get("type") or "Exception")[:120],
            "message": str(workflow_error.get("message") or "")[:4000],
        }
        result.update(
            status="failed",
            converged=False,
            workflow_error=detail,
            workflow_exit_code=int(exit_code),
            error=f"DFT workflow failed: {detail['type']}: {detail['message']}",
        )
        if result.get("outputs") is not None:
            result["outputs"]["converged"] = False
    result.update({"structure_id": task.get("structure_id"), "stage": task.get("stage")})
    outputs = result.get("outputs") or {}
    structure_path = outputs.get("structure_path")
    if structure_path:
        structure = Path(structure_path)
        if not structure.is_absolute():
            structure = calculation / structure
        result["outputs"] = {**outputs, "structure_path": str(structure)}
        if structure.is_file():
            result["outputs"]["structure_checksum"] = file_checksum(structure)
    keys = (
        "task_id",
        "task_key",
        "batch_id",
        "config_version",
        "model_version",
        "protocol_version",
        "input_file_version",
    )
    result.update({key: task.get(key) for key in keys})
    result["task_checksum"] = task.get("task_checksum") or payload_checksum(task)
    if runtime is not None:
        result["runtime_observation"] = runtime
    else:
        import os
        import time
        from phase_agent.tools.cost.runtime_observation import runtime_observation

        try:
            epoch = float(os.environ.get("PHASE_TASK_STARTED_EPOCH", ""))
        except ValueError:
            epoch = None
        if epoch is not None and 0 < epoch <= time.time():
            result["runtime_observation"] = runtime_observation(
                (time.monotonic() - (time.time() - epoch), epoch), task, result
            )
    from phase_agent.science.dft.write_training_dataset import write_training_dataset

    write_training_dataset(root, result)
    comparison_config = root / "comparison_model.json"
    if comparison_config.is_file() and result.get("status") == "completed":
        from phase_agent.tools.remote.predict_dft_final_frame import write_prediction

        write_prediction(root, result, json.loads(comparison_config.read_text(encoding="utf-8")))
    result_path = root / "result.json"
    _write(result_path, result)
    marker = {key: result.get(key) for key in (*keys, "task_checksum", "status")}
    marker.update({"result_file": result_path.name, "result_checksum": file_checksum(result_path)})
    _write(root / "task.finished.json", marker)
    stage = root.parent.parent
    if stage.name == "inputs":
        stage = stage.parent
    export_batch_result(root, stage / "results")
    return result


def _write(path, payload):
    temporary = Path(f"{path}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--exit-code", type=int, default=0)
    args = parser.parse_args(argv)
    result = finalize_vasp(args.directory, exit_code=args.exit_code)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
