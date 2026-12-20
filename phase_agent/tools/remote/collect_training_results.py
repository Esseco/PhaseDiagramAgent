"""Evaluate a held-out test set or an existing frozen fold bundle on the HPC."""

import csv
import json
import hashlib
import argparse
from pathlib import Path

import numpy as np


def metrics(errors):
    values = np.asarray(errors, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("No finite evaluation values")
    return float(np.abs(values).mean()), float(np.sqrt(np.square(values).mean()))


def summary(energies, forces, scope):
    emae, ermse = metrics(
        [float(r["E_MLIP_eV_per_atom"]) - float(r["E_DFT_eV_per_atom"]) for r in energies]
    )
    fmae, frmse = metrics(
        [float(r["F_MLIP_eV_per_A"]) - float(r["F_DFT_eV_per_A"]) for r in forces]
    )
    return {
        **scope,
        "structures": len(energies),
        "force_components": len(forces),
        "evaluation_type": "grouped_holdout" if "split" in scope else "grouped_cross_validation",
        "energy_MAE_meV_per_atom": emae * 1000,
        "energy_RMSE_meV_per_atom": ermse * 1000,
        "force_MAE_meV_per_A": fmae * 1000,
        "force_RMSE_meV_per_A": frmse * 1000,
    }


def model_file(directory, name):
    for suffix in (".model", "_compiled.model"):
        for stem in (name + "_ema", name):
            matches = sorted(directory.rglob(stem + suffix))
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous trained model: {name}")
    raise FileNotFoundError(f"Trained model missing: {name}")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_model_manifest(root, plan, output):
    """Record HPC identities without copying potentially gigabyte-sized models."""
    main_model = plan["main_model"]["final_model"]
    members = {row["model_id"] for row in plan["committees"]}
    names = list(dict.fromkeys([row["model_id"] for row in plan["committees"]] + [main_model]))
    external_models = {
        row["model_id"]: row for row in (plan.get("external_committee") or {}).get("members", [])
    }
    manifest = []
    for name in names:
        external_member = external_models.get(name)
        inference = {}
        if external_member:
            inference = {key: external_member[key] for key in ("mace_head", "mace_default_dtype")}
        elif plan.get("replay"):
            inference = {
                "mace_head": "target_head",
                "mace_default_dtype": plan["config"]["training"]["default_dtype"],
            }
        source = (
            Path(external_member["model_path"])
            if external_member
            else model_file(root / name, name)
        ).resolve()
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if external_member and digest.hexdigest() != external_member["sha256"]:
            raise ValueError(f"External checkpoint changed: {name}")
        manifest.append(
            {
                "model_id": name,
                "model_path": str(source),
                "remote_model_path": str(source),
                "storage": "remote",
                "size_bytes": source.stat().st_size,
                "sha256": digest.hexdigest(),
                "is_main_model": name == main_model,
                "is_committee_member": name in members,
                "source_model_version": plan.get("original_model_version"),
                "epoch": plan.get("epoch"),
                "model_version": plan.get("original_model_version"),
                "training_round": plan.get("training_round", root.name),
                **inference,
            }
        )
    output.mkdir(exist_ok=True)
    (output / "models.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def training_task_failures(root, plan):
    if (plan.get("execution") or {}).get("mode") != "slurm_array":
        return []
    failures = []
    for name in plan["execution"]["training_models"]:
        try:
            directory = (root / name).resolve()
            if directory.parent != root.resolve():
                raise ValueError("Invalid training model directory")
            record = json.loads(
                (directory / "training_task_status.json").read_text(encoding="utf-8")
            )
            if (
                record.get("model_id") != name
                or record.get("status") != "completed"
                or record.get("exit_code") != 0
            ):
                raise ValueError(
                    f"Training did not complete successfully: {record.get('status')}; exit={record.get('exit_code')}"
                )
            model_file(directory, name)
        except (OSError, ValueError, TypeError, AttributeError) as error:
            failures.append({"model_id": name, "reason": str(error)})
    return failures


def loss_history(root, names):
    """Reduce MACE JSON-lines logs to one mean loss per epoch, member and split."""
    from collections import defaultdict
    import math

    result = []
    for name in sorted(set(names)):
        directory = (root / name).resolve()
        if directory.parent != root.resolve():
            continue
        paths = list(directory.rglob("*_train.txt"))
        if len(paths) != 1:
            continue  # absent or ambiguous logs cannot be attributed to this model
        totals = defaultdict(list)
        try:
            with paths[0].open(encoding="utf8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict) or row.get("mode") not in ("opt", "train", "eval", "valid"):
                        continue
                    epoch, loss = row.get("epoch"), row.get("loss")
                    if type(epoch) is int and type(loss) in (int, float) and math.isfinite(loss):
                        split = "train" if row["mode"] in ("opt", "train") else "valid"
                        totals[epoch, split].append(loss)
        except (OSError, ValueError):
            continue
        result.extend(dict(member=name, epoch=epoch, split=split, loss=float(np.mean(values)))
                      for (epoch, split), values in sorted(totals.items()))
    return result


def main():

    root = Path(__file__).resolve().parent
    plan = json.loads((root / "training_plan.json").read_text(encoding="utf-8"))
    output = (root.parent if root.name == "inputs" else root) / "results"
    output.mkdir(exist_ok=True)
    failures = training_task_failures(root, plan)
    if failures:
        (output / "training.finished.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "original_model_version": plan.get("original_model_version"),
                    "failed_training_tasks": failures,
                    "activated": False,
                }
            ),
            encoding="utf-8",
        )
        raise RuntimeError(
            "Failed or incomplete training tasks: " + ", ".join(row["model_id"] for row in failures)
        )
    from ase.io import read
    from mace.calculators import MACECalculator

    replay = None
    if plan.get("replay"):
        if __package__:
            from phase_agent.science.training.prepare_pt_replay import verify_replay
        else:
            from prepare_pt_replay import verify_replay

        replay = verify_replay(root, plan)
    main_model = plan["main_model"]
    holdout = main_model.get("evaluation_type") == "grouped_holdout"
    names = (
        [main_model["final_model"]] if holdout else [r["model_id"] for r in main_model["fold_jobs"]]
    )
    energies, forces, summaries = [], [], []
    manifest = write_model_manifest(root, plan, output)
    external = plan.get("external_committee")
    for name in names:
        validation = root / "_shared_data/test.xyz" if holdout else root / name / "valid.xyz"
        if holdout and external:
            model = next(
                row["model_path"] for row in external["members"] if row["model_id"] == name
            )
        else:
            model = model_file(root / name, name)
        if holdout or external:
            expected = (
                main_model["split_sha256"]["test"] if holdout else external["valid_sha256"][name]
            )
            if hashlib.sha256(validation.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Held-out data changed: {name}")
        training = plan.get("config", {}).get("training") or {}
        dtype = training.get("default_dtype", "float64")
        options = {"head": "target_head"} if external or replay else {}
        calculator = MACECalculator(
            model_paths=str(model),
            device=training.get("device", "cuda"),
            default_dtype="float32" if external else dtype,
            **options,
        )
        scope = {"split": "test", "model_id": name} if holdout else {"fold": name}
        first_e, first_f = len(energies), len(forces)
        labels = plan.get("config", {}).get("labels", {})
        for index, atoms in enumerate(read(validation, index=":")):
            ref_energy = float(atoms.info[labels.get("energy_key", "REF_energy")]) / len(atoms)
            ref_forces = atoms.arrays[labels.get("forces_key", "REF_forces")].copy()
            atoms.calc = calculator
            predicted_energy = float(atoms.get_potential_energy()) / len(atoms)
            predicted_forces = atoms.get_forces()
            record_identity = {
                **scope,
                "data_id": atoms.info.get("data_id", ""),
                "task_id": atoms.info.get("task_id", ""),
                "is_current_round": bool(atoms.info.get("is_current_round", False)),
            }
            energies.append(
                {
                    "structure_index": index,
                    "source": atoms.info.get("source", ""),
                    **record_identity,
                    "E_DFT_eV_per_atom": ref_energy,
                    "E_MLIP_eV_per_atom": predicted_energy,
                }
            )
            for atom in range(len(atoms)):
                for axis in range(3):
                    forces.append(
                        {
                            "structure_index": index,
                            "atom_index": atom,
                            **record_identity,
                            "component": "xyz"[axis],
                            "F_DFT_eV_per_A": float(ref_forces[atom, axis]),
                            "F_MLIP_eV_per_A": float(predicted_forces[atom, axis]),
                        }
                    )
        summaries.append(summary(energies[first_e:], forces[first_f:], scope))
    if holdout:
        completion = {
            "evaluation_type": "grouped_holdout",
            "test_structures": len(energies),
            "test_sha256": main_model["split_sha256"]["test"],
            "tested_model": main_model["final_model"],
        }
    else:
        summaries.append(summary(energies, forces, {"fold": "all_out_of_fold"}))
        latest_e = [r for r in energies if r["is_current_round"]]
        latest_f = [r for r in forces if r["is_current_round"]]
        if latest_e and latest_f:
            summaries.append(summary(latest_e, latest_f, {"fold": "current_round_out_of_fold"}))
        completion = {"folds": len(names), "out_of_fold_structures": len(energies)}
    identity = {
        "epoch": plan.get("epoch"),
        "model_version": plan.get("original_model_version"),
        "training_round": plan.get("training_round", root.name),
    }
    for rows in (summaries, energies, forces, manifest):
        for row in rows:
            row.update(identity)
    write_csv(output / ("test_metrics.csv" if holdout else "kfold_metrics.csv"), summaries)
    write_csv(output / "energy_comparison.csv", energies)
    write_csv(output / "force_comparison.csv", forces)
    (output / "models.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "training.finished.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "original_model_version": plan.get("original_model_version"),
                **completion,
                "committee_count": len(plan["committees"]),
                "loss_history": loss_history(root, (plan.get("execution") or {}).get("training_models") or names),
                "model_storage": "remote",
                "model_manifest": "models.json",
                **({"replay": replay} if replay else {}),
                "activated": False,
            }
        ),
        encoding="utf-8",
    )

    if __package__:
        from phase_agent.tools.remote.transfer_bundle import result_bundle
    else:
        from transfer_bundle import result_bundle

    result_bundle(output, [output], "training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect lightweight training results; models remain on HPC"
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Update model paths/hashes only; do not evaluate or train",
    )
    args = parser.parse_args()
    if args.manifest_only:
        root = Path(__file__).resolve().parent
        plan = json.loads((root / "training_plan.json").read_text(encoding="utf-8"))
        write_model_manifest(
            root, plan, (root.parent if root.name == "inputs" else root) / "results"
        )
    else:
        main()
