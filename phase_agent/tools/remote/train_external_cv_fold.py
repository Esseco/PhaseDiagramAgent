"""Run the same frame-weighted Huber objective for ordinary and external replay."""

import hashlib
from pathlib import Path
import sys
import tempfile

DTYPE = "float32"


def train_fold(plan, name):
    source = plan["external_committee"]
    for key in ("foundation", "pt"):
        path = Path(source[key]["path"])
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != source[key]["sha256"]:
                raise ValueError(f"Changed external CV input: {path}")
    if hashlib.sha256(Path("train.xyz").read_bytes()).hexdigest() != source["train_sha256"][name]:
        raise ValueError("Fold training file does not match the plan")
    run_training(
        source["seed"], source["foundation"]["path"], Path("train.xyz"), source["pt"]["path"], name
    )


def train_member(root, plan, name):
    import torch
    import yaml

    if __package__:
        from phase_agent.tools.remote.collect_training_results import model_file
        from phase_agent.science.training.prepare_pt_replay import sha256, verify_replay
    else:
        from collect_training_results import model_file
        from prepare_pt_replay import sha256, verify_replay

    verify_replay(root, plan)
    directory = root / name
    config = directory / "mace_train.yaml"
    replay = plan["replay"]
    if sha256(config) != replay["config_sha256"][name]:
        raise ValueError("Training inputs changed")
    params = yaml.safe_load(config.read_text(encoding="utf-8"))
    training = plan["config"]["training"]
    if (
        params.get("multiheads_finetuning") is not True
        or params["name"] != name
        or any(
            params[k] != training[k]
            for k in (
                "foundation_model",
                "foundation_head",
                "default_dtype",
                "pt_train_file",
                "pt_valid_file",
            )
        )
        or params["valid_file"] == params["train_file"]
    ):
        raise ValueError("Unexpected multihead training configuration")
    run_weighted(
        ["mace_run_train", "--config", config.name],
        training["foundation_model"],
        training["default_dtype"],
    )
    checkpoint = torch.load(model_file(directory, name), map_location="cpu", weights_only=False)
    if set(checkpoint.heads) != {"target_head", "pt_head"}:
        raise ValueError("Trained checkpoint does not contain both approved heads")


def run_weighted(arguments, foundation_path, dtype):
    from mace.cli import run_train
    from mace.modules.loss import UniversalLoss
    import torch
    from torch.nn.functional import huber_loss

    class FrameWeightedHuber(UniversalLoss):
        def forward(self, ref, pred, ddp=None):
            if ddp:
                raise ValueError("This input is configured for one GPU")
            atoms = ref.ptr[1:] - ref.ptr[:-1]
            force_scale = ref.forces_weight.repeat_interleave(atoms)[:, None]
            by_atom = ref.weight.repeat_interleave(atoms)[:, None]
            de = (ref.energy - pred["energy"]) / atoms
            df = force_scale * (ref.forces - pred["forces"])
            ds = ref.stress_weight[:, None, None] * (ref.stress - pred["stress"])

            def term(residual, weight):
                return (
                    huber_loss(
                        residual,
                        torch.zeros_like(residual),
                        reduction="none",
                        delta=self.huber_delta,
                    )
                    * weight
                ).mean()

            return (
                self.energy_weight * term(de * ref.energy_weight, ref.weight)
                + self.forces_weight * term(df, by_atom)
                + self.stress_weight * term(ds, ref.weight[:, None, None])
            )

    original = run_train.get_loss_fn

    def loss_function(args, *positional, **kwargs):
        loss = original(args, *positional, **kwargs)
        if not isinstance(loss, UniversalLoss):
            raise RuntimeError(f"Unexpected MACE loss {loss!r}")
        return FrameWeightedHuber(
            loss.energy_weight.item(),
            loss.forces_weight.item(),
            loss.stress_weight.item(),
            loss.huber_delta,
        )

    # Cast once per process without modifying the source checkpoint. The local
    # file is private even on retries. MACE copies some FP64 tensors directly.
    previous = sys.argv
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
        foundation = Path(temp) / "foundation.model"
        base = torch.load(foundation_path, map_location="cpu", weights_only=False)
        torch.save(base.to(dtype=getattr(torch, dtype)), foundation)
        del base
        try:
            sys.argv = [*arguments, "--foundation_model", str(foundation)]
            run_train.get_loss_fn = loss_function
            run_train.main()
        finally:
            sys.argv = previous
            run_train.get_loss_fn = original


def run_training(seed, foundation_path, ft_file, pt_file, name):
    ft = str(ft_file)
    pt = str(pt_file)
    heads = repr({"target_head": {"train_file": ft, "valid_file": ft, "E0s": "foundation"}})
    arguments = [
        "mace_run_train",
        "--name",
        name,
        "--heads",
        heads,
        "--train_file",
        ft,
        "--valid_file",
        ft,
        "--pt_train_file",
        pt,
        "--pt_valid_file",
        pt,
        "--foundation_head",
        "default",
        "--multiheads_finetuning",
        "True",
        "--weight_pt_head",
        "1.0",
        "--real_pt_data_ratio_threshold",
        "0.1",
        "--energy_key",
        "REF_energy",
        "--forces_key",
        "REF_forces",
        "--stress_key",
        "REF_stress",
        "--valid_fraction",
        "0.0",
        "--default_dtype",
        DTYPE,
        "--device",
        "cuda",
        "--batch_size",
        "4",
        "--valid_batch_size",
        "4",
        "--seed",
        str(seed),
        "--energy_weight",
        "10",
        "--forces_weight",
        "10",
        "--stress_weight",
        "1",
        "--clip_grad",
        "1.0",
        "--patience",
        "20",
        "--max_num_epochs",
        "200",
        "--E0s",
        "foundation",
        "--amsgrad",
        "--weight_decay",
        "0.0",
    ]
    run_weighted(arguments, foundation_path, DTYPE)


if __name__ == "__main__":
    import json

    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "training_plan.json").read_text(encoding="utf-8"))
    directory = Path.cwd().resolve()
    if directory.parent != root or directory.name not in manifest["execution"]["training_models"]:
        raise ValueError("Fold worker must run in its registered directory")
    if manifest.get("external_committee"):
        train_fold(manifest, directory.name)
    else:
        train_member(root, manifest, directory.name)
