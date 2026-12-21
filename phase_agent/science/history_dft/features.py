"""Fixed MACE descriptors for history selection and preview."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from ase.data import atomic_numbers

from phase_agent.science.training.prepare_pt_replay import fixed_element_descriptor, geometry, sha256

FEATURE_RULE = "mace_invariant_element_mean_presence_fraction_v1"


def fixed_sampling_spec(config):
    """Describe the opted-in history feature space without copying host-local paths."""
    direct = config.get("direct") or {}
    if direct.get("fixed_history_features") is not True:
        return None
    features = (config.get("history_dft") or {}).get("features") or {}
    if not direct.get("feature_model_path") or not direct.get("feature_model_sha256"):
        raise ValueError("fixed history sampling requires a portable model path and SHA-256")
    if sha256(features["model_path"]) != direct["feature_model_sha256"]:
        raise ValueError("history and candidate sampling weights differ")
    return {
        "family": features["family"],
        "head": features["head"],
        "elements": list(features["elements"]),
        "num_layers": features.get("num_layers", -1),
        "sha256": direct["feature_model_sha256"],
    }


def _geometry_digest(atoms):
    """Keep positional and atom order information needed by local descriptors."""
    digest = hashlib.sha256()
    for array in (
        atoms.numbers.astype("<i8"),
        atoms.positions.astype("<f8"),
        atoms.cell.array.astype("<f8"),
        atoms.pbc.astype("u1"),
    ):
        digest.update(array.tobytes())
    return digest.hexdigest()


def _valid_local(local, count):
    return (
        local.ndim == 2
        and local.shape[0] == count
        and local.shape[1] > 0
        and np.issubdtype(local.dtype, np.floating)
        and np.isfinite(local).all()
    )


def _cache_read(path, version, key, count):
    try:
        with np.load(path, allow_pickle=False) as payload:
            if payload["version"].item() != version or payload["geometry"].item() != key:
                return None
            local = payload["local"]
        return local if _valid_local(local, count) else None
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        return None


def _cache_write(path, version, key, local):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        staged = Path(stream.name)
        try:
            np.savez_compressed(stream, version=version, geometry=key, local=local)
        except BaseException:
            stream.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


class FixedFeatures:
    """Describe labeled and query geometries using the same immutable feature identity."""

    def __init__(
        self,
        model_path,
        *,
        family,
        head,
        elements,
        num_layers=-1,
        cache_dir=None,
        device="cpu",
        calculator=None,
    ):
        if family not in {"MACE-OMAT", "MACE-MH-1"}:
            raise ValueError("family must be MACE-OMAT or MACE-MH-1")
        if head is not None and (not isinstance(head, str) or not head.strip()):
            raise ValueError("head must be a nonempty string or None")
        if type(num_layers) is not int or (num_layers != -1 and num_layers < 1):
            raise ValueError("num_layers must be -1 or a positive integer")
        if isinstance(elements, str):
            raise ValueError("elements must be an ordered sequence of element symbols")
        self.elements = tuple(elements)
        if (
            not self.elements
            or any(not isinstance(s, str) or not atomic_numbers.get(s) for s in self.elements)
            or len(set(self.elements)) != len(self.elements)
        ):
            raise ValueError("elements must contain unique ASE element symbols")
        self._element_numbers = np.array([atomic_numbers[s] for s in self.elements])
        self._model = Path(model_path).resolve(strict=True)
        self._weight_digest = sha256(self._model)
        self._head = head
        self._num_layers = num_layers
        self._device = device
        self._calculator = calculator
        self._featurizer = None
        self._dimension = None
        self._cache = Path(cache_dir).resolve() if cache_dir is not None else None
        settings = [FEATURE_RULE, self._weight_digest, family, head, self.elements, num_layers]
        self.version = hashlib.sha256(json.dumps(settings).encode("utf-8")).hexdigest()

    def _describe_local(self, atoms):
        if self._featurizer is None:
            from mlip_kit.al.mlip_features import MACEFeaturizer

            if sha256(self._model) != self._weight_digest:
                raise ValueError("MACE weights changed after the feature version was created")
            self._featurizer = MACEFeaturizer(
                self._model,
                calculator=self._calculator,
                device=self._device,
                default_dtype="float64",
                invariants_only=True,
                num_layers=self._num_layers,
                head=self._head,
            )
        return self._featurizer.extract_atomic(atoms)

    def describe(self, atoms):
        if not len(atoms) or not np.isin(atoms.numbers, self._element_numbers).all():
            raise ValueError("geometry is empty or contains elements outside the feature order")
        if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
            raise ValueError("geometry contains nonfinite positions or cell values")

        key = _geometry_digest(atoms)
        path = self._cache / self.version / (key + ".npz") if self._cache is not None else None
        local = _cache_read(path, self.version, key, len(atoms)) if path is not None else None
        if local is None or (self._dimension is not None and local.shape[1] != self._dimension):
            local = self._describe_local(geometry(atoms))
            if not _valid_local(local, len(atoms)):
                raise ValueError("expected one finite nonempty MACE descriptor per atom")
            if self._dimension is not None and local.shape[1] != self._dimension:
                raise ValueError("MACE descriptor dimension changed within one feature version")
            if path is not None:
                _cache_write(path, self.version, key, local)
        self._dimension = local.shape[1]

        vector = fixed_element_descriptor(local, atoms.numbers, self._element_numbers)
        if not np.isfinite(vector).all():
            raise ValueError("aggregated MACE descriptors contain nonfinite values")
        return {
            "version": self.version,
            "global": vector,
            "local": local,
            "numbers": atoms.numbers.copy(),
        }
