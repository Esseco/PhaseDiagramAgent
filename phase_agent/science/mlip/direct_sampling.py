"""Feature-cache and provenance handling for Joey DIRECT selection."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_sha256(path):
    root = Path(path)
    files = sorted(item for item in root.rglob("*") if item.is_file())
    if not files:
        raise ValueError("M3GNet checkpoint directory is empty or missing")
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(root).as_posix().encode() + b"\0")
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def extract(paths, extractor, cache, *, progress=None):
    import h5py
    from ase.io import iread

    started = time.perf_counter()
    sources = [str(Path(path).resolve()) for path in paths]
    with h5py.File(cache, "x") as handle:
        handle.attrs["sources"] = json.dumps(sources)
        handle.attrs["source_sha256"] = json.dumps([file_sha256(path) for path in sources])
        features, indices = None, []
        for source, path in enumerate(sources):
            for frame, atoms in enumerate(iread(path, index=":")):
                vector = np.asarray(extractor(atoms), dtype=np.float32).reshape(-1)
                if not len(vector) or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid DIRECT feature at {path}:{frame}")
                if features is None:
                    features = handle.create_dataset(
                        "features", shape=(0, len(vector)), maxshape=(None, len(vector)),
                        chunks=True, dtype="f4",
                    )
                if features.shape[1] != len(vector):
                    raise ValueError("Inconsistent DIRECT feature dimension")
                features.resize(len(indices) + 1, axis=0)
                features[-1] = vector
                indices.append((source, frame))
                if progress is not None:
                    progress(len(indices))
        if features is None:
            raise ValueError("No DIRECT frames found")
        handle.create_dataset("indices", data=np.asarray(indices, dtype=np.int64))
        handle.attrs["extractor"] = json.dumps(getattr(extractor, "metadata", {"type": "custom"}))
        handle.attrs["extraction_seconds"] = time.perf_counter() - started


def _select(features, target, reference_count):
    from mlip_kit.al.samplers import DIRECTSampler
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    if (
        features.ndim != 2
        or not features.shape[1]
        or not np.isfinite(features).all()
        or not 0 <= reference_count < len(features)
        or type(target) is not int
        or target < 1
    ):
        raise ValueError("Invalid DIRECT feature matrix or selection count")
    scaled = StandardScaler().fit_transform(features)
    variance_ratios = []
    if len(features) < 2 or not np.any(scaled):
        reduced = scaled
    else:
        pca = PCA(svd_solver="full").fit(scaled)
        # Keep the variance weighting and Kaiser criterion used by this
        # recovery route. Use the first component if all are below the cutoff.
        count = max(1, int(np.count_nonzero(pca.explained_variance_ > 1)))
        variance_ratios = pca.explained_variance_ratio_[:count].tolist()
        reduced = pca.transform(scaled)[:, :count] * variance_ratios
    points = dict(enumerate(reduced))
    best, best_labels, best_radius = [], {}, 0.5
    # Fit references and candidates jointly. Reference-covered clusters never
    # supply a candidate, even when the requested budget cannot be filled.
    for radius in (0.5, 0.25, 0.125, 0.0625, 0.015625, 1e-7):
        result = DIRECTSampler(scaler="none", n_components=None, threshold=radius).select(points)
        labels = {int(key): value for key, value in result.all_weights_df["cluster_id"].items()}
        covered = {labels[index] for index in range(reference_count)}
        chosen = [int(key) for key in result.selected_ids if labels[int(key)] not in covered]
        if not best_labels or len(chosen) > len(best):
            best, best_labels, best_radius = chosen, labels, radius
        if len(best) >= target:
            break
    return best[:target], best_labels, best_radius, variance_ratios


def run(cache, output, n_samples, *, reference_count=0):
    import h5py

    started = time.perf_counter()
    with h5py.File(cache, "r") as handle:
        features, indices = handle["features"][:], handle["indices"][:]
        paths = json.loads(handle.attrs["sources"])
        sha256 = json.loads(handle.attrs["source_sha256"])
        extractor = json.loads(handle.attrs["extractor"])
        extraction_seconds = handle.attrs["extraction_seconds"]
    if len(paths) != len(sha256) or any(file_sha256(path) != digest for path, digest in zip(paths, sha256)):
        raise ValueError("DIRECT source trajectory changed")
    if (
        indices.shape != (len(features), 2)
        or len(set(map(tuple, indices))) != len(features)
        or np.any(indices < 0)
        or np.any(indices[:, 0] >= len(paths))
    ):
        raise ValueError("Invalid DIRECT frame identities")
    selected, labels, radius, ratios = _select(features, n_samples, reference_count)
    mapping = [
        {
            "source": paths[int(indices[row, 0])],
            "trajectory": int(indices[row, 0]),
            "frame": int(indices[row, 1]),
            "feature_row": int(row),
        }
        for row in selected
    ]
    output = Path(output)
    output.mkdir(parents=True)
    (output / "selected_indices.json").write_text(json.dumps(mapping, indent=2), encoding="utf8")
    return {
        "extractor": extractor,
        "selection": "joey_direct_centroid",
        "pca_method": "kaiser",
        "pca_weight": "explained_variance_ratio",
        "pca_explained_variance_ratio": ratios,
        "birch_threshold_used": radius,
        "n_clusters": len(set(labels.values())),
        "n_frames": len(features),
        "n_samples": len(mapping),
        "reference_count": reference_count,
        "feature_extraction_seconds": float(extraction_seconds),
        "sampling_seconds": time.perf_counter() - started,
    }

