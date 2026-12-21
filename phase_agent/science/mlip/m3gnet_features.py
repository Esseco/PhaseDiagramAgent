"""Load the bound formation-energy checkpoint through Joey's M3GNet featurizer."""

from contextlib import contextmanager
from pathlib import Path
from threading import RLock

import numpy as np

from phase_agent.science.mlip.direct_sampling import checkpoint_sha256

_RUNTIME_LOCK = RLock()


@contextmanager
def _legacy_ase_import():
    import ase.constraints as constraints
    from ase.filters import ExpCellFilter

    with _RUNTIME_LOCK:
        missing = not hasattr(constraints, "ExpCellFilter")
        if missing:
            constraints.ExpCellFilter = ExpCellFilter
        try:
            yield
        finally:
            if missing:
                del constraints.ExpCellFilter


@contextmanager
def _windows_neighbor_compat():
    import sys

    if sys.platform != "win32":
        yield
        return
    import m3gnet.graph._structure as graph_structure

    with _RUNTIME_LOCK:
        original = graph_structure.find_points_in_spheres

        def compatible(*args, **kwargs):
            kwargs["pbc"] = np.asarray(kwargs["pbc"], dtype=np.int64)
            return original(*args, **kwargs)

        graph_structure.find_points_in_spheres = compatible
        try:
            yield
        finally:
            graph_structure.find_points_in_spheres = original


class M3GNetEmbedding:
    def __init__(self, model_path):
        from mlip_kit.al.mlip_features import M3GNetFeaturizer

        path = Path(model_path).resolve(strict=True)
        digest = checkpoint_sha256(path)
        with _legacy_ase_import():
            from maml.describers import M3GNetStructure

            self.featurizer = M3GNetFeaturizer(
                describer=M3GNetStructure(model_path=str(path))
            )
        self.metadata = {
            "type": "m3gnet_structure",
            "model_path": str(path),
            "model_sha256": digest,
            "source": "maml.M3GNetStructure",
        }
        self._weights_checked = False

    @property
    def model(self):
        return self.featurizer.describer.describer_model

    def __call__(self, atoms):
        result = self._describe(atoms)
        if not self._weights_checked:
            # The feature extractor does not build the prediction head. Require
            # all weights used by the descriptor to match the bound checkpoint.
            status = self.model.load_weights(str(Path(self.metadata["model_path"]) / "m3gnet"))
            status.assert_existing_objects_matched()
            status.expect_partial()
            self._weights_checked = True
            result = self._describe(atoms)
        return result

    def _describe(self, atoms):
        with _windows_neighbor_compat():
            try:
                if len(atoms) == 1:
                    # Joey normalizes a flat descriptor into a single row.
                    # Only an original row from the model counts as readout.
                    from pymatgen.io.ase import AseAtomsAdaptor

                    values = np.asarray(self.featurizer.describer.transform_one(
                        AseAtomsAdaptor.get_structure(atoms)
                    ))
                else:
                    values = self.featurizer.extract_atomic(atoms)
                if values.ndim == 2 and values.shape[0] == len(atoms):
                    raise ValueError("per-atom readout")
                return values.reshape(-1)
            except ValueError as error:
                if "inhomogeneous" not in str(error) and "per-atom readout" not in str(error):
                    raise
                # Some M3GNet versions return the graph at maml's readout
                # layer. Recover the same mean-pooled node embedding used for
                # the historical feature-distance threshold.
                self.metadata["descriptor"] = "mean_pooled_node_features"
                return self._mean_pooled_nodes(atoms)

    def _mean_pooled_nodes(self, atoms):
        from m3gnet.graph import Index, tf_compute_distance_angle
        from m3gnet.layers import polynomial
        from pymatgen.io.ase import AseAtomsAdaptor

        model = self.model
        structure = AseAtomsAdaptor.get_structure(atoms)
        graph = tf_compute_distance_angle(model.graph_converter.convert(structure).as_list())
        basis = model.basis_expansion(graph)
        cutoff = polynomial(graph[Index.BONDS], model.threebody_cutoff)
        graph = model.feature_adjust(model.featurizer(graph))
        for interaction, layer in zip(model.three_interactions, model.graph_layers):
            graph = layer(interaction(graph, basis, cutoff))
        nodes = np.asarray(graph[Index.ATOMS], dtype=float)
        if nodes.ndim != 2:
            raise ValueError("M3GNet node features are not a two-dimensional matrix")
        return nodes.mean(axis=0)

