from pathlib import Path
import pytest
from phase_agent.analysis.feedback.dft_comparison_tables import build_comparison_tables
from phase_agent.analysis.feedback.dft_parity_plots import export_parity_plots
from tests.test_dft_comparison_csv import add_result


def tables():
    state = {}
    add_result(state)
    return build_comparison_tables(state["dft_dataset_records"], state["dft_mlip_comparisons"], round_name="round")


def test_parity_metrics_components_cache_and_change(tmp_path):
    energy, force = tables()
    result = export_parity_plots(energy, force, tmp_path, "epoch0 (m1)")
    assert result["status"] == "completed"
    assert result["metrics"]["energy"]["mae"] == 500
    assert result["metrics"]["energy"]["rmse"] == 500
    assert result["metrics"]["energy"]["rmse_unit"] == "meV/atom"
    assert result["metrics"]["force"]["points"] == 6
    assert result["metrics"]["force"]["rmse"] == pytest.approx(200)
    assert result["metrics"]["force"]["rmse_unit"] == "meV/Å"
    path = Path(result["files"]["energy_png"])
    modified = path.stat().st_mtime_ns
    assert export_parity_plots(energy, force, tmp_path, "epoch0 (m1)") == result
    assert path.stat().st_mtime_ns == modified
    energy[0]["mlip_energy_eV_per_atom"] += .1
    assert export_parity_plots(energy, force, tmp_path, "epoch0 (m1)")["fingerprint"] != result["fingerprint"]


def test_no_pairs_are_not_presented_as_zero_error(tmp_path):
    result = export_parity_plots([], [], tmp_path, "epoch0")
    assert result["status"] == "unavailable"
    assert not list(tmp_path.glob("*.png"))


def test_near_zero_force_is_warning_not_data_exclusion(tmp_path):
    energy, force = tables()
    for row in force:
        row["mlip_force_eV_per_A"] = 0
    result = export_parity_plots(energy, force, tmp_path, "epoch0")
    assert result["metrics"]["force"]["points"] == 6
    assert result["diagnostics"]["force_rms_ratio"] == 0
    assert result["diagnostics"]["warning"]


def test_path_change_reuses_plots(tmp_path):
    import shutil
    energy, force = tables()
    energy[0]["structure_path"] = "old/input.vasp"
    old = tmp_path / "old"
    result = export_parity_plots(energy, force, old, "epoch0")
    new = tmp_path / "new"
    shutil.move(str(old), str(new))
    energy[0]["structure_path"] = "new/input.vasp"
    path = new / "energy_parity.png"
    before = path.stat().st_mtime_ns
    reused = export_parity_plots(energy, force, new, "epoch0")
    assert reused["fingerprint"] == result["fingerprint"]
    assert Path(reused["files"]["energy_png"]) == path
    assert path.stat().st_mtime_ns == before


def test_publication_failure_does_not_crash_or_overwrite(tmp_path, monkeypatch):
    from phase_agent.analysis.feedback import export_dft_products as publisher
    from matplotlib.figure import Figure
    original = Figure.savefig

    def memory_only(self, destination, **kwargs):
        assert hasattr(destination, "write")
        return original(self, destination, **kwargs)

    monkeypatch.setattr(Figure, "savefig", memory_only)
    path = tmp_path / "energy_parity.png"
    path.write_bytes(b"original")

    def denied(*args):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(publisher, "_publish_bytes", denied)
    energy, force = tables()
    report = export_parity_plots(energy, force, tmp_path, "epoch0")
    assert report["status"] == "unavailable"
    assert "发布失败" in report["reason"]
    assert path.read_bytes() == b"original"


def test_filtered_old_plot_is_archived_before_replacement(tmp_path):
    from phase_agent.analysis.feedback.dft_parity_plots import archive_filtered_parity

    root = tmp_path / "analysis_outputs"
    folder = root / "epoch1" / "KFold_Error" / "job"
    folder.mkdir(parents=True)
    (folder / "energy_parity.png").write_bytes(b"old-energy")
    (folder / "force_parity.png").write_bytes(b"old-force")
    (folder / "parity_metrics.json").write_text('{"fingerprint": "old"}', encoding="utf8")
    archive_filtered_parity(root, folder, [], [], "new")
    archives = list((root / "history" / "filtered_parity").iterdir())
    assert len(archives) == 1
    assert (archives[0] / "energy_parity.png").read_bytes() == b"old-energy"
    assert (archives[0] / "force_parity.png").read_bytes() == b"old-force"
    assert not (folder / "energy_parity.png").exists()


def test_new_parity_plots_only_publish_png(tmp_path):
    energy, force = tables()
    report = export_parity_plots(energy, force, tmp_path, "epoch0")
    assert set(report["files"]) == {"energy_png", "force_png"}
    assert not list(tmp_path.glob("*.pdf"))
    assert not list(tmp_path.glob("*.svg"))


@pytest.mark.parametrize("scale", [1, 100])
def test_signed_residual_panels_and_symmetric_limits(tmp_path, monkeypatch, scale):
    import numpy as np
    from matplotlib.figure import Figure

    energy, force = tables()
    energy[0]["mlip_energy_eV_per_atom"] = energy[0]["dft_energy_eV_per_atom"] - 0.002 * scale
    for row in force:
        row["mlip_force_eV_per_A"] = row["dft_force_eV_per_A"] + 0.02 * scale
    checked = []

    def inspect(self, destination, **kwargs):
        self.canvas.draw()
        top, bottom = self.axes
        floor, delta = [(5, -2), (50, 20)][len(checked)]
        assert top.get_shared_x_axes().joined(top, bottom)
        np.testing.assert_allclose(top.get_yticks(), bottom.get_xticks())
        for axis in (top.yaxis, bottom.xaxis):
            lo, hi = axis.get_view_interval()
            assert sum(lo <= tick <= hi for tick in axis.get_majorticklocs()) >= 5
        assert top.bbox.width == pytest.approx(bottom.bbox.width)
        assert top.bbox.height == pytest.approx(3 * bottom.bbox.height)
        assert len(bottom.collections) == len(bottom.lines) == 1
        np.testing.assert_allclose(bottom.lines[0].get_ydata(), 0)
        x, residual = bottom.collections[0].get_offsets().T
        np.testing.assert_allclose(x, top.collections[0].get_offsets()[:, 0])
        np.testing.assert_allclose(residual, delta * scale)
        bound = max(floor, 1.1 * abs(delta * scale))
        assert bottom.get_ylim() == pytest.approx((-bound, bound))
        ticks = [tick for tick in bottom.get_yticks() if -bound <= tick <= bound]
        assert len(ticks) == 3
        assert ticks == pytest.approx([-ticks[-1], 0, ticks[-1]])
        checked.append(floor)
        destination.write(b"preview")

    monkeypatch.setattr(Figure, "savefig", inspect)
    export_parity_plots(energy, force, tmp_path, "epoch0")
    assert checked == [5, 50]
