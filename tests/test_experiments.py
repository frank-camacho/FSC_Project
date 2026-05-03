from __future__ import annotations

from pathlib import Path

from fsc.fluxtronics.experiment_runner import limited_parameter_grid
from fsc.fluxtronics.global_summary import GlobalSummaryStore


def test_global_summary_appends_rows(tmp_path: Path) -> None:
    store = GlobalSummaryStore(tmp_path)
    first = {
        "run_id": "RUN_001",
        "timestamp": "2026-03-17T00:00:00+00:00",
        "program_id": "P_TEST",
        "field_parameters": {"alpha": 0.8, "beta": 0.1, "gamma": 0.2, "eta": 4.0, "nonlinearity": "cubic"},
        "primary_event": {"type": "R_IMP", "amplitude": 2.0, "sigma": 3.0, "frequency": None},
        "events": [{"type": "R_IMP"}],
        "metrics": {"peak_frame": 4, "peak_abs": 5.0, "max_spatial_contrast": 0.2, "max_variance": 1.0, "max_active_regions": 1, "mean_frame_delta": 0.1, "time_to_dissipation": 12, "time_to_stabilization": 4, "is_finite": True},
        "visual_outputs": {"gif_path": "outputs/run_test/animation.gif", "frames_dir": "outputs/run_test/frames"},
        "output_dir": "outputs/run_test",
    }
    second = dict(first)
    second["run_id"] = "RUN_002"
    store.append(first)
    store.append(second)
    rows = store.load()
    assert len(rows) == 2
    assert store.csv_path.exists()


def test_limited_parameter_grid_respects_max_runs() -> None:
    grid = limited_parameter_grid(
        {
            "alpha": [0.7, 0.8, 0.9],
            "beta": [0.08, 0.1, 0.12],
            "eta": [2.0, 4.0, 6.0],
        },
        max_runs=5,
    )
    assert len(grid) <= 5
    assert all("alpha" in row and "beta" in row and "eta" in row for row in grid)
