from __future__ import annotations

from pathlib import Path

from fsc.fluxtronics.rune_phase_boundary import analyze_rune_phase_boundary
from fsc.utils.serialization import dump_json


def _run_entry(
    run_id: str,
    rune_id: str,
    event_type: str,
    vector: list[float],
    amplitude: float,
    sigma: float,
    duration: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> dict:
    return {
        "run_id": run_id,
        "rune_id": rune_id,
        "primary_event_type": event_type,
        "feature_vector": vector,
        "primary_event": {
            "amplitude": amplitude,
            "sigma": sigma,
            "duration": duration,
            "frequency": None,
        },
        "field_parameters": {
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "eta": 4.0,
            "nonlinearity": "cubic",
        },
        "pca": [vector[0], vector[1]],
        "output_dir": f"outputs/{run_id}",
        "gif_path": f"outputs/{run_id}/animation.gif",
    }


def test_analyze_rune_phase_boundary_creates_summary_and_plot(tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    dictionary = {
        "feature_names": [
            "max_variance",
            "max_spatial_contrast",
            "max_active_regions",
            "mean_frame_delta",
            "time_to_dissipation",
            "time_to_stabilization",
        ],
        "runes": [
            {
                "rune_id": "RUNA_001",
                "centroid": {
                    "max_variance": 1.0,
                    "max_spatial_contrast": 0.1,
                    "max_active_regions": 2.0,
                    "mean_frame_delta": 0.05,
                    "time_to_dissipation": 10.0,
                    "time_to_stabilization": 4.0,
                },
            },
            {
                "rune_id": "RUNA_002",
                "centroid": {
                    "max_variance": 8.0,
                    "max_spatial_contrast": 0.8,
                    "max_active_regions": 9.0,
                    "mean_frame_delta": 0.35,
                    "time_to_dissipation": 60.0,
                    "time_to_stabilization": 12.0,
                },
            },
        ],
        "runs": [
            _run_entry("RUN_001", "RUNA_001", "R_IMP", [0.9, 0.09, 2.0, 0.04, 9.0, 4.0], 1.0, 2.8, 1, 0.78, 0.09, 0.24),
            _run_entry("RUN_002", "RUNA_001", "R_IMP", [1.1, 0.1, 2.0, 0.05, 11.0, 4.0], 1.2, 3.0, 1, 0.78, 0.09, 0.24),
            _run_entry("RUN_003", "RUNA_001", "R_OSC", [4.2, 0.42, 5.0, 0.18, 35.0, 8.0], 2.2, 4.0, 48, 0.8, 0.08, 0.28),
            _run_entry("RUN_004", "RUNA_002", "R_OSC", [7.8, 0.78, 8.0, 0.34, 59.0, 12.0], 2.8, 4.1, 60, 0.8, 0.08, 0.28),
            _run_entry("RUN_005", "RUNA_002", "R_OSC", [8.2, 0.84, 9.0, 0.36, 61.0, 12.0], 2.9, 4.2, 60, 0.8, 0.08, 0.28),
            _run_entry("RUN_006", "RUNA_002", "R_OSC", [15.0, 1.6, 15.0, 0.8, 120.0, 25.0], 4.5, 5.0, 80, 0.82, 0.08, 0.3),
        ],
    }
    dump_json(outputs / "rune_dictionary.json", dictionary)

    result = analyze_rune_phase_boundary(tmp_path, boundary_quantile=0.34)

    assert (outputs / "rune_phase_boundary.json").exists()
    assert (outputs / "rune_phase_boundary_pca.png").exists()
    assert result["summary"]["total_runs"] == 6
    assert result["summary"]["frontier_count"] >= 1
    assert result["outlier_detection"]["outlier_count"] >= 1
    assert all("cluster_probs" in row and "parameters" in row for row in result["frontier_runs"])
