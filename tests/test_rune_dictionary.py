from __future__ import annotations

from pathlib import Path

from fsc.fluxtronics.rune_dictionary import build_rune_dictionary
from fsc.utils.serialization import dump_json


def _make_row(
    run_id: str,
    rune_type: str,
    output_dir: Path,
    variance: float,
    contrast: float,
    regions: int,
    delta: float,
    dissipation: int | None,
    stabilization: int | None,
) -> dict:
    return {
        "run_id": run_id,
        "timestamp": "2026-03-17T00:00:00+00:00",
        "program_id": f"P_{run_id}",
        "output_dir": str(output_dir),
        "field_parameters": {
            "alpha": 0.8,
            "beta": 0.1,
            "gamma": 0.22,
            "eta": 4.0,
            "nonlinearity": "cubic",
        },
        "primary_event": {
            "type": rune_type,
            "entity_type": "rune",
            "amplitude": 1.5,
            "sigma": 3.0,
            "frequency": None,
            "duration": 1,
        },
        "events": [
            {
                "type": rune_type,
                "entity_type": "rune",
                "amplitude": 1.5,
                "sigma": 3.0,
                "frequency": None,
                "duration": 1,
            }
        ],
        "metrics": {
            "max_variance": variance,
            "max_spatial_contrast": contrast,
            "max_active_regions": regions,
            "mean_frame_delta": delta,
            "time_to_dissipation": dissipation,
            "time_to_stabilization": stabilization,
            "is_finite": True,
        },
        "visual_outputs": {
            "gif_path": str(output_dir / "animation.gif"),
            "frames_dir": str(output_dir / "frames"),
        },
    }


def test_build_rune_dictionary_creates_clusters_and_plot(tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    rows = [
        _make_row("RUN_001", "R_IMP", outputs / "run_001", 0.9, 0.11, 1, 0.02, 10, 3),
        _make_row("RUN_002", "R_IMP", outputs / "run_002", 1.0, 0.12, 1, 0.03, 11, 4),
        _make_row("RUN_003", "R_IMP", outputs / "run_003", 1.1, 0.13, 2, 0.02, 12, 4),
        _make_row("RUN_004", "R_SUS", outputs / "run_004", 8.5, 0.8, 7, 0.28, 60, 15),
        _make_row("RUN_005", "R_SUS", outputs / "run_005", 8.8, 0.82, 8, 0.3, 62, 16),
        _make_row("RUN_006", "R_SUS", outputs / "run_006", 9.0, 0.85, 7, 0.29, None, 17),
        {
            **_make_row("RUN_007", "R_IMP", outputs / "run_007", 4.0, 0.4, 3, 0.12, 20, 8),
            "events": [
                {"type": "R_IMP", "entity_type": "rune"},
                {"type": "R_SUS", "entity_type": "rune"},
            ],
        },
    ]
    dump_json(outputs / "global_summary.json", rows)

    result = build_rune_dictionary(tmp_path)

    assert (outputs / "rune_dictionary.json").exists()
    assert (outputs / "rune_dictionary_pca.png").exists()
    assert result["scope"]["used_run_count"] == 6
    assert len(result["runs"]) == 6
    assert len({run["rune_id"] for run in result["runs"]}) == 2
    assert all(len(run["feature_vector"]) == 6 for run in result["runs"])
    assert all("centroid" in cluster for cluster in result["runes"])
