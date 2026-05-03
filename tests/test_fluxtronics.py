from __future__ import annotations

import numpy as np

from fsc.fluxtronics.field import FieldIntegrator, laplacian_2d
from fsc.fluxtronics.metrics import summarize_dynamics
from fsc.fluxtronics.models import FieldConfig, RenderConfig
from fsc.fluxtronics.program import load_program
from fsc.fluxtronics.renderer import resolve_global_stats
from fsc.fluxtronics.translator import ProgramTranslator


def test_laplacian_shape_matches_state() -> None:
    state = np.zeros((8, 8), dtype=np.float32)
    state[4, 4] = 1.0
    lap = laplacian_2d(state, "von_neumann", "clamp")
    assert lap.shape == state.shape
    assert lap[4, 4] < 0


def test_program_translator_produces_nonzero_injection_for_fid() -> None:
    program = load_program("C:/FSC_Project/assets/programs/case_e_fid_imp_sus.yaml")
    translator = ProgramTranslator("C:/FSC_Project")
    injection = translator.injection_map(program, 10)
    assert injection.shape == (program.field.height, program.field.width)
    assert float(np.max(injection)) > 0.0


def test_field_integrator_changes_state_with_injection() -> None:
    config = FieldConfig(
        width=16,
        height=16,
        frames=10,
        dt=1.0,
        alpha=0.94,
        beta=0.16,
        gamma=0.08,
        eta=1.0,
        nonlinearity="tanh",
        laplacian="von_neumann",
        boundary="clamp",
    )
    integrator = FieldIntegrator(config)
    state = integrator.initial_state()
    injection = np.zeros((16, 16), dtype=np.float32)
    injection[8, 8] = 1.0
    next_state = integrator.step(state, injection)
    assert float(np.sum(next_state)) > 0.0


def test_render_stats_include_percentiles() -> None:
    config = RenderConfig(
        colormap="viridis",
        normalize_mode="percentile_clip",
        fps=20,
        auto_scale=True,
        percentile_low=5.0,
        percentile_high=95.0,
    )
    states = [np.zeros((4, 4), dtype=np.float32), np.ones((4, 4), dtype=np.float32)]
    stats = resolve_global_stats(states, config)
    assert "percentile_low" in stats
    assert "percentile_high" in stats


def test_dynamics_summary_reports_peak() -> None:
    metrics = [
        {"frame": 0, "max": 0.0, "min": 0.0, "variance": 0.0, "spatial_contrast": 0.0, "frame_delta": 0.0, "active_regions": 0},
        {"frame": 1, "max": 2.0, "min": 0.0, "variance": 0.2, "spatial_contrast": 0.1, "frame_delta": 0.2, "active_regions": 1},
        {"frame": 2, "max": 0.1, "min": 0.0, "variance": 0.01, "spatial_contrast": 0.01, "frame_delta": 0.001, "active_regions": 0},
        {"frame": 3, "max": 0.08, "min": 0.0, "variance": 0.008, "spatial_contrast": 0.008, "frame_delta": 0.0005, "active_regions": 0},
        {"frame": 4, "max": 0.05, "min": 0.0, "variance": 0.005, "spatial_contrast": 0.006, "frame_delta": 0.0003, "active_regions": 0},
        {"frame": 5, "max": 0.04, "min": 0.0, "variance": 0.004, "spatial_contrast": 0.004, "frame_delta": 0.0002, "active_regions": 0},
        {"frame": 6, "max": 0.03, "min": 0.0, "variance": 0.003, "spatial_contrast": 0.003, "frame_delta": 0.0002, "active_regions": 0},
    ]
    summary = summarize_dynamics(metrics, active_threshold=0.2)
    assert summary["peak_frame"] == 1
    assert summary["peak_abs"] == 2.0
