from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy import ndimage

from fsc.fluxtronics.field import FieldIntegrator
from fsc.fluxtronics.metrics import compute_field_metrics, summarize_dynamics
from fsc.fluxtronics.models import FieldConfig
from fsc.fluxtronics.primitives import rune_injection

from .fingerprints import build_fingerprint, downsample_state_to_matrix, fingerprint_attractor_id
from .models import EncodedPattern, ExperimentalFieldConfig, FidProfile, FieldExecutionResult


def to_field_config(config: ExperimentalFieldConfig, fid: FidProfile) -> FieldConfig:
    effective = replace(config)
    for key, value in fid.field_overrides.items():
        setattr(effective, key, value)
    return FieldConfig(
        width=effective.width,
        height=effective.height,
        frames=effective.frames,
        dt=effective.dt,
        alpha=effective.alpha,
        beta=effective.beta,
        gamma=effective.gamma,
        eta=effective.eta,
        nonlinearity=effective.nonlinearity,
        laplacian=effective.laplacian,
        boundary=effective.boundary,
        state_clip=effective.state_clip,
        metrics_active_threshold=effective.active_threshold,
    )


def run_field_dynamics(
    encoded: EncodedPattern,
    fid: FidProfile,
    config: ExperimentalFieldConfig,
    capture_frames: bool = False,
) -> FieldExecutionResult:
    field_config = to_field_config(config, fid)
    integrator = FieldIntegrator(field_config)
    state = (encoded.seed_state * 0.18).astype(np.float32)
    target_seed = transformed_seed(encoded.seed_state, fid.transform_mode)
    previous_state = None
    frame_metrics: list[dict[str, float]] = []
    frames: list[np.ndarray] = []

    for frame_index in range(field_config.frames):
        seed_component = config.seed_gain * (config.seed_decay**frame_index) * encoded.seed_state
        target_component = fid.target_gain * (fid.target_decay**frame_index) * target_seed
        injection = (seed_component + target_component).astype(np.float32)
        for event in encoded.events:
            injection += (fid.event_gain * rune_injection(event, frame_index, field_config.width, field_config.height)).astype(np.float32)
        state = integrator.step(state, injection)
        if fid.drift_x or fid.drift_y:
            drifted = np.roll(state, shift=(fid.drift_y, fid.drift_x), axis=(0, 1))
            state = ((1.0 - fid.transform_blend) * state + fid.transform_blend * drifted).astype(np.float32)
        frame_metrics.append(
            compute_field_metrics(
                state,
                previous_state,
                active_threshold=field_config.metrics_active_threshold,
                frame_index=frame_index,
            )
        )
        if capture_frames:
            frames.append(state.copy())
        previous_state = state.copy()

    summary = summarize_dynamics(frame_metrics, active_threshold=field_config.metrics_active_threshold)
    fingerprint = build_fingerprint(state, active_threshold=field_config.metrics_active_threshold)
    recent_deltas = [row["frame_delta"] for row in frame_metrics[-5:]] if frame_metrics else [1.0]
    stability_score = float(1.0 / (1.0 + 12.0 * np.mean(recent_deltas)))
    translated_matrix = downsample_state_to_matrix(state, encoded.target_shape)
    attractor_id = fingerprint_attractor_id(fingerprint)
    return FieldExecutionResult(
        final_state=state,
        translated_matrix=translated_matrix,
        fingerprint=fingerprint,
        attractor_id=attractor_id,
        stability_score=stability_score,
        metrics_summary=summary,
        frame_metrics=frame_metrics,
        frames=frames,
    )


def transformed_seed(seed_state: np.ndarray, transform_mode: str) -> np.ndarray:
    if transform_mode == "mirror_x":
        return np.fliplr(seed_state).astype(np.float32)
    if transform_mode == "mirror_y":
        return np.flipud(seed_state).astype(np.float32)
    if transform_mode == "rotate_cw":
        return np.rot90(seed_state, -1).astype(np.float32)
    if transform_mode == "compact_center":
        return compact_center_seed(seed_state)
    return seed_state.astype(np.float32)


def compact_center_seed(seed_state: np.ndarray) -> np.ndarray:
    blurred = ndimage.gaussian_filter(seed_state.astype(np.float32), sigma=1.4)
    reduced = ndimage.zoom(blurred, zoom=0.55, order=1)
    target = np.zeros_like(seed_state, dtype=np.float32)
    start_y = max((target.shape[0] - reduced.shape[0]) // 2, 0)
    start_x = max((target.shape[1] - reduced.shape[1]) // 2, 0)
    target[start_y : start_y + reduced.shape[0], start_x : start_x + reduced.shape[1]] = reduced
    center_y = target.shape[0] // 2
    center_x = target.shape[1] // 2
    mass = np.sum(target)
    if mass <= 1e-8:
        return target
    yy, xx = np.mgrid[0 : target.shape[0], 0 : target.shape[1]]
    cy = int(round(float(np.sum(yy * target) / mass)))
    cx = int(round(float(np.sum(xx * target) / mass)))
    shifted = np.roll(target, shift=(center_y - cy, center_x - cx), axis=(0, 1))
    peak = float(np.max(np.abs(shifted)))
    if peak > 1e-8:
        shifted = shifted / peak
    return shifted.astype(np.float32)
