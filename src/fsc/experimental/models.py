from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fsc.fluxtronics.models import FluxEvent


@dataclass(slots=True)
class ExperimentalFieldConfig:
    width: int = 40
    height: int = 40
    frames: int = 28
    dt: float = 1.0
    alpha: float = 0.9
    beta: float = 0.12
    gamma: float = 0.1
    eta: float = 1.25
    nonlinearity: str = "tanh"
    laplacian: str = "moore"
    boundary: str = "clamp"
    state_clip: float | None = 8.0
    active_threshold: float = 0.18
    seed_gain: float = 1.2
    seed_decay: float = 0.94


@dataclass(slots=True)
class AudibleAudioConfig:
    base_frequency: float = 220.0
    modulation_frequency: float = 6.0
    frequency_mapping: dict[str, float] = field(default_factory=dict)
    amplitude: float = 0.24
    duration: float = 0.35
    sample_rate: int = 16000
    input_device: str | int | None = None
    output_device: str | int | None = None
    simulation_mode: bool = False
    audible_wave_mode: bool = True
    loopback_capture_mode: bool = False
    mic_capture_mode: bool = False
    loopback_enabled: bool = False
    mic_capture_enabled: bool = False
    echo_diagnostics_enabled: bool = True
    inter_tone_gap: float = 0.05
    monitor_microphone: bool = False
    tone_test_frequencies: list[float] = field(default_factory=lambda: [220.0, 440.0, 880.0])
    audio_test_duration: float = 0.8


@dataclass(slots=True)
class TranslatorConfidenceConfig:
    translator_confidence_mode: str = "hybrid_margin_softmax"
    confidence_temperature: float = 0.2
    similarity_floor: float = 0.82
    margin_reference: float = 0.08
    low_margin_threshold: float = 0.02
    low_stability_threshold: float = 0.2
    low_quality_threshold: float = 0.35


@dataclass(slots=True)
class RuneProfile:
    rune_id: str
    classical_label: str
    canonical_matrix: list[list[int]]
    classical_vector: list[float]
    aliases: tuple[str, ...]
    frequency_ratio: float
    default_amplitude: float = 0.9
    default_sigma: float = 2.2


@dataclass(slots=True)
class FidProfile:
    fid_id: str
    description: str
    transform_mode: str
    field_overrides: dict[str, Any] = field(default_factory=dict)
    target_gain: float = 0.65
    target_decay: float = 0.96
    event_gain: float = 1.0
    drift_x: int = 0
    drift_y: int = 0
    transform_blend: float = 0.0


@dataclass(slots=True)
class EncodedPattern:
    input_type: str
    classical_payload: dict[str, Any]
    rune_sequence: list[str]
    fid_id: str
    input_matrix: np.ndarray
    seed_state: np.ndarray
    target_shape: tuple[int, int]
    events: list[FluxEvent]
    classical_vector: list[float]
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class FieldFingerprint:
    vector: list[float]
    binary_map: list[list[int]]
    energy: float
    active_fraction: float
    centroid_x: float
    centroid_y: float
    symmetry_horizontal: float
    symmetry_vertical: float
    polarity: float


@dataclass(slots=True)
class FieldExecutionResult:
    final_state: np.ndarray
    translated_matrix: list[list[int]]
    fingerprint: FieldFingerprint
    attractor_id: str
    stability_score: float
    metrics_summary: dict[str, Any]
    frame_metrics: list[dict[str, Any]]
    frames: list[np.ndarray] = field(default_factory=list)


@dataclass(slots=True)
class AudioToneEvent:
    rune_id: str
    frequency_hz: float
    start_time: float
    duration: float
    amplitude: float
    pattern_label: str
