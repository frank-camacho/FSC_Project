from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np


@dataclass(slots=True)
class WindowMetadata:
    observation_id: str
    timestamp: str
    source_type: str
    source_name: str
    sample_rate: int
    window_start: float
    window_end: float
    known_label: str | None = None


@dataclass(slots=True)
class ContinuousFeatures:
    rms_energy: float
    peak_amplitude: float
    crest_factor: float
    zero_crossing_rate: float
    dominant_frequency: float
    spectral_centroid: float
    spectral_bandwidth: float
    spectral_rolloff: float
    spectral_flatness: float
    effective_duration: float
    energy_slope: float
    frequency_slope: float
    peak_count: float
    peak_interval: float
    energy_stability: float
    frequency_stability: float
    periodicity_score: float

    def to_vector(self) -> np.ndarray:
        return np.asarray([getattr(self, name) for name in continuous_feature_names()], dtype=float)


@dataclass(slots=True)
class DiscreteFeatures:
    energy_level: str
    duration_class: str
    attack_class: str
    freq_stability_class: str
    energy_stability_class: str
    freq_trend_class: str
    spectrum_width_class: str
    peak_pattern_class: str
    periodicity_class: str


@dataclass(slots=True)
class RelationalFeatures:
    peak_gt_rms: bool
    sustained_energy: bool
    abrupt_attack: bool
    stable_frequency: bool
    rising_frequency: bool
    double_pulse_detected: bool
    oscillation_detected: bool
    monotonic_energy_increase: bool
    monotonic_frequency_increase: bool
    internal_repetition_detected: bool

    def truth_ratio(self) -> float:
        flags = [int(getattr(self, name)) for name in relation_feature_names()]
        return float(sum(flags) / max(len(flags), 1))


@dataclass(slots=True)
class RuneTranslationResult:
    structure_score: float
    novelty_score: float
    predicted_class: str
    confidence: float
    distance: float
    final_decision: str
    structure_subscores: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class AudioObservation:
    metadata: WindowMetadata
    continuous: ContinuousFeatures
    discrete: DiscreteFeatures
    relations: RelationalFeatures
    translator: RuneTranslationResult | None = None
    raw_reference: str | None = None

    def to_flat_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            **asdict(self.metadata),
            **asdict(self.continuous),
            **asdict(self.discrete),
            **asdict(self.relations),
            "raw_reference": self.raw_reference,
        }
        if self.translator is not None:
            payload.update(
                {
                    "structure_score": self.translator.structure_score,
                    "novelty_score": self.translator.novelty_score,
                    "predicted_class": self.translator.predicted_class,
                    "confidence": self.translator.confidence,
                    "distance": self.translator.distance,
                    "final_decision": self.translator.final_decision,
                    "structure_subscores": self.translator.structure_subscores,
                }
            )
        return payload

    def feature_vector(self) -> np.ndarray:
        return self.continuous.to_vector()


@dataclass(slots=True)
class KnownRunePrototype:
    rune_id: str
    name: str
    description: str
    modality: str
    typical_window: float
    expected_features: dict[str, Any]
    relations_typical: dict[str, Any]
    tolerances: dict[str, float]
    examples: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "KnownRunePrototype":
        return cls(
            rune_id=payload["rune_id"],
            name=payload.get("name", payload["rune_id"]),
            description=payload.get("description", ""),
            modality=payload.get("modality", "audio"),
            typical_window=float(payload.get("typical_window", 0.0)),
            expected_features=payload.get("expected_features", {}),
            relations_typical=payload.get("relations_typical", {}),
            tolerances=payload.get("tolerances", {}),
            examples=payload.get("examples", []),
        )


def continuous_feature_names() -> list[str]:
    return [field.name for field in fields(ContinuousFeatures)]


def relation_feature_names() -> list[str]:
    return [field.name for field in fields(RelationalFeatures)]
