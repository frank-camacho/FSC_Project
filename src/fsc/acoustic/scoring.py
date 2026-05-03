from __future__ import annotations

from pathlib import Path

import numpy as np

from fsc.utils.serialization import load_yaml

from .models import AudioObservation, KnownRunePrototype, relation_feature_names


def load_known_rune_prototypes(cards_dir: str | Path) -> list[KnownRunePrototype]:
    cards_path = Path(cards_dir)
    if not cards_path.exists():
        return []
    prototypes: list[KnownRunePrototype] = []
    for path in sorted(cards_path.glob("*.yaml")):
        payload = load_yaml(path)
        if payload:
            prototypes.append(KnownRunePrototype.from_dict(payload))
    return prototypes


def relation_match_score(observation: AudioObservation, prototype: KnownRunePrototype) -> float:
    if not prototype.relations_typical:
        return observation.relations.truth_ratio()
    matches = 0.0
    total = 0.0
    for name in relation_feature_names():
        if name not in prototype.relations_typical:
            continue
        total += 1.0
        expected = bool(prototype.relations_typical[name])
        if getattr(observation.relations, name) == expected:
            matches += 1.0
    return matches / total if total else observation.relations.truth_ratio()


def feature_expectation_score(observation: AudioObservation, prototype: KnownRunePrototype) -> float:
    expected = prototype.expected_features or {}
    if not expected:
        return 0.5
    score = 0.0
    total = 0.0
    for feature_name, target in expected.items():
        value = getattr(observation.continuous, feature_name, None)
        if value is None:
            continue
        total += 1.0
        if isinstance(target, str):
            discrete_value = getattr(observation.discrete, feature_name, None)
            score += 1.0 if discrete_value == target else 0.0
            continue
        tolerance = prototype.tolerances.get(feature_name, 1.0)
        score += max(0.0, 1.0 - abs(float(value) - float(target)) / max(tolerance, 1e-6))
    return score / total if total else 0.5


def compute_structure_score(
    observation: AudioObservation,
    config: dict,
    prototypes: list[KnownRunePrototype] | None = None,
) -> tuple[float, dict[str, float]]:
    weights = config["scores"]["structure_weights"]
    disc = config["discretization"]

    s_energy = float(
        np.clip(
            0.5 * min(1.0, observation.continuous.rms_energy / max(disc["energy_high"], 1e-6))
            + 0.5 * min(1.0, observation.continuous.peak_amplitude),
            0.0,
            1.0,
        )
    )

    temporal_components = [
        1.0 if observation.continuous.peak_count >= 1 else 0.0,
        min(1.0, observation.continuous.effective_duration / max(disc["duration_long"], 1e-6)),
        1.0 if observation.discrete.attack_class == "abrupt" or observation.discrete.peak_pattern_class == "sustained" else 0.3,
    ]
    s_temporal = float(np.mean(temporal_components))

    freq_presence = 1.0 if observation.continuous.dominant_frequency > 0 else 0.0
    freq_stability = 1.0 if observation.discrete.freq_stability_class == "stable" else 0.4
    freq_trend = 1.0 if observation.discrete.freq_trend_class in {"up", "down"} else 0.6
    s_frequency = float(np.mean([freq_presence, freq_stability, freq_trend]))

    periodicity = observation.continuous.periodicity_score
    pattern_bonus = 1.0 if observation.discrete.peak_pattern_class in {"double", "multiple", "sustained"} else 0.5
    s_pattern = float(np.clip(0.6 * periodicity + 0.4 * pattern_bonus, 0.0, 1.0))

    if prototypes:
        prototype_scores = [
            0.6 * relation_match_score(observation, prototype) + 0.4 * feature_expectation_score(observation, prototype)
            for prototype in prototypes
        ]
        s_relational = float(max(prototype_scores))
    else:
        s_relational = observation.relations.truth_ratio()

    subscores = {
        "energy": s_energy,
        "temporal": s_temporal,
        "frequency": s_frequency,
        "pattern": s_pattern,
        "relational": s_relational,
    }
    total = sum(weights.values()) or 1.0
    structure_score = sum(weights[name] * subscores[name] for name in subscores) / total
    return float(np.clip(structure_score, 0.0, 1.0)), subscores


def compute_decision(structure_score: float, confidence: float, config: dict) -> str:
    scores = config["scores"]
    if structure_score < scores["noise_threshold"]:
        return "noise"
    if structure_score >= scores["structure_threshold"] and confidence >= scores["class_threshold"]:
        return "known_rune"
    if structure_score >= scores["structure_threshold"]:
        return "proto_rune"
    return "structured_event"
