from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .compiler import ACCUMULATOR_Y, SLOT_COUNT, SLOT_PITCH, SLOT_X0
from .result_dictionary import state_to_fingerprint


def translate_final_state(final_state: np.ndarray, result_dictionary: dict[str, Any], operator: str | None = None) -> dict[str, Any]:
    if operator in {"+", "-", "add", "sub"}:
        arithmetic_payload = translate_arithmetic_state(final_state, operator=operator)
        if arithmetic_payload["confidence"] >= 0.45:
            return arithmetic_payload
    fingerprint = state_to_fingerprint(final_state)
    distances: dict[str, float] = {}
    prototypes = _select_prototypes(result_dictionary, operator)
    if not prototypes:
        raise ValueError("Result dictionary does not contain prototypes.")
    for prototype in prototypes:
        prototype_vector = np.asarray(prototype["prototype_state"]["data"], dtype=float)
        distances[prototype["result_id"]] = float(np.linalg.norm(fingerprint - prototype_vector))
    ordered = sorted(distances.items(), key=lambda item: item[1])
    best_id, best_distance = ordered[0]
    weights = 1.0 / np.maximum(np.asarray([distance for _, distance in ordered], dtype=float), 1e-6)
    probabilities_raw = weights / np.sum(weights)
    probabilities = {result_id: float(probability) for (result_id, _), probability in zip(ordered, probabilities_raw, strict=False)}
    best_prototype = next(item for item in prototypes if item["result_id"] == best_id)
    return {
        "predicted_value": int(best_prototype["value"]),
        "result_id": best_id,
        "detected_output_state": best_id,
        "confidence": probabilities[best_id],
        "best_distance": best_distance,
        "distances": distances,
        "probabilities": probabilities,
        "fingerprint_shape": [12, 12],
        "fingerprint": [float(item) for item in fingerprint],
        "operator": operator,
    }


def translate_final_state_path(final_state_path: str | Path, result_dictionary: dict[str, Any], operator: str | None = None) -> dict[str, Any]:
    final_state = np.load(Path(final_state_path))
    return translate_final_state(final_state, result_dictionary, operator=operator)


def _select_prototypes(result_dictionary: dict[str, Any], operator: str | None) -> list[dict[str, Any]]:
    if operator is None:
        return result_dictionary.get("result_prototypes", [])
    normalized = {
        "+": "add",
        "-": "sub",
        "*": "mul",
        "/": "div",
        "add": "add",
        "sub": "sub",
        "mul": "mul",
        "div": "div",
    }.get(operator, operator)
    operator_prototypes = result_dictionary.get("operator_prototypes", {})
    selected = operator_prototypes.get(normalized, [])
    return selected if selected else result_dictionary.get("result_prototypes", [])


def translate_arithmetic_state(
    final_state: np.ndarray,
    *,
    operator: str | None = None,
    slot_x0: float = SLOT_X0,
    slot_pitch: float = SLOT_PITCH,
    slot_count: int = SLOT_COUNT,
    lane_y: float = ACCUMULATOR_Y,
) -> dict[str, Any]:
    profile = slot_activity_profile(final_state, slot_x0=slot_x0, slot_pitch=slot_pitch, slot_count=slot_count, lane_y=lane_y)
    positive_profile = np.maximum(profile, 0.0)
    peak = float(np.max(positive_profile)) if len(positive_profile) else 0.0
    threshold = max(0.05, peak * 0.28)
    active_mask = positive_profile >= threshold
    predicted_value = contiguous_prefix_count(active_mask)
    active_values = positive_profile[:predicted_value] if predicted_value > 0 else np.asarray([], dtype=float)
    inactive_values = positive_profile[predicted_value:] if predicted_value < len(positive_profile) else np.asarray([], dtype=float)
    active_mean = float(np.mean(active_values)) if active_values.size else 0.0
    inactive_mean = float(np.max(inactive_values)) if inactive_values.size else 0.0
    confidence = float(np.clip((active_mean - inactive_mean) / max(peak, 1e-6), 0.0, 1.0)) if peak > 1e-6 else 1.0
    return {
        "predicted_value": int(predicted_value),
        "result_id": f"R_RES_{predicted_value}",
        "detected_output_state": f"R_RES_{predicted_value}",
        "confidence": confidence,
        "best_distance": float(1.0 - confidence),
        "distances": {},
        "probabilities": {f"R_RES_{predicted_value}": confidence},
        "fingerprint_shape": [12, 12],
        "fingerprint": [float(item) for item in state_to_fingerprint(final_state)],
        "operator": operator,
        "slot_profile": [float(item) for item in profile],
        "slot_threshold": threshold,
        "slot_activity_mask": [bool(item) for item in active_mask],
    }


def slot_activity_profile(
    final_state: np.ndarray,
    *,
    slot_x0: float,
    slot_pitch: float,
    slot_count: int,
    lane_y: float,
) -> np.ndarray:
    profile = []
    lane = int(round(lane_y))
    for index in range(slot_count):
        center_x = int(round(slot_x0 + index * slot_pitch))
        y0 = max(0, lane - 3)
        y1 = min(final_state.shape[0], lane + 4)
        x0 = max(0, center_x - 3)
        x1 = min(final_state.shape[1], center_x + 4)
        patch = final_state[y0:y1, x0:x1]
        profile.append(float(np.mean(patch)))
    return np.asarray(profile, dtype=float)


def contiguous_prefix_count(active_mask: np.ndarray) -> int:
    count = 0
    for is_active in active_mask:
        if not bool(is_active):
            break
        count += 1
    return count
