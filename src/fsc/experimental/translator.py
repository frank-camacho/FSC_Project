from __future__ import annotations

from typing import Any

import numpy as np

from .encoders import encode_classical_input
from .field_core import run_field_dynamics
from .fingerprints import matrix_similarity
from .models import EncodedPattern, ExperimentalFieldConfig, FidProfile, RuneProfile, TranslatorConfidenceConfig
from .prototype_resolver import PrototypeResolver


class DynamicTranslator:
    def __init__(
        self,
        field_config: ExperimentalFieldConfig,
        rune_library: dict[str, RuneProfile],
        fid_library: dict[str, FidProfile],
        confidence_config: TranslatorConfidenceConfig | None = None,
    ) -> None:
        self.field_config = field_config
        self.rune_library = rune_library
        self.fid_library = fid_library
        self.confidence_config = confidence_config or TranslatorConfidenceConfig()
        self.prototype_resolver = PrototypeResolver(field_config, rune_library, fid_library)

    def translate(
        self,
        input_payload: list[list[int | float]] | list[str],
        input_type: str,
        fid_id: str,
        output_mode: str,
    ) -> dict[str, Any]:
        encoded = encode_classical_input(input_payload, input_type, self.field_config, self.rune_library, fid_id)
        execution = run_field_dynamics(encoded, self.fid_library[fid_id], self.field_config, capture_frames=True)
        rune_scores = self.prototype_resolver.match_runes(execution, fid_id)
        best = rune_scores[0]
        confidence_details = calibrate_translation_confidence(rune_scores, execution, self.confidence_config)
        second = confidence_details["second_best_match"]

        translated_output: dict[str, Any]
        if output_mode == "matrix":
            translated_output = {
                "type": "matrix",
                "matrix": execution.translated_matrix,
            }
        elif output_mode == "rune":
            translated_output = {
                "type": "rune",
                "rune_id": best["rune_id"],
                "classical_label": best["classical_label"],
            }
        elif output_mode == "class":
            translated_output = {
                "type": "class",
                "label": best["classical_label"],
                "rune_id": best["rune_id"],
            }
        elif output_mode == "fingerprint":
            translated_output = {
                "type": "fingerprint",
                "fingerprint": {
                    "vector": execution.fingerprint.vector,
                    "binary_map": execution.fingerprint.binary_map,
                },
            }
        else:
            raise ValueError(f"Unsupported output_mode: {output_mode}")

        return {
            "input_type": input_type,
            "fid_id": fid_id,
            "encoded_runes": encoded.rune_sequence,
            "encoding_notes": encoded.notes,
            "classical_vector": encoded.classical_vector,
            "translated_output": translated_output,
            "final_state_label": best["classical_label"],
            "output_rune_id": best["rune_id"],
            "translation_confidence": confidence_details["confidence_final"],
            "similarity_score": float(best["similarity"]),
            "best_match": confidence_details["best_match"],
            "second_best_match": second,
            "margin": confidence_details["margin"],
            "best_distance": confidence_details["best_distance"],
            "normalized_score": confidence_details["normalized_score"],
            "confidence_notes": confidence_details["notes"],
            "confidence_details": confidence_details,
            "stability_score": execution.stability_score,
            "attractor_id": execution.attractor_id,
            "fingerprint": {
                "vector": execution.fingerprint.vector,
                "binary_map": execution.fingerprint.binary_map,
                "energy": execution.fingerprint.energy,
                "active_fraction": execution.fingerprint.active_fraction,
                "centroid_x": execution.fingerprint.centroid_x,
                "centroid_y": execution.fingerprint.centroid_y,
            },
            "metrics": execution.metrics_summary,
            "prototype_scores": rune_scores,
            "input_matrix": encoded.input_matrix.tolist(),
            "output_matrix_similarity_to_input": matrix_similarity(encoded.input_matrix.tolist(), execution.translated_matrix),
            "_encoded": encoded,
            "_execution": execution,
        }


def related_translation_examples(translator: DynamicTranslator) -> dict[str, Any]:
    matrix_result = translator.translate(
        [
            [0, 0, 0, 0, 1],
            [0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        input_type="binary_matrix",
        fid_id="F_TRANSLATE_MIRROR",
        output_mode="matrix",
    )
    token_result = translator.translate(
        ["oscillate"],
        input_type="token_sequence",
        fid_id="F_TOKEN_RESONANCE",
        output_mode="rune",
    )
    fingerprint_result = translator.translate(
        [
            [1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 0, 1],
        ],
        input_type="binary_matrix",
        fid_id="F_COMPRESS_STABLE",
        output_mode="fingerprint",
    )
    return {
        "pattern_a_to_pattern_b": strip_internal_fields(matrix_result),
        "token_to_rune": strip_internal_fields(token_result),
        "mini_image_to_fingerprint": strip_internal_fields(fingerprint_result),
    }


def strip_internal_fields(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if not key.startswith("_")}


def encoded_bundle(payload: dict[str, Any]) -> tuple[EncodedPattern, Any]:
    return payload["_encoded"], payload["_execution"]


def calibrate_translation_confidence(
    rune_scores: list[dict[str, float | str | int]],
    execution: Any,
    config: TranslatorConfidenceConfig,
) -> dict[str, Any]:
    best = rune_scores[0]
    second = rune_scores[1] if len(rune_scores) > 1 else None
    best_similarity = float(best["similarity"])
    second_similarity = float(second["similarity"]) if second is not None else 0.0
    margin = float(max(best_similarity - second_similarity, 0.0))
    best_distance = float(best.get("distance", max(1.0 - best_similarity, 0.0)))

    similarities = np.asarray([float(item["similarity"]) for item in rune_scores], dtype=np.float64)
    spread = float(max(np.max(similarities) - np.min(similarities), 1e-6))
    scaled = (similarities - float(np.max(similarities))) / max(config.confidence_temperature * spread, 1e-6)
    scaled -= float(np.max(scaled))
    probabilities = np.exp(scaled)
    probabilities /= np.sum(probabilities)
    normalized_score = float(probabilities[0]) if len(probabilities) else 0.0

    similarity_component = float(np.clip((best_similarity - config.similarity_floor) / max(1.0 - config.similarity_floor, 1e-6), 0.0, 1.0))
    margin_component = float(np.clip(margin / max(config.margin_reference, 1e-6), 0.0, 1.0))
    stability_component = float(np.clip(getattr(execution, "stability_score", 0.0), 0.0, 1.0))
    active_fraction = float(getattr(execution.fingerprint, "active_fraction", 0.0))
    occupancy_component = float(np.clip(1.0 - abs(active_fraction - 0.35) / 0.35, 0.0, 1.0))
    finite_component = 1.0 if bool(execution.metrics_summary.get("is_finite", True)) else 0.0
    fingerprint_quality = float(0.7 * occupancy_component + 0.3 * finite_component)

    confidence_final = float(
        np.clip(
            0.30 * similarity_component
            + 0.25 * margin_component
            + 0.20 * normalized_score
            + 0.15 * stability_component
            + 0.10 * fingerprint_quality,
            0.0,
            1.0,
        )
    )

    notes: list[str] = []
    if margin < config.low_margin_threshold:
        notes.append("Low margin between the best and second-best prototype reduced confidence.")
    if stability_component < config.low_stability_threshold:
        notes.append("Low attractor stability reduced confidence.")
    if fingerprint_quality < config.low_quality_threshold:
        notes.append("Fingerprint occupancy looked too sparse or too saturated, reducing trust in the readout.")
    if best_similarity < config.similarity_floor:
        notes.append("Best similarity stayed below the configured similarity floor.")

    probability_table = []
    for item, probability in zip(rune_scores, probabilities.tolist(), strict=False):
        enriched = dict(item)
        enriched["normalized_score"] = float(probability)
        probability_table.append(enriched)

    return {
        "mode": config.translator_confidence_mode,
        "best_match": {
            "rune_id": best["rune_id"],
            "classical_label": best["classical_label"],
            "similarity": best_similarity,
            "distance": best_distance,
            "normalized_score": normalized_score,
        },
        "second_best_match": None
        if second is None
        else {
            "rune_id": second["rune_id"],
            "classical_label": second["classical_label"],
            "similarity": second_similarity,
            "distance": float(second.get("distance", max(1.0 - second_similarity, 0.0))),
            "normalized_score": float(probabilities[1]) if len(probabilities) > 1 else 0.0,
        },
        "margin": margin,
        "best_distance": best_distance,
        "normalized_score": normalized_score,
        "similarity_component": similarity_component,
        "margin_component": margin_component,
        "stability_component": stability_component,
        "fingerprint_quality": fingerprint_quality,
        "confidence_final": confidence_final,
        "attractor_stability": stability_component,
        "notes": notes,
        "probability_table": probability_table,
    }
