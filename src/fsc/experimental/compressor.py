from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from .encoders import encode_classical_input
from .field_core import run_field_dynamics
from .fingerprints import matrix_similarity
from .models import ExperimentalFieldConfig, FidProfile, RuneProfile
from .prototype_resolver import PrototypeResolver


class FSCCompressor:
    def __init__(
        self,
        field_config: ExperimentalFieldConfig,
        rune_library: dict[str, RuneProfile],
        fid_library: dict[str, FidProfile],
    ) -> None:
        self.field_config = field_config
        self.rune_library = rune_library
        self.fid_library = fid_library
        self.prototype_resolver = PrototypeResolver(field_config, rune_library, fid_library)

    def compress(
        self,
        input_payload: list[list[int | float]] | list[str],
        input_type: str,
        fid_id: str = "F_COMPRESS_STABLE",
    ) -> dict[str, Any]:
        encoded = encode_classical_input(input_payload, input_type, self.field_config, self.rune_library, fid_id)
        execution = run_field_dynamics(encoded, self.fid_library[fid_id], self.field_config, capture_frames=True)
        prototype_scores = self.prototype_resolver.match_runes(execution, fid_id)
        best = prototype_scores[0]

        attractor_reconstruction = reconstruct_from_binary_map(execution.fingerprint.binary_map, encoded.target_shape)
        prototype_reconstruction = np.asarray(self.rune_library[str(best["rune_id"])].canonical_matrix, dtype=int).tolist()
        raw_bits = int(np.asarray(encoded.input_matrix).size)
        attractor_scalars = len(execution.fingerprint.vector) + len(execution.fingerprint.binary_map) * len(execution.fingerprint.binary_map[0])
        prototype_scalars = 3

        return {
            "input_type": input_type,
            "fid_id": fid_id,
            "encoded_runes": encoded.rune_sequence,
            "input_matrix": encoded.input_matrix.tolist(),
            "shared_metrics": {
                "stability_score": execution.stability_score,
                "attractor_id": execution.attractor_id,
                "divergence_from_input": float(1.0 - matrix_similarity(encoded.input_matrix, execution.translated_matrix)),
                "metrics": execution.metrics_summary,
            },
            "strategies": {
                "attractor_fingerprint": {
                    "compressed_representation": {
                        "strategy": "attractor_fingerprint",
                        "fingerprint_vector": execution.fingerprint.vector,
                        "binary_map": execution.fingerprint.binary_map,
                        "attractor_id": execution.attractor_id,
                        "field_parameters": self.fid_library[fid_id].field_overrides,
                    },
                    "reconstruction_possible": "approximate",
                    "reconstructed_output": attractor_reconstruction,
                    "similarity_score": matrix_similarity(encoded.input_matrix, attractor_reconstruction),
                    "stability_score": execution.stability_score,
                    "attractor_id": execution.attractor_id,
                    "compression_ratio_surrogate": float(raw_bits / max(attractor_scalars, 1)),
                },
                "prototype_rune": {
                    "compressed_representation": {
                        "strategy": "prototype_rune",
                        "prototype_rune_id": best["rune_id"],
                        "prototype_label": best["classical_label"],
                        "prototype_similarity": best["similarity"],
                        "attractor_id": execution.attractor_id,
                    },
                    "reconstruction_possible": "approximate",
                    "reconstructed_output": prototype_reconstruction,
                    "similarity_score": matrix_similarity(encoded.input_matrix, prototype_reconstruction),
                    "stability_score": execution.stability_score,
                    "attractor_id": execution.attractor_id,
                    "compression_ratio_surrogate": float(raw_bits / max(prototype_scalars, 1)),
                },
            },
            "_encoded": encoded,
            "_execution": execution,
        }


def reconstruct_from_binary_map(binary_map: list[list[int]], target_shape: tuple[int, int]) -> list[list[int]]:
    reduced = np.asarray(binary_map, dtype=np.float32)
    zoom = (
        target_shape[0] / max(reduced.shape[0], 1),
        target_shape[1] / max(reduced.shape[1], 1),
    )
    reconstructed = ndimage.zoom(reduced, zoom=zoom, order=0)
    return (reconstructed >= 0.5).astype(int).tolist()
