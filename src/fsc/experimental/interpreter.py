from __future__ import annotations

from typing import Any

import numpy as np

from .encoders import encode_classical_input, encode_rune_profile
from .field_core import run_field_dynamics
from .fingerprints import build_fingerprint, downsample_state_to_matrix, matrix_similarity
from .models import ExperimentalFieldConfig, FidProfile, RuneProfile
from .prototype_resolver import PrototypeResolver


class RuneInterpreter:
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

    def classical_to_fsc(
        self,
        input_payload: list[list[int | float]] | list[str],
        input_type: str,
        fid_id: str = "F_BRIDGE_CLASSICAL",
    ) -> dict[str, Any]:
        encoded = encode_classical_input(input_payload, input_type, self.field_config, self.rune_library, fid_id)
        return {
            "input_type": input_type,
            "fid_id": fid_id,
            "rune_sequence": encoded.rune_sequence,
            "classical_vector": encoded.classical_vector,
            "seed_active_fraction": float(np.mean(encoded.seed_state > 0.0)),
            "matrix": encoded.input_matrix.tolist(),
            "json": {
                "input_type": input_type,
                "fid_id": fid_id,
                "rune_sequence": encoded.rune_sequence,
                "notes": encoded.notes,
            },
            "_encoded": encoded,
        }

    def fsc_to_classical(
        self,
        rune_sequence: list[str] | None = None,
        state: np.ndarray | None = None,
        fid_id: str = "F_BRIDGE_CLASSICAL",
    ) -> dict[str, Any]:
        if state is not None:
            fingerprint = build_fingerprint(state, active_threshold=self.field_config.active_threshold)
            execution_like = type("ExecutionLike", (), {"fingerprint": fingerprint})
            matches = self.prototype_resolver.match_runes(execution_like, fid_id)  # type: ignore[arg-type]
            best = matches[0]
            matrix = downsample_state_to_matrix(state, (5, 5))
            profile = self.rune_library[str(best["rune_id"])]
            return {
                "label": best["classical_label"],
                "rune_id": best["rune_id"],
                "matrix": matrix,
                "vector": profile.classical_vector,
                "token": profile.aliases[0],
                "fingerprint": {
                    "vector": fingerprint.vector,
                    "binary_map": fingerprint.binary_map,
                },
                "prototype_scores": matches,
            }

        if not rune_sequence:
            raise ValueError("Provide rune_sequence or state for FSC -> classical interpretation.")
        matrices = [np.asarray(self.rune_library[rune_id].canonical_matrix, dtype=np.float32) for rune_id in rune_sequence]
        combined = (np.mean(matrices, axis=0) >= 0.4).astype(int)
        profile = self.rune_library[rune_sequence[0]]
        return {
            "label": profile.classical_label if len(rune_sequence) == 1 else f"composed::{'+'.join(rune_sequence)}",
            "rune_id": rune_sequence[0],
            "matrix": combined.tolist(),
            "vector": [float(value) for value in np.mean([self.rune_library[rune_id].classical_vector for rune_id in rune_sequence], axis=0)],
            "token": profile.aliases[0],
            "fingerprint": {
                "vector": [],
                "binary_map": combined.tolist(),
            },
        }

    def roundtrip(
        self,
        input_payload: list[list[int | float]] | list[str],
        input_type: str,
        fid_id: str = "F_BRIDGE_CLASSICAL",
    ) -> dict[str, Any]:
        encoded_payload = self.classical_to_fsc(input_payload, input_type, fid_id=fid_id)
        encoded = encoded_payload["_encoded"]
        execution = run_field_dynamics(encoded, self.fid_library[fid_id], self.field_config, capture_frames=True)
        classical_output = self.fsc_to_classical(state=execution.final_state, fid_id=fid_id)
        if input_type == "binary_matrix":
            consistency = matrix_similarity(encoded.input_matrix, classical_output["matrix"])
        else:
            original_runes = encoded.rune_sequence
            recovered_runes = [str(classical_output["rune_id"])]
            consistency = 1.0 if recovered_runes[0] in original_runes else 0.0
        return {
            "classical_to_fsc": {key: value for key, value in encoded_payload.items() if not key.startswith("_")},
            "fsc_to_classical": classical_output,
            "consistency_score": consistency,
            "stability_score": execution.stability_score,
            "attractor_id": execution.attractor_id,
            "_execution": execution,
        }

    def rune_to_classical_bridge(self, rune_id: str, fid_id: str = "F_BRIDGE_CLASSICAL") -> dict[str, Any]:
        encoded = encode_rune_profile(rune_id, self.field_config, self.rune_library, fid_id)
        execution = run_field_dynamics(encoded, self.fid_library[fid_id], self.field_config, capture_frames=False)
        return self.fsc_to_classical(state=execution.final_state, fid_id=fid_id)
