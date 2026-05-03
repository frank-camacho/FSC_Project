from __future__ import annotations

from .encoders import encode_rune_profile
from .field_core import run_field_dynamics
from .fingerprints import fingerprint_similarity
from .models import ExperimentalFieldConfig, FidProfile, FieldExecutionResult, RuneProfile


class PrototypeResolver:
    def __init__(
        self,
        field_config: ExperimentalFieldConfig,
        rune_library: dict[str, RuneProfile],
        fid_library: dict[str, FidProfile],
    ) -> None:
        self.field_config = field_config
        self.rune_library = rune_library
        self.fid_library = fid_library
        self._cache: dict[tuple[str, str], FieldExecutionResult] = {}

    def match_runes(self, execution: FieldExecutionResult, fid_id: str) -> list[dict[str, float | str | int]]:
        scores: list[dict[str, float | str | int]] = []
        for rune_id, profile in self.rune_library.items():
            prototype = self.prototype_execution(rune_id, fid_id)
            similarity = fingerprint_similarity(execution.fingerprint, prototype.fingerprint)
            scores.append(
                {
                    "rune_id": rune_id,
                    "classical_label": profile.classical_label,
                    "similarity": similarity,
                    "distance": float(max(1.0 - similarity, 0.0)),
                    "prototype_attractor_id": prototype.attractor_id,
                }
            )
        scores.sort(key=lambda item: float(item["similarity"]), reverse=True)
        for rank, item in enumerate(scores, start=1):
            item["rank"] = rank
        return scores

    def prototype_execution(self, rune_id: str, fid_id: str) -> FieldExecutionResult:
        cache_key = (rune_id, fid_id)
        if cache_key not in self._cache:
            encoded = encode_rune_profile(rune_id, self.field_config, self.rune_library, fid_id)
            self._cache[cache_key] = run_field_dynamics(encoded, self.fid_library[fid_id], self.field_config, capture_frames=False)
        return self._cache[cache_key]
