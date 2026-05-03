from __future__ import annotations

from pathlib import Path
from typing import Any

from fsc.utils.serialization import load_yaml

from .models import SemanticCard


class SemanticRegistry:
    def __init__(
        self,
        project_root: str | Path,
        rune_semantics_dir: str | Path = "assets/semantics/runes",
        fid_semantics_dir: str | Path = "assets/semantics/fids",
    ) -> None:
        self.project_root = Path(project_root)
        self.rune_semantics_dir = self.project_root / rune_semantics_dir
        self.fid_semantics_dir = self.project_root / fid_semantics_dir

    def get(self, entity_id: str) -> SemanticCard:
        for base in [self.rune_semantics_dir, self.fid_semantics_dir]:
            path = base / f"{entity_id}.yaml"
            if path.exists():
                payload = load_yaml(path)
                return SemanticCard(**payload)
        raise FileNotFoundError(f"Semantic card not found for {entity_id}")

    def visual_intent(self, entity_id: str) -> dict[str, Any]:
        card = self.get(entity_id)
        return {
            "entity_id": card.entity_id,
            "entity_type": card.entity_type,
            "roles": card.roles_functional,
            "operative_semantics": card.operative_semantics,
            "canonical_visualization": card.canonical_visualization,
            "parameters": card.relevant_parameters,
        }

    def to_event_payload(
        self,
        entity_id: str,
        start_time: int,
        x0: int | None = None,
        y0: int | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        intent = self.visual_intent(entity_id)
        params = dict(intent["parameters"])
        if overrides:
            params.update(overrides)
        if x0 is not None:
            params["x0"] = x0
        if y0 is not None:
            params["y0"] = y0
        return {
            "entity_id": entity_id,
            "entity_type": "fid" if entity_id.startswith("F_") else "rune",
            "start_time": start_time,
            "params": params,
        }

    def build_preview_program(self, entity_id: str) -> dict[str, Any]:
        params = self.to_event_payload(entity_id, start_time=10)["params"]
        return {
            "metadata": {
                "program_id": f"PREVIEW_{entity_id}",
                "description": f"Canonical semantic preview for {entity_id}",
            },
            "grid": {"width": 96, "height": 96},
            "field": {
                "frames": 80,
                "alpha": 0.94,
                "beta": 0.16,
                "gamma": 0.08,
                "eta": 1.0,
                "nonlinearity": "tanh",
                "laplacian": "von_neumann",
                "boundary": "clamp",
            },
            "events": [
                {
                    "entity_id": entity_id,
                    "entity_type": "fid" if entity_id.startswith("F_") else "rune",
                    "start_time": 10,
                    "params": params,
                }
            ],
            "render": {"colormap": "viridis", "normalize_mode": "global", "fps": 20},
        }
