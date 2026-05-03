from __future__ import annotations

from pathlib import Path

import numpy as np

from fsc.knowledge.semantics import SemanticRegistry

from .arithmetic_signals import is_arithmetic_entity
from .models import FluxEvent, FluxProgram
from .primitives import expand_fid_event, rune_injection


class ProgramTranslator:
    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root)
        self.semantic_registry = SemanticRegistry(self.project_root)

    def expand_events(self, program: FluxProgram) -> list[FluxEvent]:
        expanded: list[FluxEvent] = []
        for event in program.events:
            seeded = self._seed_missing_params(event, program)
            if seeded.entity_type == "fid":
                expanded.extend(expand_fid_event(seeded))
            else:
                expanded.append(seeded)
        return expanded

    def injection_map(self, program: FluxProgram, frame_index: int) -> np.ndarray:
        injection = np.zeros((program.field.height, program.field.width), dtype=np.float32)
        for event in self.expand_events(program):
            injection += rune_injection(event, frame_index, program.field.width, program.field.height)
        return injection

    def _seed_missing_params(self, event: FluxEvent, program: FluxProgram) -> FluxEvent:
        params = dict(event.params)
        if is_arithmetic_entity(event.entity_id):
            params.setdefault("x0", params.get("slot_x0", program.field.width // 2))
            params.setdefault("y0", params.get("lane_y", program.field.height // 2))
            params.setdefault("amplitude", event.amplitude)
            params.setdefault("sigma", event.sigma)
            params.setdefault("duration", event.duration)
        else:
            needs_defaults = {"x0", "y0", "amplitude", "sigma"} - params.keys()
            if needs_defaults or event.x0 is None or event.y0 is None:
                defaults = self.semantic_registry.visual_intent(event.entity_id)["parameters"]
                for key, value in defaults.items():
                    params.setdefault(key, value)
        x0 = event.x0 if event.x0 is not None else int(params.get("x0", program.field.width // 2))
        y0 = event.y0 if event.y0 is not None else int(params.get("y0", program.field.height // 2))
        amplitude = float(event.amplitude if event.amplitude != 1.0 or "amplitude" not in params else params.get("amplitude", 1.0))
        sigma = float(event.sigma if event.sigma != 4.0 or "sigma" not in params else params.get("sigma", 4.0))
        duration = int(event.duration if event.duration != 1 or "duration" not in params else params.get("duration", 1))
        return FluxEvent(
            entity_id=event.entity_id,
            entity_type=event.entity_type,
            start_time=event.start_time,
            duration=duration,
            x0=x0,
            y0=y0,
            amplitude=amplitude,
            sigma=sigma,
            params=params,
        )
