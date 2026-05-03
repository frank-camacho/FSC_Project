from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class FieldConfig:
    width: int
    height: int
    frames: int
    dt: float
    alpha: float
    beta: float
    gamma: float
    eta: float
    nonlinearity: str
    laplacian: str
    boundary: str
    state_clip: float | None = None
    metrics_active_threshold: float = 0.2


@dataclass(slots=True)
class RenderConfig:
    colormap: str
    normalize_mode: str
    fps: int
    save_frames: bool = True
    save_gif: bool = True
    save_mp4: bool = False
    auto_scale: bool = True
    vmin: float | None = None
    vmax: float | None = None
    percentile_low: float = 2.0
    percentile_high: float = 98.0
    contrast_gain: float = 1.0
    visual_gamma: float = 1.0


@dataclass(slots=True)
class FluxEvent:
    entity_id: str
    entity_type: str
    start_time: int
    duration: int = 1
    x0: int | None = None
    y0: int | None = None
    amplitude: float = 1.0
    sigma: float = 4.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FluxProgram:
    metadata: dict[str, Any]
    field: FieldConfig
    render: RenderConfig
    events: list[FluxEvent]
