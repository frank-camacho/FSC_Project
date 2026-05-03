from __future__ import annotations

from pathlib import Path

from fsc.utils.serialization import load_json, load_yaml

from .models import FieldConfig, FluxEvent, FluxProgram, RenderConfig


def load_program(path: str | Path) -> FluxProgram:
    path = Path(path)
    if path.suffix.lower() == ".json":
        payload = load_json(path)
    else:
        payload = load_yaml(path)
    grid = payload.get("grid", {})
    field_payload = payload.get("field", {})
    render_payload = payload.get("render", {})
    field = FieldConfig(
        width=int(grid.get("width", field_payload.get("width", 96))),
        height=int(grid.get("height", field_payload.get("height", 96))),
        frames=int(field_payload.get("frames", 120)),
        dt=float(field_payload.get("dt", 1.0)),
        alpha=float(field_payload.get("alpha", 0.94)),
        beta=float(field_payload.get("beta", 0.16)),
        gamma=float(field_payload.get("gamma", 0.08)),
        eta=float(field_payload.get("eta", 1.0)),
        nonlinearity=str(field_payload.get("nonlinearity", "tanh")),
        laplacian=str(field_payload.get("laplacian", "von_neumann")),
        boundary=str(field_payload.get("boundary", "clamp")),
        state_clip=field_payload.get("state_clip"),
        metrics_active_threshold=float(field_payload.get("metrics_active_threshold", 0.2)),
    )
    render = RenderConfig(
        colormap=str(render_payload.get("colormap", "viridis")),
        normalize_mode=str(render_payload.get("normalize_mode", "global")),
        fps=int(render_payload.get("fps", 20)),
        save_frames=bool(render_payload.get("save_frames", True)),
        save_gif=bool(render_payload.get("save_gif", True)),
        save_mp4=bool(render_payload.get("save_mp4", False)),
        auto_scale=bool(render_payload.get("auto_scale", True)),
        vmin=render_payload.get("vmin"),
        vmax=render_payload.get("vmax"),
        percentile_low=float(render_payload.get("percentile_low", 2.0)),
        percentile_high=float(render_payload.get("percentile_high", 98.0)),
        contrast_gain=float(render_payload.get("contrast_gain", 1.0)),
        visual_gamma=float(render_payload.get("visual_gamma", 1.0)),
    )
    events = [
        FluxEvent(
            entity_id=item["entity_id"],
            entity_type=item.get("entity_type", "rune"),
            start_time=int(item["start_time"]),
            duration=int(item.get("duration", item.get("params", {}).get("duration", 1))),
            x0=item.get("x0", item.get("params", {}).get("x0")),
            y0=item.get("y0", item.get("params", {}).get("y0")),
            amplitude=float(item.get("amplitude", item.get("params", {}).get("amplitude", 1.0))),
            sigma=float(item.get("sigma", item.get("params", {}).get("sigma", 4.0))),
            params=item.get("params", {}),
        )
        for item in payload.get("events", [])
    ]
    return FluxProgram(metadata=payload.get("metadata", {}), field=field, render=render, events=events)
