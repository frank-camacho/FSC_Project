from __future__ import annotations

from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from matplotlib import colormaps

from .models import RenderConfig


def resolve_global_stats(states: list[np.ndarray], config: RenderConfig) -> dict[str, float]:
    stacked = np.stack(states) if states else np.zeros((1, 1, 1), dtype=np.float32)
    global_min = float(np.min(stacked))
    global_max = float(np.max(stacked))
    percentile_low = float(np.percentile(stacked, config.percentile_low))
    percentile_high = float(np.percentile(stacked, config.percentile_high))
    return {
        "global_min": global_min,
        "global_max": global_max,
        "percentile_low": percentile_low,
        "percentile_high": percentile_high,
    }


def resolve_bounds(frame: np.ndarray, config: RenderConfig, stats: dict[str, float]) -> tuple[float, float]:
    if not config.auto_scale and config.vmin is not None and config.vmax is not None:
        return float(config.vmin), float(config.vmax)

    mode = config.normalize_mode
    if mode == "off":
        if config.vmin is not None and config.vmax is not None:
            return float(config.vmin), float(config.vmax)
        return stats["global_min"], stats["global_max"]
    if mode == "per_frame":
        return float(np.min(frame)), float(np.max(frame))
    if mode == "percentile_clip":
        return stats["percentile_low"], stats["percentile_high"]
    return stats["global_min"], stats["global_max"]


def normalize_frame(frame: np.ndarray, config: RenderConfig, stats: dict[str, float]) -> np.ndarray:
    vmin, vmax = resolve_bounds(frame, config, stats)
    if abs(vmax - vmin) < 1e-8:
        return np.zeros_like(frame)
    normalized = (frame - vmin) / (vmax - vmin)
    normalized = (normalized - 0.5) * config.contrast_gain + 0.5
    normalized = np.clip(normalized, 0.0, 1.0)
    if abs(config.visual_gamma - 1.0) > 1e-8:
        normalized = normalized ** (1.0 / max(config.visual_gamma, 1e-6))
    return np.clip(normalized, 0.0, 1.0)


def frame_to_image(frame: np.ndarray, config: RenderConfig, stats: dict[str, float]) -> np.ndarray:
    normalized = normalize_frame(frame, config, stats)
    cmap = colormaps.get_cmap(config.colormap)
    rgba = cmap(normalized)
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def render_sequence(states: list[np.ndarray], output_dir: str | Path, config: RenderConfig) -> dict[str, Any]:
    output_dir = Path(output_dir)
    frames_dir = output_dir / "frames"
    should_render = config.save_frames or config.save_gif or config.save_mp4
    if should_render:
        frames_dir.mkdir(parents=True, exist_ok=True)
    stats = resolve_global_stats(states, config)
    rendered_images: list[np.ndarray] = []
    rendered_paths: list[Path] = []
    gif_path = output_dir / "animation.gif"
    if not should_render:
        return {
            "frames_dir": str(frames_dir),
            "gif_path": "",
            "scale": stats,
        }
    for index, state in enumerate(states):
        image = frame_to_image(state, config, stats)
        rendered_images.append(image)
        frame_path = frames_dir / f"frame_{index:04d}.png"
        if config.save_frames:
            imageio.imwrite(frame_path, image)
        rendered_paths.append(frame_path)
    if config.save_gif and states:
        imageio.mimsave(gif_path, rendered_images, fps=config.fps)
    return {
        "frames_dir": str(frames_dir),
        "gif_path": str(gif_path) if config.save_gif else "",
        "scale": stats,
    }
