from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from fsc.utils.serialization import write_jsonl


def compute_field_metrics(
    state: np.ndarray,
    previous_state: np.ndarray | None,
    active_threshold: float,
    frame_index: int,
) -> dict[str, Any]:
    mask = np.abs(state) >= active_threshold
    _, active_regions = ndimage.label(mask)
    frame_delta = 0.0 if previous_state is None else float(np.mean(np.abs(state - previous_state)))
    gradient_y, gradient_x = np.gradient(state)
    spatial_contrast = float(np.mean(np.sqrt(gradient_x**2 + gradient_y**2)))
    return {
        "frame": frame_index,
        "total_energy": float(np.sum(state**2)),
        "max": float(np.max(state)),
        "min": float(np.min(state)),
        "mean": float(np.mean(state)),
        "variance": float(np.var(state)),
        "field_range": float(np.max(state) - np.min(state)),
        "spatial_contrast": spatial_contrast,
        "frame_delta": frame_delta,
        "active_regions": int(active_regions),
        "stability": frame_delta,
    }


def summarize_dynamics(metrics: list[dict[str, Any]], active_threshold: float) -> dict[str, Any]:
    if not metrics:
        return {}
    max_abs_values = [max(abs(row["max"]), abs(row["min"])) for row in metrics]
    peak_index = int(np.argmax(max_abs_values))
    peak_value = float(max_abs_values[peak_index])
    dissipation_threshold = max(active_threshold, peak_value * 0.15)
    stabilization_threshold = max(1e-4, peak_value * 0.01)
    time_to_dissipation = None
    for row in metrics[peak_index:]:
        if max(abs(row["max"]), abs(row["min"])) <= dissipation_threshold:
            time_to_dissipation = int(row["frame"] - metrics[peak_index]["frame"])
            break
    time_to_stabilization = None
    consecutive = 0
    for row in metrics[peak_index:]:
        if row["frame_delta"] <= stabilization_threshold:
            consecutive += 1
        else:
            consecutive = 0
        if consecutive >= 5:
            time_to_stabilization = int(row["frame"] - metrics[peak_index]["frame"])
            break
    return {
        "peak_frame": int(metrics[peak_index]["frame"]),
        "peak_abs": peak_value,
        "max_spatial_contrast": float(max(row["spatial_contrast"] for row in metrics)),
        "max_variance": float(max(row["variance"] for row in metrics)),
        "max_active_regions": int(max(row["active_regions"] for row in metrics)),
        "mean_frame_delta": float(np.mean([row["frame_delta"] for row in metrics])),
        "time_to_dissipation": time_to_dissipation,
        "time_to_stabilization": time_to_stabilization,
        "is_finite": bool(all(np.isfinite(value) for row in metrics for value in [row["max"], row["min"], row["variance"], row["spatial_contrast"]])),
    }


def write_metrics_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_metrics_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    write_jsonl(path, rows)
