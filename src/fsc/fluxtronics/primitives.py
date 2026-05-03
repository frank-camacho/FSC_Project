from __future__ import annotations

from copy import deepcopy

import numpy as np

from .arithmetic_signals import arithmetic_injection
from .models import FluxEvent


def gaussian_map(width: int, height: int, x0: float, y0: float, amplitude: float, sigma: float) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    sigma = max(float(sigma), 1e-6)
    return amplitude * np.exp(-(((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * sigma**2)))


def rune_injection(event: FluxEvent, frame_index: int, width: int, height: int) -> np.ndarray:
    arithmetic_map = arithmetic_injection(event, frame_index, width, height)
    if arithmetic_map is not None:
        return arithmetic_map.astype(np.float32)
    local_t = frame_index - event.start_time
    if local_t < 0:
        return np.zeros((height, width), dtype=np.float32)
    x0 = event.x0 if event.x0 is not None else width // 2
    y0 = event.y0 if event.y0 is not None else height // 2
    amplitude = float(event.params.get("amplitude", event.amplitude))
    sigma = float(event.params.get("sigma", event.sigma))
    duration = int(event.params.get("duration", event.duration))

    if event.entity_id == "R_IMP":
        if local_t >= duration:
            return np.zeros((height, width), dtype=np.float32)
        return gaussian_map(width, height, x0, y0, amplitude, sigma).astype(np.float32)

    if event.entity_id == "R_SUS":
        if local_t >= duration:
            return np.zeros((height, width), dtype=np.float32)
        return gaussian_map(width, height, x0, y0, amplitude, sigma).astype(np.float32)

    if event.entity_id == "R_ASC":
        if local_t >= duration:
            return np.zeros((height, width), dtype=np.float32)
        growth = float(event.params.get("growth_rate", 0.05))
        amp = amplitude + growth * local_t
        return gaussian_map(width, height, x0, y0, amp, sigma).astype(np.float32)

    if event.entity_id == "R_OSC":
        if local_t >= duration:
            return np.zeros((height, width), dtype=np.float32)
        omega = float(event.params.get("omega", 0.4))
        phase = float(event.params.get("phase", 0.0))
        amp = amplitude * np.sin(omega * local_t + phase)
        return gaussian_map(width, height, x0, y0, amp, sigma).astype(np.float32)

    if event.entity_id == "R_DBL":
        gap = int(event.params.get("gap", max(duration, 2)))
        active = (0 <= local_t < duration) or (gap <= local_t < gap + duration)
        if not active:
            return np.zeros((height, width), dtype=np.float32)
        return gaussian_map(width, height, x0, y0, amplitude, sigma).astype(np.float32)

    return np.zeros((height, width), dtype=np.float32)


def expand_fid_event(event: FluxEvent) -> list[FluxEvent]:
    params = deepcopy(event.params)
    transition = int(params.get("transition_offset", 10))
    secondary_duration = int(params.get("secondary_duration", max(event.duration, 12)))
    fid_map: dict[str, list[FluxEvent]] = {
        "F_IMP_SUS": [
            FluxEvent("R_IMP", "rune", event.start_time, duration=1, x0=event.x0, y0=event.y0, amplitude=event.amplitude, sigma=event.sigma, params=params),
            FluxEvent("R_SUS", "rune", event.start_time + transition, duration=secondary_duration, x0=event.x0, y0=event.y0, amplitude=event.amplitude * 0.8, sigma=event.sigma * 1.1, params={**params, "duration": secondary_duration}),
        ],
        "F_ASC_OSC": [
            FluxEvent("R_ASC", "rune", event.start_time, duration=secondary_duration, x0=event.x0, y0=event.y0, amplitude=event.amplitude, sigma=event.sigma, params={**params, "duration": secondary_duration}),
            FluxEvent("R_OSC", "rune", event.start_time + transition, duration=secondary_duration, x0=event.x0, y0=event.y0, amplitude=event.amplitude * 0.7, sigma=event.sigma, params={**params, "duration": secondary_duration}),
        ],
        "F_SUS_OSC": [
            FluxEvent("R_SUS", "rune", event.start_time, duration=secondary_duration, x0=event.x0, y0=event.y0, amplitude=event.amplitude, sigma=event.sigma, params={**params, "duration": secondary_duration}),
            FluxEvent("R_OSC", "rune", event.start_time, duration=secondary_duration, x0=event.x0, y0=event.y0, amplitude=event.amplitude * 0.6, sigma=event.sigma * 1.1, params={**params, "duration": secondary_duration}),
        ],
        "F_DBL_DBL": [
            FluxEvent("R_DBL", "rune", event.start_time, duration=2, x0=event.x0, y0=event.y0, amplitude=event.amplitude, sigma=event.sigma, params=params),
            FluxEvent("R_DBL", "rune", event.start_time + transition, duration=2, x0=event.x0, y0=event.y0, amplitude=event.amplitude, sigma=event.sigma, params=params),
        ],
    }
    return fid_map.get(event.entity_id, [event])
