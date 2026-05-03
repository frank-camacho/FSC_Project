from __future__ import annotations

import numpy as np

from .models import FluxEvent


MAX_ARITHMETIC_VALUE = 12
NUMERIC_RUNES = {f"R_NUM_{value}": value for value in range(MAX_ARITHMETIC_VALUE + 1)}
OPERATIVE_RUNES = {"R_OP_ADD", "R_OP_SUB", "R_EVAL"}


def is_arithmetic_entity(entity_id: str) -> bool:
    return entity_id in NUMERIC_RUNES or entity_id in OPERATIVE_RUNES


def arithmetic_injection(event: FluxEvent, frame_index: int, width: int, height: int) -> np.ndarray | None:
    if event.entity_id in NUMERIC_RUNES:
        return _numeric_rune_map(event, frame_index, width, height)
    if event.entity_id == "R_OP_ADD":
        return _operator_add_map(event, frame_index, width, height)
    if event.entity_id == "R_OP_SUB":
        return _operator_sub_map(event, frame_index, width, height)
    if event.entity_id == "R_EVAL":
        return _eval_map(event, frame_index, width, height)
    return None


def _numeric_rune_map(event: FluxEvent, frame_index: int, width: int, height: int) -> np.ndarray:
    local_t = frame_index - event.start_time
    duration = int(event.params.get("duration", event.duration))
    if local_t < 0 or local_t >= duration:
        return np.zeros((height, width), dtype=np.float32)
    count = int(event.params.get("value", NUMERIC_RUNES.get(event.entity_id, 0)))
    slot_offset = int(event.params.get("slot_offset", 0))
    slot_x0 = float(event.params.get("slot_x0", 18.0))
    slot_pitch = float(event.params.get("slot_pitch", 10.0))
    lane_y = float(event.params.get("lane_y", 70.0))
    amplitude = float(event.params.get("amplitude", event.amplitude))
    sigma = float(event.params.get("sigma", event.sigma))
    envelope = 1.0 - 0.15 * (local_t / max(duration - 1, 1))

    if count <= 0:
        neutral_amplitude = float(event.params.get("neutral_amplitude", 0.03))
        anchor_x = slot_x0 - slot_pitch
        anchor_y = float(event.params.get("neutral_y", lane_y - 16.0))
        return (_gaussian_map(width, height, anchor_x, anchor_y, neutral_amplitude * envelope, sigma * 1.4)).astype(np.float32)

    field = np.zeros((height, width), dtype=np.float32)
    for index in range(count):
        x = slot_x0 + (slot_offset + index) * slot_pitch
        field += _gaussian_map(width, height, x, lane_y, amplitude * envelope, sigma).astype(np.float32)
    return field


def _operator_add_map(event: FluxEvent, frame_index: int, width: int, height: int) -> np.ndarray:
    local_t = frame_index - event.start_time
    duration = int(event.params.get("duration", event.duration))
    if local_t < 0 or local_t >= duration:
        return np.zeros((height, width), dtype=np.float32)
    slot_count = int(event.params.get("slot_count", 6))
    slot_x0 = float(event.params.get("slot_x0", 18.0))
    slot_pitch = float(event.params.get("slot_pitch", 10.0))
    lane_y = float(event.params.get("lane_y", 70.0))
    bridge_y = float(event.params.get("bridge_y", lane_y - 20.0))
    amplitude = float(event.params.get("amplitude", event.amplitude))
    sigma = float(event.params.get("sigma", event.sigma))
    envelope = 1.0 - 0.1 * (local_t / max(duration - 1, 1))

    field = np.zeros((height, width), dtype=np.float32)
    positions = [slot_x0 + index * slot_pitch for index in range(slot_count)]
    for x in positions:
        field += _gaussian_map(width, height, x, bridge_y, amplitude * 0.35 * envelope, sigma * 1.25).astype(np.float32)
    center_x = float(np.mean(positions)) if positions else width / 2
    field += _gaussian_map(width, height, center_x, lane_y - 10.0, amplitude * envelope, sigma * 2.0).astype(np.float32)
    return field


def _operator_sub_map(event: FluxEvent, frame_index: int, width: int, height: int) -> np.ndarray:
    local_t = frame_index - event.start_time
    duration = int(event.params.get("duration", event.duration))
    if local_t < 0 or local_t >= duration:
        return np.zeros((height, width), dtype=np.float32)
    slot_count = int(event.params.get("slot_count", MAX_ARITHMETIC_VALUE))
    slot_x0 = float(event.params.get("slot_x0", 18.0))
    slot_pitch = float(event.params.get("slot_pitch", 10.0))
    lane_y = float(event.params.get("lane_y", 70.0))
    bridge_y = float(event.params.get("bridge_y", lane_y - 18.0))
    amplitude = float(event.params.get("amplitude", event.amplitude))
    sigma = float(event.params.get("sigma", event.sigma))
    envelope = 1.0 - 0.08 * (local_t / max(duration - 1, 1))

    field = np.zeros((height, width), dtype=np.float32)
    positions = [slot_x0 + index * slot_pitch for index in range(slot_count)]
    for x in positions:
        field += _gaussian_map(width, height, x, bridge_y, amplitude * 0.24 * envelope, sigma * 1.35).astype(np.float32)
    center_x = float(np.mean(positions)) if positions else width / 2
    field += _gaussian_map(width, height, center_x, lane_y - 8.0, amplitude * envelope, sigma * 2.2).astype(np.float32)
    field += _gaussian_map(width, height, center_x, lane_y + 2.0, amplitude * 0.45 * envelope, sigma * 1.6).astype(np.float32)
    return field


def _eval_map(event: FluxEvent, frame_index: int, width: int, height: int) -> np.ndarray:
    local_t = frame_index - event.start_time
    duration = int(event.params.get("duration", event.duration))
    if local_t < 0 or local_t >= duration:
        return np.zeros((height, width), dtype=np.float32)
    slot_count = int(event.params.get("slot_count", 6))
    slot_x0 = float(event.params.get("slot_x0", 18.0))
    slot_pitch = float(event.params.get("slot_pitch", 10.0))
    lane_y = float(event.params.get("lane_y", 70.0))
    amplitude = float(event.params.get("amplitude", event.amplitude))
    sigma = float(event.params.get("sigma", event.sigma))
    envelope = 0.75 + 0.25 * (local_t / max(duration - 1, 1))

    field = np.zeros((height, width), dtype=np.float32)
    positions = [slot_x0 + index * slot_pitch for index in range(slot_count)]
    for x in positions:
        field += _gaussian_map(width, height, x, lane_y, amplitude * 0.2 * envelope, sigma * 1.4).astype(np.float32)
    center_x = float(np.mean(positions)) if positions else width / 2
    field += _gaussian_map(width, height, center_x, lane_y, amplitude * envelope, sigma * 3.0).astype(np.float32)
    return field


def _gaussian_map(width: int, height: int, x0: float, y0: float, amplitude: float, sigma: float) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    sigma = max(float(sigma), 1e-6)
    return amplitude * np.exp(-(((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * sigma**2)))
