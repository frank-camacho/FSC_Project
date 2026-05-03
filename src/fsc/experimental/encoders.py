from __future__ import annotations

from typing import Iterable

import numpy as np

from fsc.fluxtronics.models import FluxEvent

from .models import EncodedPattern, ExperimentalFieldConfig, RuneProfile


def matrix_feature_vector(matrix: np.ndarray) -> list[float]:
    binary = (np.asarray(matrix, dtype=np.float32) > 0.5).astype(np.float32)
    density = float(np.mean(binary))
    horizontal_bias = float(np.mean(np.sum(binary, axis=1) / max(binary.shape[1], 1)))
    vertical_bias = float(np.mean(np.sum(binary, axis=0) / max(binary.shape[0], 1)))
    transitions_x = float(np.mean(np.abs(np.diff(binary, axis=1)))) if binary.shape[1] > 1 else 0.0
    transitions_y = float(np.mean(np.abs(np.diff(binary, axis=0)))) if binary.shape[0] > 1 else 0.0
    diagonal_main = float(np.mean(np.diag(binary)))
    diagonal_anti = float(np.mean(np.diag(np.fliplr(binary))))
    return [
        density,
        horizontal_bias,
        vertical_bias,
        0.5 * (transitions_x + transitions_y),
        diagonal_main,
        diagonal_anti,
        symmetry_score(binary, axis="horizontal"),
        symmetry_score(binary, axis="vertical"),
    ]


def symmetry_score(matrix: np.ndarray, axis: str) -> float:
    mirrored = np.flipud(matrix) if axis == "horizontal" else np.fliplr(matrix)
    return float(1.0 - np.mean(np.abs(matrix - mirrored)))


def normalize_binary_matrix(matrix: Iterable[Iterable[int | float]]) -> np.ndarray:
    raw = np.asarray(list(list(row) for row in matrix), dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError("Expected a 2D matrix input.")
    return (raw > 0.5).astype(np.float32)


def embed_matrix(matrix: np.ndarray, field_config: ExperimentalFieldConfig, margin: int = 4) -> np.ndarray:
    height, width = field_config.height, field_config.width
    cell_h, cell_w = matrix.shape
    usable_h = max(height - 2 * margin, cell_h)
    usable_w = max(width - 2 * margin, cell_w)
    scale = max(1, min(usable_h // cell_h, usable_w // cell_w))
    expanded = np.kron(matrix, np.ones((scale, scale), dtype=np.float32))
    seed = np.zeros((height, width), dtype=np.float32)
    start_y = max((height - expanded.shape[0]) // 2, 0)
    start_x = max((width - expanded.shape[1]) // 2, 0)
    seed[start_y : start_y + expanded.shape[0], start_x : start_x + expanded.shape[1]] = expanded[: height - start_y, : width - start_x]
    return seed


def nearest_runes_for_matrix(matrix: np.ndarray, rune_library: dict[str, RuneProfile], top_k: int = 2) -> list[str]:
    matrix_vector = np.asarray(matrix_feature_vector(matrix), dtype=np.float32)
    scored: list[tuple[float, str]] = []
    for rune_id, profile in rune_library.items():
        profile_matrix = normalize_binary_matrix(profile.canonical_matrix)
        profile_vector = np.asarray(matrix_feature_vector(profile_matrix), dtype=np.float32)
        feature_distance = float(np.linalg.norm(matrix_vector - profile_vector))
        overlap = float(np.mean(np.abs(matrix - profile_matrix)))
        scored.append((feature_distance + overlap, rune_id))
    scored.sort(key=lambda item: item[0])
    return [rune_id for _, rune_id in scored[:top_k]]


def token_to_runes(tokens: list[str], rune_library: dict[str, RuneProfile]) -> list[str]:
    resolved: list[str] = []
    lowered = [token.strip().lower() for token in tokens if token.strip()]
    alias_map = {alias: profile.rune_id for profile in rune_library.values() for alias in profile.aliases}
    label_map = {profile.classical_label.lower(): profile.rune_id for profile in rune_library.values()}
    for token in lowered:
        if token in alias_map:
            resolved.append(alias_map[token])
            continue
        if token in label_map:
            resolved.append(label_map[token])
            continue
    if not resolved:
        resolved.append("R_IMP")
    return resolved


def encode_binary_matrix(
    matrix: Iterable[Iterable[int | float]],
    field_config: ExperimentalFieldConfig,
    rune_library: dict[str, RuneProfile],
    fid_id: str,
) -> EncodedPattern:
    binary = normalize_binary_matrix(matrix)
    rune_sequence = nearest_runes_for_matrix(binary, rune_library)
    seed_state = embed_matrix(binary, field_config)
    events = active_cell_events(binary, field_config)
    events.extend(sequence_events(rune_sequence, field_config, rune_library))
    return EncodedPattern(
        input_type="binary_matrix",
        classical_payload={"matrix": binary.tolist()},
        rune_sequence=rune_sequence,
        fid_id=fid_id,
        input_matrix=binary,
        seed_state=seed_state,
        target_shape=binary.shape,
        events=events,
        classical_vector=matrix_feature_vector(binary),
        notes=["Encoded from binary matrix into shared field seed plus rune impulses."],
    )


def encode_token_sequence(
    tokens: list[str],
    field_config: ExperimentalFieldConfig,
    rune_library: dict[str, RuneProfile],
    fid_id: str,
) -> EncodedPattern:
    rune_sequence = token_to_runes(tokens, rune_library)
    matrices = [normalize_binary_matrix(rune_library[rune_id].canonical_matrix) for rune_id in rune_sequence]
    average_matrix = np.mean(matrices, axis=0)
    binary = (average_matrix >= 0.4).astype(np.float32)
    seed_state = embed_matrix(binary, field_config)
    events = sequence_events(rune_sequence, field_config, rune_library, stagger=3)
    return EncodedPattern(
        input_type="token_sequence",
        classical_payload={"tokens": tokens},
        rune_sequence=rune_sequence,
        fid_id=fid_id,
        input_matrix=binary,
        seed_state=seed_state,
        target_shape=binary.shape,
        events=events,
        classical_vector=matrix_feature_vector(binary),
        notes=["Encoded from short token sequence into a rune-composed field seed."],
    )


def encode_rune_profile(
    rune_id: str,
    field_config: ExperimentalFieldConfig,
    rune_library: dict[str, RuneProfile],
    fid_id: str,
) -> EncodedPattern:
    profile = rune_library[rune_id]
    binary = normalize_binary_matrix(profile.canonical_matrix)
    seed_state = embed_matrix(binary, field_config)
    events = sequence_events([rune_id], field_config, rune_library)
    return EncodedPattern(
        input_type="rune_profile",
        classical_payload={"rune_id": rune_id, "label": profile.classical_label},
        rune_sequence=[rune_id],
        fid_id=fid_id,
        input_matrix=binary,
        seed_state=seed_state,
        target_shape=binary.shape,
        events=events,
        classical_vector=profile.classical_vector,
        notes=["Canonical rune prototype encoded for attractor comparison."],
    )


def encode_classical_input(
    input_payload: list[list[int | float]] | list[str],
    input_type: str,
    field_config: ExperimentalFieldConfig,
    rune_library: dict[str, RuneProfile],
    fid_id: str,
) -> EncodedPattern:
    if input_type == "binary_matrix":
        return encode_binary_matrix(input_payload, field_config, rune_library, fid_id)  # type: ignore[arg-type]
    if input_type == "token_sequence":
        return encode_token_sequence(list(input_payload), field_config, rune_library, fid_id)  # type: ignore[arg-type]
    raise ValueError(f"Unsupported input_type: {input_type}")


def active_cell_events(matrix: np.ndarray, field_config: ExperimentalFieldConfig) -> list[FluxEvent]:
    events: list[FluxEvent] = []
    rows, cols = matrix.shape
    for row in range(rows):
        for col in range(cols):
            if matrix[row, col] <= 0.0:
                continue
            x0 = int(round((col + 0.5) * field_config.width / cols))
            y0 = int(round((row + 0.5) * field_config.height / rows))
            params = {"duration": 1, "amplitude": 0.26, "sigma": 1.2}
            events.append(
                FluxEvent(
                    entity_id="R_IMP",
                    entity_type="rune",
                    start_time=0,
                    duration=1,
                    x0=x0,
                    y0=y0,
                    amplitude=0.26,
                    sigma=1.2,
                    params=params,
                )
            )
    return events


def sequence_events(
    rune_sequence: list[str],
    field_config: ExperimentalFieldConfig,
    rune_library: dict[str, RuneProfile],
    stagger: int = 2,
) -> list[FluxEvent]:
    center_x = field_config.width // 2
    center_y = field_config.height // 2
    offsets = [(-6, -2), (0, 0), (6, 2), (-4, 5), (4, -5)]
    events: list[FluxEvent] = []
    for index, rune_id in enumerate(rune_sequence):
        profile = rune_library[rune_id]
        dx, dy = offsets[index % len(offsets)]
        params = {
            "duration": 3 if rune_id != "R_SUS" else 5,
            "amplitude": profile.default_amplitude,
            "sigma": profile.default_sigma,
        }
        events.append(
            FluxEvent(
                entity_id=rune_id,
                entity_type="rune",
                start_time=1 + index * stagger,
                duration=int(params["duration"]),
                x0=center_x + dx,
                y0=center_y + dy,
                amplitude=float(params["amplitude"]),
                sigma=float(params["sigma"]),
                params=params,
            )
        )
    return events
