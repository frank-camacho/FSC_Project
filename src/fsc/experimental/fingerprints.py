from __future__ import annotations

import hashlib

import numpy as np
from scipy import ndimage

from .models import FieldFingerprint


def downsample_state_to_matrix(state: np.ndarray, target_shape: tuple[int, int]) -> list[list[int]]:
    abs_state = np.abs(state)
    zoom = (
        target_shape[0] / max(abs_state.shape[0], 1),
        target_shape[1] / max(abs_state.shape[1], 1),
    )
    reduced = ndimage.zoom(abs_state, zoom=zoom, order=1)
    threshold = float(np.mean(reduced) + 0.1 * np.std(reduced))
    binary = (reduced >= threshold).astype(int)
    return binary.tolist()


def build_fingerprint(state: np.ndarray, active_threshold: float, binary_size: int = 8) -> FieldFingerprint:
    abs_state = np.abs(state)
    total_energy = float(np.sum(abs_state**2))
    total_mass = float(np.sum(abs_state)) + 1e-8
    yy, xx = np.mgrid[0 : state.shape[0], 0 : state.shape[1]]
    centroid_x = float(np.sum(xx * abs_state) / total_mass) / max(state.shape[1] - 1, 1)
    centroid_y = float(np.sum(yy * abs_state) / total_mass) / max(state.shape[0] - 1, 1)
    adaptive_threshold = max(active_threshold, float(np.mean(abs_state) + 0.25 * np.std(abs_state)))
    active_fraction = float(np.mean(abs_state >= adaptive_threshold))
    symmetry_horizontal = float(1.0 - np.mean(np.abs(abs_state - np.flipud(abs_state))) / (np.mean(abs_state) + 1e-8))
    symmetry_vertical = float(1.0 - np.mean(np.abs(abs_state - np.fliplr(abs_state))) / (np.mean(abs_state) + 1e-8))
    polarity = float(np.mean(state) / (np.mean(abs_state) + 1e-8))
    gradient_y, gradient_x = np.gradient(abs_state)
    edge_energy = float(np.mean(np.sqrt(gradient_x**2 + gradient_y**2)))
    dispersion = weighted_dispersion(abs_state, centroid_x, centroid_y)
    binary_map = state_to_binary_map(abs_state, binary_size=binary_size, threshold=adaptive_threshold)
    vector = [
        total_energy / max(state.size, 1),
        active_fraction,
        centroid_x,
        centroid_y,
        symmetry_horizontal,
        symmetry_vertical,
        polarity,
        dispersion,
        edge_energy,
    ]
    return FieldFingerprint(
        vector=[float(value) for value in vector],
        binary_map=binary_map,
        energy=total_energy,
        active_fraction=active_fraction,
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        symmetry_horizontal=symmetry_horizontal,
        symmetry_vertical=symmetry_vertical,
        polarity=polarity,
    )


def state_to_binary_map(abs_state: np.ndarray, binary_size: int = 8, threshold: float | None = None) -> list[list[int]]:
    reduced = ndimage.zoom(
        abs_state,
        zoom=(binary_size / max(abs_state.shape[0], 1), binary_size / max(abs_state.shape[1], 1)),
        order=1,
    )
    effective_threshold = threshold if threshold is not None else float(np.mean(reduced))
    return (reduced >= effective_threshold).astype(int).tolist()


def fingerprint_similarity(a: FieldFingerprint, b: FieldFingerprint) -> float:
    vec_a = np.asarray(a.vector, dtype=np.float32)
    vec_b = np.asarray(b.vector, dtype=np.float32)
    norm = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    cosine = float(np.dot(vec_a, vec_b) / norm) if norm > 1e-8 else 0.0
    binary_a = np.asarray(a.binary_map, dtype=np.float32)
    binary_b = np.asarray(b.binary_map, dtype=np.float32)
    binary_similarity = float(1.0 - np.mean(np.abs(binary_a - binary_b)))
    return float(np.clip(0.58 * cosine + 0.42 * binary_similarity, 0.0, 1.0))


def matrix_similarity(a: list[list[int]] | np.ndarray, b: list[list[int]] | np.ndarray) -> float:
    arr_a = np.asarray(a, dtype=np.float32)
    arr_b = np.asarray(b, dtype=np.float32)
    if arr_a.shape != arr_b.shape:
        zoom = (
            arr_a.shape[0] / max(arr_b.shape[0], 1),
            arr_a.shape[1] / max(arr_b.shape[1], 1),
        )
        arr_b = ndimage.zoom(arr_b, zoom=zoom, order=0)
    return float(np.clip(1.0 - np.mean(np.abs(arr_a - arr_b)), 0.0, 1.0))


def fingerprint_attractor_id(fingerprint: FieldFingerprint) -> str:
    bits = "".join(str(bit) for row in fingerprint.binary_map for bit in row)
    digest = hashlib.sha1(bits.encode("ascii")).hexdigest()[:10].upper()
    return f"ATTR_{digest}"


def weighted_dispersion(abs_state: np.ndarray, centroid_x: float, centroid_y: float) -> float:
    total_mass = float(np.sum(abs_state)) + 1e-8
    yy, xx = np.mgrid[0 : abs_state.shape[0], 0 : abs_state.shape[1]]
    cx = centroid_x * max(abs_state.shape[1] - 1, 1)
    cy = centroid_y * max(abs_state.shape[0] - 1, 1)
    distances = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return float(np.sum(distances * abs_state) / total_mass) / max(max(abs_state.shape) - 1, 1)
