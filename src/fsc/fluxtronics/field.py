from __future__ import annotations

import numpy as np

from .models import FieldConfig


def _pad_state(state: np.ndarray, boundary: str) -> np.ndarray:
    if boundary == "wrap":
        return np.pad(state, 1, mode="wrap")
    if boundary == "zero":
        return np.pad(state, 1, mode="constant", constant_values=0.0)
    return np.pad(state, 1, mode="edge")


def laplacian_2d(state: np.ndarray, neighborhood: str, boundary: str) -> np.ndarray:
    padded = _pad_state(state, boundary)
    center = padded[1:-1, 1:-1]
    north = padded[:-2, 1:-1]
    south = padded[2:, 1:-1]
    west = padded[1:-1, :-2]
    east = padded[1:-1, 2:]
    if neighborhood == "moore":
        nw = padded[:-2, :-2]
        ne = padded[:-2, 2:]
        sw = padded[2:, :-2]
        se = padded[2:, 2:]
        return north + south + west + east + nw + ne + sw + se - 8.0 * center
    return north + south + west + east - 4.0 * center


def nonlinearity(state: np.ndarray, mode: str) -> np.ndarray:
    if mode == "identity":
        return state
    if mode == "cubic":
        return state - state**3
    return np.tanh(state)


class FieldIntegrator:
    def __init__(self, config: FieldConfig) -> None:
        self.config = config

    def initial_state(self) -> np.ndarray:
        return np.zeros((self.config.height, self.config.width), dtype=np.float32)

    def step(self, state: np.ndarray, injection: np.ndarray) -> np.ndarray:
        lap = laplacian_2d(state, self.config.laplacian, self.config.boundary)
        nonlinear = nonlinearity(state, self.config.nonlinearity)
        next_state = (
            self.config.alpha * state
            + self.config.dt * self.config.beta * lap
            + self.config.dt * self.config.gamma * nonlinear
            + self.config.dt * self.config.eta * injection
        )
        if self.config.state_clip is not None:
            next_state = np.clip(next_state, -float(self.config.state_clip), float(self.config.state_clip))
        return next_state.astype(np.float32)
