from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(slots=True)
class AudioWindow:
    start_sample: int
    end_sample: int
    samples: np.ndarray

    @property
    def duration(self) -> int:
        return self.end_sample - self.start_sample


def sliding_windows(audio: np.ndarray, window_size: int, hop_length: int) -> list[AudioWindow]:
    if len(audio) == 0:
        raise ValueError("Audio is empty.")
    if len(audio) < window_size:
        pad_width = window_size - len(audio)
        audio = np.pad(audio, (0, pad_width))
    windows: list[AudioWindow] = []
    for start in range(0, max(len(audio) - window_size + 1, 1), hop_length):
        end = start + window_size
        if end > len(audio):
            break
        windows.append(AudioWindow(start_sample=start, end_sample=end, samples=audio[start:end]))
    if not windows:
        windows.append(AudioWindow(0, window_size, audio[:window_size]))
    return windows


def split_subwindows(audio: np.ndarray, parts: int) -> list[np.ndarray]:
    if parts <= 1:
        return [audio]
    return [chunk.astype(np.float32) for chunk in np.array_split(audio, parts)]


def stitch_buffer(chunks: Iterable[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(chunk, dtype=np.float32) for chunk in chunks], axis=0)
