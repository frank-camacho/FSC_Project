from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from fsc.utils.serialization import utc_now

from .discretization import derive_relations, discretize_features
from .models import AudioObservation, ContinuousFeatures, WindowMetadata
from .segmentation import split_subwindows


EPS = 1e-8


@dataclass(slots=True)
class FeatureExtractor:
    config: dict

    def extract_observation(
        self,
        window: np.ndarray,
        sample_rate: int,
        source_type: str,
        source_name: str,
        window_start: float,
        window_end: float,
        observation_id: str,
        known_label: str | None = None,
        timestamp: str | None = None,
        raw_reference: str | None = None,
    ) -> AudioObservation:
        continuous = self.extract_continuous(window, sample_rate)
        discrete = discretize_features(continuous, self.config)
        relations = derive_relations(continuous, discrete, self.config)
        metadata = WindowMetadata(
            observation_id=observation_id,
            timestamp=timestamp or utc_now().isoformat(),
            source_type=source_type,
            source_name=source_name,
            sample_rate=sample_rate,
            window_start=window_start,
            window_end=window_end,
            known_label=known_label,
        )
        return AudioObservation(
            metadata=metadata,
            continuous=continuous,
            discrete=discrete,
            relations=relations,
            raw_reference=raw_reference,
        )

    def extract_continuous(self, window: np.ndarray, sample_rate: int) -> ContinuousFeatures:
        window = np.asarray(window, dtype=np.float32)
        audio_cfg = self.config["audio"]
        subwindows = split_subwindows(window, int(audio_cfg["subwindows"]))
        rms_energy = float(np.sqrt(np.mean(window**2) + EPS))
        peak_amplitude = float(np.max(np.abs(window)))
        crest_factor = float(peak_amplitude / (rms_energy + EPS))
        zero_crossing_rate = float(np.mean(np.diff(np.signbit(window)).astype(np.float32) != 0))

        spectrum = np.abs(np.fft.rfft(window))
        freqs = np.fft.rfftfreq(len(window), d=1.0 / sample_rate)
        valid = freqs >= audio_cfg["dominant_frequency_min_hz"]
        if np.any(valid) and np.any(spectrum[valid] > 0):
            dominant_idx = np.argmax(spectrum[valid])
            dominant_frequency = float(freqs[valid][dominant_idx])
        else:
            dominant_frequency = 0.0

        mag_sum = float(np.sum(spectrum) + EPS)
        spectral_centroid = float(np.sum(freqs * spectrum) / mag_sum)
        spectral_bandwidth = float(np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * spectrum) / mag_sum))
        cumsum = np.cumsum(spectrum)
        rolloff_idx = np.searchsorted(cumsum, audio_cfg["rolloff_percent"] * cumsum[-1]) if cumsum[-1] > 0 else 0
        spectral_rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)])
        spectral_flatness = float(np.exp(np.mean(np.log(spectrum + EPS))) / (np.mean(spectrum + EPS)))

        amplitude_envelope = np.abs(window)
        effective_mask = amplitude_envelope >= audio_cfg["effective_duration_threshold_relative"] * max(peak_amplitude, EPS)
        effective_duration = float(np.sum(effective_mask) / sample_rate)

        energy_series = np.asarray([np.sqrt(np.mean(chunk**2) + EPS) for chunk in subwindows], dtype=np.float32)
        freq_series = np.asarray([self._dominant_frequency(chunk, sample_rate) for chunk in subwindows], dtype=np.float32)
        steps = np.arange(len(subwindows), dtype=np.float32)
        energy_slope = float(np.polyfit(steps, energy_series, 1)[0]) if len(steps) > 1 else 0.0

        valid_freq_mask = freq_series > 0
        if np.count_nonzero(valid_freq_mask) > 1:
            frequency_slope = float(np.polyfit(steps[valid_freq_mask], freq_series[valid_freq_mask], 1)[0])
        else:
            frequency_slope = 0.0

        peak_height = audio_cfg["peak_threshold_relative"] * max(float(np.max(energy_series)), EPS)
        peaks, properties = signal.find_peaks(
            energy_series,
            height=peak_height,
            distance=max(int(audio_cfg["peak_distance_subwindows"]), 1),
        )
        peak_count = float(len(peaks))
        peak_interval = self._peak_interval_seconds(peaks, subwindows, sample_rate)
        energy_stability = float(np.std(energy_series))
        frequency_stability = float(np.std(freq_series[valid_freq_mask])) if np.any(valid_freq_mask) else float(sample_rate)
        periodicity_score = self._periodicity_score(window)

        return ContinuousFeatures(
            rms_energy=rms_energy,
            peak_amplitude=peak_amplitude,
            crest_factor=crest_factor,
            zero_crossing_rate=zero_crossing_rate,
            dominant_frequency=dominant_frequency,
            spectral_centroid=spectral_centroid,
            spectral_bandwidth=spectral_bandwidth,
            spectral_rolloff=spectral_rolloff,
            spectral_flatness=spectral_flatness,
            effective_duration=effective_duration,
            energy_slope=energy_slope,
            frequency_slope=frequency_slope,
            peak_count=peak_count,
            peak_interval=peak_interval,
            energy_stability=energy_stability,
            frequency_stability=frequency_stability,
            periodicity_score=periodicity_score,
        )

    def _dominant_frequency(self, chunk: np.ndarray, sample_rate: int) -> float:
        spectrum = np.abs(np.fft.rfft(chunk))
        freqs = np.fft.rfftfreq(len(chunk), d=1.0 / sample_rate)
        if len(freqs) <= 1 or np.max(spectrum[1:]) <= 0:
            return 0.0
        idx = int(np.argmax(spectrum[1:]) + 1)
        return float(freqs[idx])

    def _peak_interval_seconds(
        self,
        peaks: np.ndarray,
        subwindows: list[np.ndarray],
        sample_rate: int,
    ) -> float:
        if len(peaks) < 2:
            return 0.0
        subwindow_duration = len(subwindows[0]) / sample_rate if subwindows else 0.0
        return float(abs(peaks[1] - peaks[0]) * subwindow_duration)

    def _periodicity_score(self, window: np.ndarray) -> float:
        centered = window - np.mean(window)
        if np.max(np.abs(centered)) <= EPS:
            return 0.0
        corr = signal.correlate(centered, centered, mode="full")
        corr = corr[len(corr) // 2 :]
        corr /= np.max(corr) + EPS
        if len(corr) <= 2:
            return 0.0
        min_lag = 2
        max_lag = max(min(len(corr) - 1, len(window) // 4), min_lag + 1)
        return float(np.max(corr[min_lag:max_lag]))
