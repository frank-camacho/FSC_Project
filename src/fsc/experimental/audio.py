from __future__ import annotations

import math
import platform
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy import signal

import fsc.utils.audio as audio_utils
from fsc.utils.serialization import dump_json, utc_now

from .models import AudioToneEvent, AudibleAudioConfig, RuneProfile


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class AudibleWaveSubsystem:
    def __init__(self, audio_config: AudibleAudioConfig, rune_library: dict[str, RuneProfile]) -> None:
        self.audio_config = audio_config
        self.rune_library = rune_library

    def list_audio_devices(self, output_dir: str | Path | None = None) -> dict[str, Any]:
        payload = audio_utils.enumerate_audio_devices()
        if output_dir is not None:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            dump_json(output_path / "audio_devices.json", payload)
        return payload

    def run_audio_diagnostics(self, output_dir: str | Path) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        devices = self.list_audio_devices(output_path)
        runtime = self.resolve_runtime_context()
        payload = {
            "timestamp": utc_now(),
            "platform": platform.platform(),
            "modes": self.mode_summary(),
            "mode_expectations": mode_expectations(),
            "sounddevice_runtime": audio_utils.sounddevice_runtime_info(),
            "selected_devices": runtime["selected_devices"],
            "loopback_candidate": runtime["loopback_candidate"],
            "sample_rate_plan": runtime["sample_rate_plan"],
            "os_processing_diagnostics": runtime["os_processing_diagnostics"],
            "device_inventory_summary": {
                "device_count": len(devices.get("devices", [])),
                "default_input_device": devices.get("default_input_device"),
                "default_output_device": devices.get("default_output_device"),
            },
        }
        dump_json(output_path / "audio_diagnostics.json", payload)
        return payload

    def emit_rune_sequence(
        self,
        rune_sequence: list[str],
        output_dir: str | Path,
        pattern_label: str,
        play_audio: bool = False,
        monitor_microphone: bool | None = None,
    ) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        runtime = self.resolve_runtime_context()
        sample_rate = int(runtime["sample_rate_plan"]["playback"]["effective_sample_rate"])
        trace = self.build_trace(rune_sequence, pattern_label)
        waveform = self.synthesize(trace, sample_rate=sample_rate)
        wav_path = output_path / "audible_trace.wav"
        audio_utils.save_audio(wav_path, waveform, sample_rate)
        spectrogram_path = output_path / "audible_trace_spectrogram.png"
        save_spectrogram(waveform, sample_rate, spectrogram_path)

        capture_enabled = self.audio_config.monitor_microphone if monitor_microphone is None else monitor_microphone
        mic_requested = bool(capture_enabled or self.audio_config.mic_capture_mode or self.audio_config.mic_capture_enabled)
        loopback_requested = bool(self.audio_config.loopback_capture_mode or self.audio_config.loopback_enabled)

        playback_status = "disabled"
        capture_results: dict[str, Any] = {}
        if play_audio and self.audio_config.audible_wave_mode and not self.audio_config.simulation_mode:
            if loopback_requested:
                capture_results["loopback"] = self._capture_playback_mode(
                    waveform,
                    output_path,
                    runtime,
                    mode="loopback",
                    label="audible_trace",
                    expected_frequencies=[event.frequency_hz for event in trace],
                )
            if mic_requested:
                capture_results["microphone"] = self._capture_playback_mode(
                    waveform,
                    output_path,
                    runtime,
                    mode="microphone",
                    label="audible_trace",
                    expected_frequencies=[event.frequency_hz for event in trace],
                )
            if not capture_results:
                playback_status = self._play_waveform_only(waveform, runtime)
            else:
                statuses = [str(result.get("status", "unknown")) for result in capture_results.values()]
                playback_status = " / ".join(statuses)
        elif self.audio_config.simulation_mode:
            playback_status = "simulation_only"

        payload = {
            "timestamp": utc_now(),
            "simulation_mode": self.audio_config.simulation_mode,
            "audible_wave_mode": self.audio_config.audible_wave_mode,
            "loopback_capture_mode": self.audio_config.loopback_capture_mode,
            "mic_capture_mode": self.audio_config.mic_capture_mode,
            "modes": self.mode_summary(),
            "mode_expectations": mode_expectations(),
            "requested_sample_rate": self.audio_config.sample_rate,
            "effective_sample_rate": sample_rate,
            "sample_rate": sample_rate,
            "base_frequency": self.audio_config.base_frequency,
            "modulation_frequency": self.audio_config.modulation_frequency,
            "frequency_mapping": resolved_frequency_mapping(self.audio_config, self.rune_library),
            "amplitude": self.audio_config.amplitude,
            "duration": self.audio_config.duration,
            "output_device": runtime["selected_devices"]["output"],
            "input_device": runtime["selected_devices"]["input"],
            "loopback_candidate": runtime["loopback_candidate"],
            "os_processing_diagnostics": runtime["os_processing_diagnostics"],
            "events": [
                {
                    "rune_id": event.rune_id,
                    "frequency_hz": event.frequency_hz,
                    "start_time": event.start_time,
                    "duration": event.duration,
                    "amplitude": event.amplitude,
                    "pattern_label": event.pattern_label,
                }
                for event in trace
            ],
            "emission_analysis": sequence_detection_report(
                waveform,
                waveform,
                [event.frequency_hz for event in trace],
                sample_rate,
                duration=self.audio_config.duration,
                inter_tone_gap=self.audio_config.inter_tone_gap,
            ),
            "wav_path": str(wav_path),
            "spectrogram_path": str(spectrogram_path),
            "playback_status": playback_status,
            "capture_results": capture_results,
            "microphone_capture_path": str(capture_results.get("microphone", {}).get("capture_path", "")),
            "microphone_response": capture_results.get("microphone", {}).get("analysis"),
        }
        dump_json(output_path / "audio_trace.json", payload)
        return payload

    def run_tone_test(
        self,
        output_dir: str | Path,
        frequency: float | None = None,
        duration: float | None = None,
    ) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        diagnostics = self.run_audio_diagnostics(output_path)
        runtime = self.resolve_runtime_context()
        sample_rate = int(runtime["sample_rate_plan"]["playback"]["effective_sample_rate"])
        tone_duration = float(duration if duration is not None else self.audio_config.audio_test_duration)
        frequencies = [float(frequency)] if frequency is not None else [float(value) for value in self.audio_config.tone_test_frequencies]

        tone_results: list[dict[str, Any]] = []
        for tone_hz in frequencies:
            clamped = clamp_frequency(tone_hz)
            emitted = synthesize_pure_tone(
                clamped,
                tone_duration,
                sample_rate,
                amplitude=self.audio_config.amplitude,
            )
            tone_name = f"tone_{int(round(clamped))}hz"
            emitted_path = output_path / f"{tone_name}_emitted.wav"
            audio_utils.save_audio(emitted_path, emitted, sample_rate)
            save_spectrogram(emitted, sample_rate, output_path / f"{tone_name}_emitted_spectrogram.png")
            emission_analysis = analyze_signal(emitted, sample_rate, expected_frequency=clamped)

            captures: dict[str, Any] = {}
            if self.audio_config.audible_wave_mode and not self.audio_config.simulation_mode:
                captures["loopback"] = self._capture_playback_mode(
                    emitted,
                    output_path,
                    runtime,
                    mode="loopback",
                    label=tone_name,
                    expected_frequencies=[clamped],
                )
                captures["microphone"] = self._capture_playback_mode(
                    emitted,
                    output_path,
                    runtime,
                    mode="microphone",
                    label=tone_name,
                    expected_frequencies=[clamped],
                )
            tone_results.append(
                {
                    "expected_frequency_hz": clamped,
                    "duration_seconds": tone_duration,
                    "emission": emission_analysis,
                    "captures": captures,
                }
            )

        sequence_result = self.run_sequence_test(
            output_path,
            frequencies=frequencies,
            duration=tone_duration,
            diagnostics=diagnostics,
            runtime=runtime,
        )
        comparison = build_loopback_vs_mic_comparison(tone_results)

        payload = {
            "timestamp": utc_now(),
            "modes": self.mode_summary(),
            "sample_rate": sample_rate,
            "tone_results": tone_results,
            "sequence_test": sequence_result,
            "diagnostics_summary": diagnostics["os_processing_diagnostics"],
        }
        dump_json(output_path / "tone_test_results.json", payload)
        dump_json(output_path / "loopback_vs_mic_comparison.json", comparison)
        return payload

    def run_sequence_test(
        self,
        output_dir: str | Path,
        frequencies: list[float] | None = None,
        duration: float | None = None,
        diagnostics: dict[str, Any] | None = None,
        runtime: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        runtime = runtime or self.resolve_runtime_context()
        sample_rate = int(runtime["sample_rate_plan"]["playback"]["effective_sample_rate"])
        tone_duration = float(duration if duration is not None else self.audio_config.audio_test_duration)
        sequence = [clamp_frequency(value) for value in (frequencies or self.audio_config.tone_test_frequencies)]
        emitted = build_frequency_sequence(
            sequence,
            duration=tone_duration,
            sample_rate=sample_rate,
            amplitude=self.audio_config.amplitude,
            inter_tone_gap=self.audio_config.inter_tone_gap,
        )
        emitted_path = output_path / "tone_sequence_emitted.wav"
        audio_utils.save_audio(emitted_path, emitted, sample_rate)
        save_spectrogram(emitted, sample_rate, output_path / "tone_sequence_emitted_spectrogram.png")

        captures: dict[str, Any] = {}
        if self.audio_config.audible_wave_mode and not self.audio_config.simulation_mode:
            captures["loopback"] = self._capture_playback_mode(
                emitted,
                output_path,
                runtime,
                mode="loopback",
                label="tone_sequence",
                expected_frequencies=sequence,
            )
            captures["microphone"] = self._capture_playback_mode(
                emitted,
                output_path,
                runtime,
                mode="microphone",
                label="tone_sequence",
                expected_frequencies=sequence,
            )

        payload = {
            "timestamp": utc_now(),
            "expected_sequence_hz": sequence,
            "duration_seconds": tone_duration,
            "inter_tone_gap": self.audio_config.inter_tone_gap,
            "emission_sequence_report": sequence_detection_report(
                emitted,
                emitted,
                sequence,
                sample_rate,
                duration=tone_duration,
                inter_tone_gap=self.audio_config.inter_tone_gap,
            ),
            "captures": {
                mode: result.get("sequence_report", {})
                for mode, result in captures.items()
            },
            "diagnostics_summary": diagnostics["os_processing_diagnostics"] if diagnostics else runtime["os_processing_diagnostics"],
        }
        dump_json(output_path / "sequence_test_results.json", payload)
        return payload

    def resolve_runtime_context(self) -> dict[str, Any]:
        devices = audio_utils.enumerate_audio_devices()
        preferred_input = self.audio_config.input_device
        preferred_output = self.audio_config.output_device
        if preferred_input in (None, ""):
            preferred_input = audio_utils.choose_preferred_device("input")
        if preferred_output in (None, ""):
            preferred_output = audio_utils.choose_preferred_device("output")
        input_index = audio_utils.resolve_device(preferred_input, kind="input")
        output_index = audio_utils.resolve_device(preferred_output, kind="output")
        input_info = audio_utils.query_device_details(input_index, kind="input")
        output_info = audio_utils.query_device_details(output_index, kind="output")
        loopback_candidate = audio_utils.find_loopback_input_device(output_index)

        mic_sample_rate_plan = audio_utils.select_preferred_sample_rate(
            requested_sample_rate=self.audio_config.sample_rate,
            input_device=input_index,
            output_device=output_index,
        )
        loopback_sample_rate_plan = audio_utils.select_preferred_sample_rate(
            requested_sample_rate=self.audio_config.sample_rate,
            input_device=None if loopback_candidate is None else loopback_candidate["index"],
            output_device=output_index,
        )
        playback_plan = audio_utils.select_preferred_sample_rate(
            requested_sample_rate=self.audio_config.sample_rate,
            output_device=output_index,
        )

        os_processing = build_os_processing_diagnostics(
            input_device=input_info,
            output_device=output_info,
            loopback_candidate=loopback_candidate,
            mic_sample_rate_plan=mic_sample_rate_plan,
            loopback_sample_rate_plan=loopback_sample_rate_plan,
        )
        return {
            "devices": devices,
            "selected_devices": {
                "input": input_info,
                "output": output_info,
            },
            "loopback_candidate": loopback_candidate,
            "sample_rate_plan": {
                "microphone": mic_sample_rate_plan,
                "loopback": loopback_sample_rate_plan,
                "playback": playback_plan,
            },
            "output_extra_settings": audio_utils.wasapi_settings_if_available(output_index, kind="output"),
            "mic_input_extra_settings": audio_utils.wasapi_settings_if_available(input_index, kind="input"),
            "loopback_input_extra_settings": audio_utils.wasapi_settings_if_available(
                None if loopback_candidate is None else loopback_candidate["index"],
                kind="input",
            ),
            "os_processing_diagnostics": os_processing,
        }

    def build_trace(self, rune_sequence: list[str], pattern_label: str) -> list[AudioToneEvent]:
        mapping = resolved_frequency_mapping(self.audio_config, self.rune_library)
        trace: list[AudioToneEvent] = []
        current_time = 0.0
        for rune_id in rune_sequence:
            frequency = clamp_frequency(mapping.get(rune_id, self.audio_config.base_frequency))
            trace.append(
                AudioToneEvent(
                    rune_id=rune_id,
                    frequency_hz=frequency,
                    start_time=current_time,
                    duration=self.audio_config.duration,
                    amplitude=self.audio_config.amplitude,
                    pattern_label=pattern_label,
                )
            )
            current_time += self.audio_config.duration + self.audio_config.inter_tone_gap
        return trace

    def synthesize(self, trace: list[AudioToneEvent], sample_rate: int | None = None) -> np.ndarray:
        effective_sample_rate = int(sample_rate or self.audio_config.sample_rate)
        if not trace:
            return np.zeros(1, dtype=np.float32)
        total_duration = trace[-1].start_time + trace[-1].duration
        total_samples = max(int(np.ceil(total_duration * effective_sample_rate)), 1)
        waveform = np.zeros(total_samples, dtype=np.float32)
        for event in trace:
            segment = synthesize_rune_tone(event, self.audio_config, effective_sample_rate)
            start = int(round(event.start_time * effective_sample_rate))
            end = min(start + len(segment), total_samples)
            waveform[start:end] += segment[: end - start]
        peak = float(np.max(np.abs(waveform)))
        if peak > 0.98:
            waveform = waveform / peak * 0.98
        return waveform.astype(np.float32)

    def mode_summary(self) -> dict[str, Any]:
        return {
            "simulation_mode": self.audio_config.simulation_mode,
            "audible_wave_mode": self.audio_config.audible_wave_mode,
            "loopback_capture_mode": self.audio_config.loopback_capture_mode,
            "mic_capture_mode": self.audio_config.mic_capture_mode,
            "loopback_enabled": self.audio_config.loopback_enabled,
            "mic_capture_enabled": self.audio_config.mic_capture_enabled,
            "echo_diagnostics_enabled": self.audio_config.echo_diagnostics_enabled,
        }

    def _play_waveform_only(self, waveform: np.ndarray, runtime: dict[str, Any]) -> str:
        try:
            audio_utils.play_audio(
                waveform,
                int(runtime["sample_rate_plan"]["playback"]["effective_sample_rate"]),
                device=None if runtime["selected_devices"]["output"] is None else runtime["selected_devices"]["output"]["index"],
                extra_settings=runtime["output_extra_settings"],
            )
            return "played"
        except Exception as exc:  # pragma: no cover - hardware dependent
            return f"playback_failed: {exc}"

    def _capture_playback_mode(
        self,
        waveform: np.ndarray,
        output_dir: Path,
        runtime: dict[str, Any],
        *,
        mode: str,
        label: str,
        expected_frequencies: list[float],
    ) -> dict[str, Any]:
        capture_dir = output_dir / f"{label}_{mode}"
        capture_dir.mkdir(parents=True, exist_ok=True)

        if mode == "loopback":
            capture_device = runtime["loopback_candidate"]
            if capture_device is None:
                return {
                    "status": "loopback_unavailable",
                    "capture_mode": mode,
                    "notes": [
                        "No loopback-capable input endpoint was exposed by the OS/driver.",
                        "On Windows this commonly means Stereo Mix / loopback is disabled or not provided by the driver.",
                    ],
                }
            sample_rate = int(runtime["sample_rate_plan"]["loopback"]["effective_sample_rate"])
            input_extra = runtime["loopback_input_extra_settings"]
        else:
            capture_device = runtime["selected_devices"]["input"]
            if capture_device is None:
                return {
                    "status": "input_unavailable",
                    "capture_mode": mode,
                    "notes": [
                        "No explicit input device could be resolved for microphone capture.",
                    ],
                }
            sample_rate = int(runtime["sample_rate_plan"]["microphone"]["effective_sample_rate"])
            input_extra = runtime["mic_input_extra_settings"]

        playback_waveform = waveform
        playback_sample_rate = int(runtime["sample_rate_plan"]["playback"]["effective_sample_rate"])
        if playback_sample_rate != sample_rate:
            playback_waveform = audio_utils.resample_audio(playback_waveform, playback_sample_rate, sample_rate)
            playback_sample_rate = sample_rate

        try:
            recorded = audio_utils.play_and_record(
                playback_waveform,
                playback_sample_rate,
                input_device=capture_device["index"],
                output_device=None if runtime["selected_devices"]["output"] is None else runtime["selected_devices"]["output"]["index"],
                input_extra_settings=input_extra,
                output_extra_settings=runtime["output_extra_settings"],
            )
        except Exception as exc:  # pragma: no cover - hardware dependent
            return {
                "status": f"capture_failed: {exc}",
                "capture_mode": mode,
                "input_device": capture_device,
                "output_device": runtime["selected_devices"]["output"],
            }

        capture_path = capture_dir / f"{label}_{mode}.wav"
        audio_utils.save_audio(capture_path, recorded, playback_sample_rate)
        spectrogram_path = capture_dir / f"{label}_{mode}_spectrogram.png"
        save_spectrogram(recorded, playback_sample_rate, spectrogram_path)
        analysis = analyze_signal(
            recorded,
            playback_sample_rate,
            expected_frequency=expected_frequencies[0] if len(expected_frequencies) == 1 else None,
        )
        sequence_report = sequence_detection_report(
            playback_waveform,
            recorded,
            expected_frequencies,
            playback_sample_rate,
            duration=self.audio_config.audio_test_duration if label.startswith("tone_") else self.audio_config.duration,
            inter_tone_gap=self.audio_config.inter_tone_gap,
        )
        return {
            "status": "captured",
            "capture_mode": mode,
            "input_device": capture_device,
            "output_device": runtime["selected_devices"]["output"],
            "sample_rate": playback_sample_rate,
            "capture_path": str(capture_path),
            "spectrogram_path": str(spectrogram_path),
            "analysis": analysis,
            "sequence_report": sequence_report,
        }


def synthesize_rune_tone(event: AudioToneEvent, config: AudibleAudioConfig, sample_rate: int) -> np.ndarray:
    samples = max(int(round(event.duration * sample_rate)), 1)
    time_axis = np.arange(samples, dtype=np.float32) / sample_rate
    base_freq = clamp_frequency(event.frequency_hz)
    modulation = np.sin(2.0 * np.pi * config.modulation_frequency * time_axis)

    if event.rune_id == "R_OSC":
        instantaneous = base_freq * (1.0 + 0.08 * modulation)
        phase = 2.0 * np.pi * np.cumsum(instantaneous) / sample_rate
        tone = np.sin(phase) * (0.55 + 0.45 * modulation)
    elif event.rune_id == "R_ASC":
        instantaneous = np.linspace(base_freq * 0.82, base_freq * 1.18, samples, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(instantaneous) / sample_rate
        tone = np.sin(phase)
    elif event.rune_id == "R_DBL":
        tone = np.sin(2.0 * np.pi * base_freq * time_axis)
        gate = np.zeros_like(time_axis)
        midpoint = samples // 2
        gate[: max(midpoint // 2, 1)] = 1.0
        gate[midpoint : midpoint + max((samples - midpoint) // 2, 1)] = 1.0
        tone = tone * gate
    elif event.rune_id == "R_IMP":
        tone = np.sin(2.0 * np.pi * base_freq * time_axis) * np.exp(-5.0 * time_axis / max(event.duration, 1e-6))
    else:
        tone = np.sin(2.0 * np.pi * base_freq * time_axis)

    envelope = np.hanning(samples) if samples > 4 else np.ones(samples, dtype=np.float32)
    return (event.amplitude * tone * envelope).astype(np.float32)


def synthesize_pure_tone(
    frequency_hz: float,
    duration: float,
    sample_rate: int,
    *,
    amplitude: float,
) -> np.ndarray:
    samples = max(int(round(duration * sample_rate)), 1)
    time_axis = np.arange(samples, dtype=np.float32) / sample_rate
    tone = np.sin(2.0 * np.pi * clamp_frequency(frequency_hz) * time_axis)
    envelope = np.hanning(samples) if samples > 4 else np.ones(samples, dtype=np.float32)
    return (amplitude * tone * envelope).astype(np.float32)


def build_frequency_sequence(
    frequencies: list[float],
    *,
    duration: float,
    sample_rate: int,
    amplitude: float,
    inter_tone_gap: float,
) -> np.ndarray:
    segments: list[np.ndarray] = []
    gap_samples = int(round(inter_tone_gap * sample_rate))
    gap = np.zeros(max(gap_samples, 0), dtype=np.float32)
    for index, freq in enumerate(frequencies):
        segments.append(synthesize_pure_tone(freq, duration, sample_rate, amplitude=amplitude))
        if index < len(frequencies) - 1 and gap_samples > 0:
            segments.append(gap.copy())
    if not segments:
        return np.zeros(1, dtype=np.float32)
    return np.concatenate(segments).astype(np.float32)


def resolved_frequency_mapping(config: AudibleAudioConfig, rune_library: dict[str, RuneProfile]) -> dict[str, float]:
    mapping: dict[str, float] = {}
    for rune_id, profile in rune_library.items():
        mapping[rune_id] = clamp_frequency(config.frequency_mapping.get(rune_id, config.base_frequency * profile.frequency_ratio))
    return mapping


def clamp_frequency(frequency: float) -> float:
    return float(np.clip(frequency, 150.0, 5000.0))


def save_spectrogram(waveform: np.ndarray, sample_rate: int, output_path: str | Path) -> None:
    frequencies, times, spectrogram = signal.spectrogram(waveform, sample_rate)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.pcolormesh(times, frequencies, 10.0 * np.log10(spectrogram + 1e-10), shading="auto")
    ax.set_ylim(0, 5000)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Audible FSC Trace")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def analyze_microphone_response(recorded: np.ndarray, sample_rate: int) -> dict[str, Any]:
    analysis = analyze_signal(recorded, sample_rate)
    return {
        "detected_frequencies_hz": analysis["top_frequencies_hz"],
        "capture_rms": analysis["rms"],
        "dominant_frequency_hz": analysis["dominant_frequency_hz"],
        "snr_db": analysis["snr_db"],
    }


def analyze_signal(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    expected_frequency: float | None = None,
) -> dict[str, Any]:
    mono = audio_utils.ensure_mono(np.asarray(waveform, dtype=np.float32))
    if mono.size == 0:
        return {
            "dominant_frequency_hz": 0.0,
            "top_frequencies_hz": [],
            "absolute_error_hz": None,
            "rms": 0.0,
            "peak": 0.0,
            "snr_db": None,
        }

    rms = float(np.sqrt(np.mean(mono**2)))
    peak = float(np.max(np.abs(mono)))
    windowed = mono * np.hanning(len(mono))
    nfft = int(2 ** math.ceil(math.log2(max(len(windowed), 1))) * 4)
    spectrum = np.abs(np.fft.rfft(windowed, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sample_rate)
    valid = (freqs >= 150.0) & (freqs <= 5000.0)
    if not np.any(valid):
        return {
            "dominant_frequency_hz": 0.0,
            "top_frequencies_hz": [],
            "absolute_error_hz": None if expected_frequency is None else float(abs(expected_frequency)),
            "rms": rms,
            "peak": peak,
            "snr_db": None,
        }

    valid_spectrum = spectrum[valid]
    valid_freqs = freqs[valid]
    peak_idx = int(np.argmax(valid_spectrum))
    dominant_frequency = interpolated_peak_frequency(valid_freqs, valid_spectrum, peak_idx)
    top_indices = np.argsort(valid_spectrum)[-5:][::-1]
    top_frequencies = [float(valid_freqs[index]) for index in top_indices]
    noise_floor = estimate_noise_floor(valid_spectrum, peak_idx)
    snr_db = None if noise_floor <= 1e-8 else float(20.0 * np.log10(max(float(valid_spectrum[peak_idx]), 1e-8) / noise_floor))
    return {
        "dominant_frequency_hz": dominant_frequency,
        "top_frequencies_hz": top_frequencies,
        "absolute_error_hz": None if expected_frequency is None else float(abs(dominant_frequency - expected_frequency)),
        "rms": rms,
        "peak": peak,
        "snr_db": snr_db,
    }


def interpolated_peak_frequency(freqs: np.ndarray, spectrum: np.ndarray, peak_idx: int) -> float:
    if peak_idx <= 0 or peak_idx >= len(spectrum) - 1:
        return float(freqs[peak_idx])
    left = float(np.log(max(spectrum[peak_idx - 1], 1e-12)))
    center = float(np.log(max(spectrum[peak_idx], 1e-12)))
    right = float(np.log(max(spectrum[peak_idx + 1], 1e-12)))
    denominator = left - 2.0 * center + right
    if abs(denominator) < 1e-12:
        return float(freqs[peak_idx])
    offset = 0.5 * (left - right) / denominator
    step = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
    return float(freqs[peak_idx] + offset * step)


def estimate_noise_floor(spectrum: np.ndarray, peak_idx: int, exclusion_radius: int = 4) -> float:
    mask = np.ones(len(spectrum), dtype=bool)
    start = max(peak_idx - exclusion_radius, 0)
    end = min(peak_idx + exclusion_radius + 1, len(spectrum))
    mask[start:end] = False
    residual = spectrum[mask]
    if residual.size == 0:
        return 0.0
    return float(np.median(residual))


def estimate_delay_samples(reference: np.ndarray, captured: np.ndarray) -> int:
    ref = audio_utils.ensure_mono(np.asarray(reference, dtype=np.float32))
    cap = audio_utils.ensure_mono(np.asarray(captured, dtype=np.float32))
    if ref.size == 0 or cap.size == 0:
        return 0
    length = min(ref.size, cap.size)
    ref = ref[:length] - float(np.mean(ref[:length]))
    cap = cap[:length] - float(np.mean(cap[:length]))
    correlation = signal.correlate(cap, ref, mode="full", method="fft")
    lag = int(np.argmax(correlation) - (len(ref) - 1))
    return lag


def sequence_detection_report(
    reference_waveform: np.ndarray,
    captured_waveform: np.ndarray,
    expected_frequencies: list[float],
    sample_rate: int,
    *,
    duration: float,
    inter_tone_gap: float,
) -> dict[str, Any]:
    lag_samples = estimate_delay_samples(reference_waveform, captured_waveform)
    tone_samples = max(int(round(duration * sample_rate)), 1)
    stride = tone_samples + int(round(inter_tone_gap * sample_rate))
    segments: list[dict[str, Any]] = []
    matches = []
    for index, expected in enumerate(expected_frequencies):
        start = index * stride + lag_samples
        end = start + tone_samples
        segment = safe_slice(captured_waveform, start, end)
        analysis = analyze_signal(segment, sample_rate, expected_frequency=expected)
        is_match = frequency_match(expected, float(analysis["dominant_frequency_hz"]))
        matches.append(is_match)
        segments.append(
            {
                "index": index,
                "expected_frequency_hz": expected,
                "detected_frequency_hz": analysis["dominant_frequency_hz"],
                "absolute_error_hz": analysis["absolute_error_hz"],
                "match": is_match,
                "rms": analysis["rms"],
                "snr_db": analysis["snr_db"],
            }
        )
    return {
        "lag_samples": lag_samples,
        "lag_seconds": float(lag_samples / sample_rate),
        "segments": segments,
        "order_match": all(matches) if segments else False,
    }


def safe_slice(waveform: np.ndarray, start: int, end: int) -> np.ndarray:
    if end <= 0 or start >= len(waveform):
        return np.zeros(1, dtype=np.float32)
    clamped_start = max(start, 0)
    clamped_end = min(end, len(waveform))
    if clamped_end <= clamped_start:
        return np.zeros(1, dtype=np.float32)
    return np.asarray(waveform[clamped_start:clamped_end], dtype=np.float32)


def frequency_match(expected_hz: float, detected_hz: float) -> bool:
    tolerance = max(12.0, expected_hz * 0.03)
    return abs(expected_hz - detected_hz) <= tolerance


def mode_expectations() -> dict[str, Any]:
    return {
        "simulation_mode": {
            "emits": "No physical audio. The subsystem only synthesizes waveforms and writes artifacts.",
            "captures": "No physical capture is expected.",
        },
        "audible_wave_mode": {
            "emits": "Physical playback to the selected output device inside the audible range.",
            "captures": "None by itself. Pair with microphone or loopback mode for validation.",
        },
        "loopback_capture_mode": {
            "emits": "Replays the audible signal through the output stack.",
            "captures": "Attempts self-capture from a loopback-capable endpoint such as Stereo Mix or equivalent exposure.",
        },
        "mic_capture_mode": {
            "emits": "Replays the audible signal through the output stack.",
            "captures": "Captures environmental audio through the selected microphone path.",
        },
    }


def build_os_processing_diagnostics(
    *,
    input_device: dict[str, Any] | None,
    output_device: dict[str, Any] | None,
    loopback_candidate: dict[str, Any] | None,
    mic_sample_rate_plan: dict[str, Any],
    loopback_sample_rate_plan: dict[str, Any],
) -> dict[str, Any]:
    warnings: list[str] = []
    risks: list[dict[str, str]] = []

    if platform.system().lower() == "windows":
        warnings.append(
            "Windows detected. Communications mode, driver enhancements, AGC, noise suppression and echo cancellation can bias microphone measurements."
        )
        risks.extend(
            [
                {
                    "kind": "communications_mode_processing",
                    "level": "possible",
                    "reason": "Windows communications processing can attenuate or reshape playback during capture sessions.",
                },
                {
                    "kind": "voice_enhancement",
                    "level": "possible",
                    "reason": "Laptop microphone stacks often prioritize speech and may suppress steady tones or feedback.",
                },
            ]
        )

    if input_device is not None:
        input_name = str(input_device["name"]).lower()
        if any(token in input_name for token in ["digital microphone", "smart sound", "intel", "array"]):
            warnings.append(
                f"Input device '{input_device['name']}' looks like an integrated microphone array and may apply beamforming, AGC or noise suppression."
            )
            risks.append(
                {
                    "kind": "automatic_gain_control",
                    "level": "possible",
                    "reason": "Integrated microphone arrays frequently apply AGC and denoising in hardware or the Windows audio stack.",
                }
            )
        if str(input_device.get("hostapi_name", "")).lower() != "windows wasapi":
            warnings.append(
                "Microphone capture is not using a Windows WASAPI endpoint. Prefer WASAPI when validating exact playback/capture paths."
            )

    if output_device is not None and str(output_device.get("hostapi_name", "")).lower() != "windows wasapi":
        warnings.append("Output playback is not using a Windows WASAPI endpoint. Shared-mode resampling and mixing may occur.")

    if loopback_candidate is None:
        warnings.append(
            "No Stereo Mix / loopback-style input device was exposed. Self-capture may be blocked by driver policy or unavailable on this hardware."
        )
        risks.append(
            {
                "kind": "loopback_restriction",
                "level": "likely",
                "reason": "No loopback-capable endpoint was detected in the device inventory.",
            }
        )

    if mic_sample_rate_plan.get("fallback_applied"):
        warnings.append(
            f"Requested microphone sample rate {mic_sample_rate_plan['requested_sample_rate']} Hz was not a clean common rate. Falling back to {mic_sample_rate_plan['effective_sample_rate']} Hz."
        )

    if loopback_sample_rate_plan.get("fallback_applied"):
        warnings.append(
            f"Requested loopback sample rate {loopback_sample_rate_plan['requested_sample_rate']} Hz was not a clean common rate. Falling back to {loopback_sample_rate_plan['effective_sample_rate']} Hz."
        )

    return {
        "warnings": warnings,
        "risks": risks,
        "loopback_candidate_available": loopback_candidate is not None,
        "microphone_capture_path_validity": "uncertain" if input_device is None else "available",
    }


def build_loopback_vs_mic_comparison(tone_results: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for result in tone_results:
        captures = result.get("captures", {})
        loopback = captures.get("loopback", {})
        microphone = captures.get("microphone", {})
        rows.append(
            {
                "expected_frequency_hz": result["expected_frequency_hz"],
                "loopback_detected_hz": loopback.get("analysis", {}).get("dominant_frequency_hz"),
                "loopback_error_hz": loopback.get("analysis", {}).get("absolute_error_hz"),
                "microphone_detected_hz": microphone.get("analysis", {}).get("dominant_frequency_hz"),
                "microphone_error_hz": microphone.get("analysis", {}).get("absolute_error_hz"),
                "loopback_status": loopback.get("status", "missing"),
                "microphone_status": microphone.get("status", "missing"),
            }
        )
    return {
        "tone_count": len(rows),
        "rows": rows,
        "loopback_success_count": sum(
            1
            for row in rows
            if row["loopback_error_hz"] is not None
            and row["loopback_detected_hz"] is not None
            and frequency_match(row["expected_frequency_hz"], float(row["loopback_detected_hz"]))
        ),
        "microphone_success_count": sum(
            1
            for row in rows
            if row["microphone_error_hz"] is not None
            and row["microphone_detected_hz"] is not None
            and frequency_match(row["expected_frequency_hz"], float(row["microphone_detected_hz"]))
        ),
    }
