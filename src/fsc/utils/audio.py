from __future__ import annotations

import platform
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
from scipy import signal

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional at runtime
    sd = None


DEFAULT_SAMPLE_RATE_CANDIDATES = [8000, 16000, 22050, 32000, 44100, 48000]


def ensure_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float32)
    return np.mean(audio, axis=1).astype(np.float32)


def resample_audio(audio: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
    if original_sr == target_sr:
        return audio.astype(np.float32)
    gcd = np.gcd(original_sr, target_sr)
    up = target_sr // gcd
    down = original_sr // gcd
    return signal.resample_poly(audio, up, down).astype(np.float32)


def load_audio(path: str | Path, sample_rate: int) -> tuple[np.ndarray, int]:
    audio, source_sr = sf.read(str(path), always_2d=False)
    mono = ensure_mono(np.asarray(audio))
    resampled = resample_audio(mono, source_sr, sample_rate)
    return resampled, sample_rate


def save_audio(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.astype(np.float32), sample_rate)


def sounddevice_runtime_info() -> dict[str, Any]:
    if sd is None:
        return {
            "sounddevice_available": False,
            "platform": platform.platform(),
        }
    try:
        return {
            "sounddevice_available": True,
            "sounddevice_version": getattr(sd, "__version__", "unknown"),
            "platform": platform.platform(),
            "hostapis": sd.query_hostapis(),
            "default_device": list(sd.default.device),
            "default_hostapi": sd.default.hostapi,
        }
    except Exception as exc:
        return {
            "sounddevice_available": True,
            "sounddevice_version": getattr(sd, "__version__", "unknown"),
            "platform": platform.platform(),
            "error": str(exc),
        }


def enumerate_audio_devices(sample_rates: list[int] | None = None) -> dict[str, Any]:
    if sd is None:
        return {
            "sounddevice_available": False,
            "devices": [],
            "hostapis": [],
            "default_input_device": None,
            "default_output_device": None,
            "sample_rates_checked": sample_rates or DEFAULT_SAMPLE_RATE_CANDIDATES,
        }

    checked_rates = sample_rates or DEFAULT_SAMPLE_RATE_CANDIDATES
    try:
        devices: list[dict[str, Any]] = []
        hostapis = sd.query_hostapis()
        defaults = list(sd.default.device)
        for raw in sd.query_devices():
            info = dict(raw)
            index = int(info["index"])
            hostapi_index = int(info["hostapi"])
            hostapi = hostapis[hostapi_index]["name"] if 0 <= hostapi_index < len(hostapis) else "unknown"
            input_rates = probe_supported_sample_rates(index, "input", candidates=checked_rates) if int(info["max_input_channels"]) > 0 else []
            output_rates = probe_supported_sample_rates(index, "output", candidates=checked_rates) if int(info["max_output_channels"]) > 0 else []
            devices.append(
                {
                    **info,
                    "hostapi_name": hostapi,
                    "supported_input_sample_rates": input_rates,
                    "supported_output_sample_rates": output_rates,
                    "is_default_input": defaults[0] == index,
                    "is_default_output": defaults[1] == index,
                    "is_loopback_candidate": is_loopback_device_name(str(info["name"])),
                }
            )
        return {
            "sounddevice_available": True,
            "devices": devices,
            "hostapis": hostapis,
            "default_input_device": defaults[0],
            "default_output_device": defaults[1],
            "sample_rates_checked": checked_rates,
        }
    except Exception as exc:
        return {
            "sounddevice_available": True,
            "devices": [],
            "hostapis": [],
            "default_input_device": None,
            "default_output_device": None,
            "sample_rates_checked": checked_rates,
            "error": str(exc),
        }


def query_device_details(device: str | int | None, kind: str | None = None) -> dict[str, Any] | None:
    if sd is None:
        return None
    resolved = resolve_device(device, kind=kind)
    if resolved is None:
        return None
    try:
        raw = dict(sd.query_devices(resolved))
    except Exception:
        return None
    hostapi_name = hostapi_name_for_index(int(raw["hostapi"]))
    return {
        **raw,
        "hostapi_name": hostapi_name,
    }


def hostapi_name_for_index(index: int) -> str:
    if sd is None:
        return "unavailable"
    try:
        hostapis = sd.query_hostapis()
    except Exception:
        return "unknown"
    if 0 <= index < len(hostapis):
        return str(hostapis[index]["name"])
    return "unknown"


def choose_preferred_device(kind: str, preferred_hostapi: str = "Windows WASAPI") -> int | None:
    if sd is None:
        return None
    try:
        devices = [dict(device) for device in sd.query_devices()]
    except Exception:
        return None
    channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
    eligible = [device for device in devices if int(device.get(channel_key, 0)) > 0]
    if not eligible:
        return None
    hostapi_matches = [
        device for device in eligible if hostapi_name_for_index(int(device["hostapi"])).lower() == preferred_hostapi.lower()
    ]
    if hostapi_matches:
        hostapi_matches.sort(key=lambda item: (int(item[channel_key]), float(item.get("default_samplerate", 0.0))), reverse=True)
        return int(hostapi_matches[0]["index"])
    default_resolved = resolve_device(None, kind=kind)
    if default_resolved is not None:
        return default_resolved
    eligible.sort(key=lambda item: (int(item[channel_key]), float(item.get("default_samplerate", 0.0))), reverse=True)
    return int(eligible[0]["index"])


def resolve_device(device: str | int | None, kind: str | None = None) -> int | None:
    if sd is None:
        return None
    if device in (None, ""):
        try:
            if kind == "input":
                return int(sd.default.device[0]) if sd.default.device[0] is not None and int(sd.default.device[0]) >= 0 else None
            if kind == "output":
                return int(sd.default.device[1]) if sd.default.device[1] is not None and int(sd.default.device[1]) >= 0 else None
        except Exception:
            return None
        return None
    if isinstance(device, int):
        return device
    text = str(device).strip().lower()
    if not text:
        return resolve_device(None, kind=kind)

    candidates: list[dict[str, Any]] = []
    try:
        for raw in sd.query_devices():
            info = dict(raw)
            if kind == "input" and int(info["max_input_channels"]) <= 0:
                continue
            if kind == "output" and int(info["max_output_channels"]) <= 0:
                continue
            candidates.append(info)
    except Exception:
        return None

    for info in candidates:
        if text == str(info["name"]).strip().lower():
            return int(info["index"])
    for info in candidates:
        if text in str(info["name"]).strip().lower():
            return int(info["index"])
    try:
        numeric = int(text)
    except ValueError:
        return None
    return numeric


def is_loopback_device_name(name: str) -> bool:
    lowered = name.lower()
    return "loopback" in lowered or "stereo mix" in lowered or "mezcla estéreo" in lowered


def find_loopback_input_device(output_device: str | int | None = None) -> dict[str, Any] | None:
    if sd is None:
        return None
    output_info = query_device_details(output_device, kind="output")
    output_name = str(output_info["name"]).lower() if output_info else ""
    try:
        devices = [dict(device) for device in sd.query_devices() if int(device["max_input_channels"]) > 0]
    except Exception:
        return None
    preferred: list[dict[str, Any]] = []
    for device in devices:
        name = str(device["name"])
        lowered = name.lower()
        if is_loopback_device_name(name):
            score = 2
            if output_name and output_name.split("(")[0].strip() in lowered:
                score = 3
            preferred.append(
                {
                    **device,
                    "hostapi_name": hostapi_name_for_index(int(device["hostapi"])),
                    "_score": score,
                }
            )
    if not preferred:
        return None
    preferred.sort(key=lambda item: (int(item["_score"]), int(item["max_input_channels"])), reverse=True)
    best = dict(preferred[0])
    best.pop("_score", None)
    return best


def probe_supported_sample_rates(
    device: str | int | None,
    kind: str,
    channels: int = 1,
    candidates: list[int] | None = None,
    extra_settings: Any | None = None,
) -> list[int]:
    if sd is None:
        return []
    resolved = resolve_device(device, kind=kind)
    if resolved is None:
        return []
    rates = candidates or DEFAULT_SAMPLE_RATE_CANDIDATES
    supported: list[int] = []
    checker = sd.check_input_settings if kind == "input" else sd.check_output_settings
    for rate in rates:
        try:
            checker(
                device=resolved,
                channels=channels,
                dtype="float32",
                extra_settings=extra_settings,
                samplerate=rate,
            )
        except Exception:
            continue
        supported.append(int(rate))
    return supported


def select_preferred_sample_rate(
    *,
    requested_sample_rate: int,
    input_device: str | int | None = None,
    output_device: str | int | None = None,
    channels: int = 1,
) -> dict[str, Any]:
    if sd is None:
        return {
            "requested_sample_rate": requested_sample_rate,
            "effective_sample_rate": requested_sample_rate,
            "fallback_applied": False,
            "input_supported_sample_rates": [],
            "output_supported_sample_rates": [],
        }

    input_rates = probe_supported_sample_rates(input_device, "input", channels=channels)
    output_rates = probe_supported_sample_rates(output_device, "output", channels=channels)
    common = sorted(set(input_rates or DEFAULT_SAMPLE_RATE_CANDIDATES) & set(output_rates or DEFAULT_SAMPLE_RATE_CANDIDATES))
    if not input_rates:
        common = output_rates or common
    if not output_rates:
        common = input_rates or common

    effective = requested_sample_rate
    if common and requested_sample_rate not in common:
        if 48000 in common:
            effective = 48000
        elif 44100 in common:
            effective = 44100
        else:
            effective = int(common[-1])
    return {
        "requested_sample_rate": int(requested_sample_rate),
        "effective_sample_rate": int(effective),
        "fallback_applied": int(effective) != int(requested_sample_rate),
        "input_supported_sample_rates": input_rates,
        "output_supported_sample_rates": output_rates,
    }


def wasapi_settings_if_available(device: str | int | None, kind: str) -> Any | None:
    if sd is None or not hasattr(sd, "WasapiSettings"):
        return None
    info = query_device_details(device, kind=kind)
    if info is None:
        return None
    if str(info["hostapi_name"]).lower() != "windows wasapi":
        return None
    return sd.WasapiSettings(exclusive=False, auto_convert=True, explicit_sample_format=False)


def play_audio(
    audio: np.ndarray,
    sample_rate: int,
    *,
    device: str | int | None = None,
    extra_settings: Any | None = None,
) -> None:
    if sd is None:  # pragma: no cover - depends on optional runtime dependency
        raise RuntimeError("sounddevice is not available. Install it to use audio playback.")
    output_device = resolve_device(device, kind="output")
    sd.play(audio.astype(np.float32), sample_rate, device=output_device, extra_settings=extra_settings)
    sd.wait()


def record_audio(
    seconds: float,
    sample_rate: int,
    channels: int = 1,
    *,
    device: str | int | None = None,
    extra_settings: Any | None = None,
) -> np.ndarray:
    if sd is None:  # pragma: no cover - depends on optional runtime dependency
        raise RuntimeError("sounddevice is not available. Install it to use microphone capture.")
    frames = int(seconds * sample_rate)
    input_device = resolve_device(device, kind="input")
    recording = sd.rec(
        frames,
        samplerate=sample_rate,
        channels=channels,
        dtype="float32",
        device=input_device,
        extra_settings=extra_settings,
    )
    sd.wait()
    return ensure_mono(np.asarray(recording))


def play_and_record(
    audio: np.ndarray,
    sample_rate: int,
    *,
    channels: int = 1,
    input_device: str | int | None = None,
    output_device: str | int | None = None,
    input_extra_settings: Any | None = None,
    output_extra_settings: Any | None = None,
) -> np.ndarray:
    if sd is None:  # pragma: no cover - depends on optional runtime dependency
        raise RuntimeError("sounddevice is not available. Install it to use simultaneous playback/capture.")
    resolved_input = resolve_device(input_device, kind="input")
    resolved_output = resolve_device(output_device, kind="output")
    device: Any
    if resolved_input is None and resolved_output is None:
        device = None
    else:
        device = (resolved_input, resolved_output)
    extra_settings: Any
    if input_extra_settings is None and output_extra_settings is None:
        extra_settings = None
    else:
        extra_settings = (input_extra_settings, output_extra_settings)
    recording = sd.playrec(
        audio.reshape(-1, 1).astype(np.float32),
        samplerate=sample_rate,
        channels=channels,
        dtype="float32",
        device=device,
        extra_settings=extra_settings,
    )
    sd.wait()
    return ensure_mono(np.asarray(recording))


def iter_microphone_chunks(
    chunk_seconds: float,
    sample_rate: int,
    channels: int = 1,
    *,
    device: str | int | None = None,
    extra_settings: Any | None = None,
) -> Iterator[np.ndarray]:
    if sd is None:  # pragma: no cover - depends on optional runtime dependency
        raise RuntimeError("sounddevice is not available. Install it to use microphone capture.")
    frames = int(chunk_seconds * sample_rate)
    input_device = resolve_device(device, kind="input")
    while True:
        chunk = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=channels,
            dtype="float32",
            device=input_device,
            extra_settings=extra_settings,
        )
        sd.wait()
        yield ensure_mono(np.asarray(chunk))
