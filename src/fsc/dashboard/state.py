from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any

import numpy as np

from fsc.arithmetic.service import run_flux_computation_trace
from fsc.config import load_config
from fsc.experimental import run_audio_diagnostic_suite, run_audio_tone_tests, run_translator_diagnostics
from fsc.integration import KaiAssistant, PhantasmService
from fsc.utils import audio as audio_utils
from fsc.utils.serialization import utc_now


class DashboardState:
    def __init__(
        self,
        project_root: str | Path,
        *,
        dictionary_path: str | Path = "outputs/result_dictionary.json",
    ) -> None:
        self.project_root = Path(project_root)
        self.dictionary_path = dictionary_path
        self.config = load_config(self.project_root / "config.yaml")
        self._lock = threading.Lock()
        self._calc_thread: threading.Thread | None = None
        self._mic_thread: threading.Thread | None = None
        self._audio_diag_thread: threading.Thread | None = None
        self._translator_diag_thread: threading.Thread | None = None
        self._phantasm_thread: threading.Thread | None = None
        self._mic_stop_event = threading.Event()
        self.experimental_audio = self.config.get("experimental", {}).get("audio", {})
        self.phantasm = PhantasmService(self.project_root)
        self.assistant = KaiAssistant(
            calculate=self.start_calculation,
            run_translator_diagnostics=self.start_translator_diagnostics,
            run_audio_diagnostics=lambda: self.start_audio_diagnostics(tone_test=False),
            run_phantasm=self.start_phantasm_phi,
            snapshot=self.snapshot,
        )
        self._state: dict[str, Any] = {
            "server_started_at": utc_now().isoformat(),
            "calculation": self._empty_calculation_state(),
            "microphone": self._empty_microphone_state(),
            "audio_diagnostics": self._empty_audio_diagnostics_state(),
            "translator_diagnostics": self._empty_translator_diagnostics_state(),
            "assistant": self._empty_assistant_state(),
            "phantasm": self._empty_phantasm_state(),
            "system": {
                "busy": False,
                "last_error": "",
            },
        }
        self._audio_diag_thread = threading.Thread(target=self._refresh_audio_inventory, daemon=True)
        self._audio_diag_thread.start()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def reset_calculation(self) -> None:
        with self._lock:
            self._state["calculation"] = self._empty_calculation_state()

    def start_audio_diagnostics(self, *, tone_test: bool = False, frequency: float | None = None) -> dict[str, Any]:
        with self._lock:
            if self._audio_diag_thread is not None and self._audio_diag_thread.is_alive():
                return {"ok": False, "message": "Audio diagnostics are already running."}
            self._state["audio_diagnostics"]["status"] = "running"
            self._state["audio_diagnostics"]["tone_test_requested"] = tone_test
            self._state["audio_diagnostics"]["requested_frequency"] = frequency
            self._state["audio_diagnostics"]["last_error"] = ""
        self._audio_diag_thread = threading.Thread(
            target=self._run_audio_diagnostics,
            kwargs={"tone_test": tone_test, "frequency": frequency},
            daemon=True,
        )
        self._audio_diag_thread.start()
        return {"ok": True, "message": "Audio diagnostics started."}

    def start_translator_diagnostics(self) -> dict[str, Any]:
        with self._lock:
            if self._translator_diag_thread is not None and self._translator_diag_thread.is_alive():
                return {"ok": False, "message": "Translator diagnostics are already running."}
            self._state["translator_diagnostics"]["status"] = "running"
            self._state["translator_diagnostics"]["last_error"] = ""
        self._translator_diag_thread = threading.Thread(target=self._run_translator_diagnostics, daemon=True)
        self._translator_diag_thread.start()
        return {"ok": True, "message": "Translator diagnostics started."}

    def assistant_query(self, text: str) -> dict[str, Any]:
        text = text.strip()
        if not text:
            return {"ok": False, "message": "Assistant message is required."}
        try:
            reply = self.assistant.handle_text(text)
        except Exception as exc:
            reply = {"text": f"Error procesando la solicitud: {exc}", "intent": "error", "meta": {}}
        with self._lock:
            history = self._state["assistant"]["messages"]
            history.append({"role": "user", "text": text, "timestamp": utc_now().isoformat()})
            history.append(
                {
                    "role": "assistant",
                    "text": reply.get("text", ""),
                    "intent": reply.get("intent", ""),
                    "meta": reply.get("meta", {}),
                    "timestamp": utc_now().isoformat(),
                }
            )
            self._state["assistant"]["messages"] = history[-80:]
            self._state["assistant"]["last_intent"] = reply.get("intent", "")
            self._state["assistant"]["last_error"] = ""
        return {"ok": True, "reply": reply}

    def start_phantasm_phi(self, program_text: str, *, steps: int = 200) -> dict[str, Any]:
        program_text = program_text.strip()
        if not program_text:
            return {"ok": False, "message": "PhantASM program is required."}
        with self._lock:
            if self._phantasm_thread is not None and self._phantasm_thread.is_alive():
                return {"ok": False, "message": "A PhantASM run is already running."}
            self._state["phantasm"] = self._empty_phantasm_state()
            self._state["phantasm"]["status"] = "queued"
            self._state["phantasm"]["source"] = program_text
            self._state["phantasm"]["steps_requested"] = steps
        self._phantasm_thread = threading.Thread(
            target=self._run_phantasm_phi,
            args=(program_text, steps),
            daemon=True,
        )
        self._phantasm_thread.start()
        return {"ok": True, "message": "PhantASM run started."}

    def start_phantasm_pasm(self, program_text: str, *, steps: int = 200) -> dict[str, Any]:
        program_text = program_text.strip()
        if not program_text:
            return {"ok": False, "message": "PASM source is required."}
        with self._lock:
            if self._phantasm_thread is not None and self._phantasm_thread.is_alive():
                return {"ok": False, "message": "A PhantASM run is already running."}
            self._state["phantasm"] = self._empty_phantasm_state()
            self._state["phantasm"]["status"] = "queued"
            self._state["phantasm"]["source"] = program_text
            self._state["phantasm"]["source_kind"] = "pasm"
            self._state["phantasm"]["steps_requested"] = steps
        self._phantasm_thread = threading.Thread(
            target=self._run_phantasm_pasm,
            args=(program_text, steps),
            daemon=True,
        )
        self._phantasm_thread.start()
        return {"ok": True, "message": "PASM compile/run started."}

    def start_calculation(self, expression: str) -> dict[str, Any]:
        with self._lock:
            if self._calc_thread is not None and self._calc_thread.is_alive():
                return {"ok": False, "message": "A calculation is already running."}
            self._state["system"]["busy"] = True
            self._state["system"]["last_error"] = ""
            self._state["calculation"] = self._empty_calculation_state()
            self._state["calculation"]["expression"] = expression
            self._state["calculation"]["status"] = "queued"
        self._calc_thread = threading.Thread(target=self._run_calculation, args=(expression,), daemon=True)
        self._calc_thread.start()
        return {"ok": True, "message": "Calculation started."}

    def start_microphone(self) -> dict[str, Any]:
        with self._lock:
            if self._mic_thread is not None and self._mic_thread.is_alive():
                return {"ok": False, "message": "Microphone monitor is already running."}
            self._state["microphone"] = self._empty_microphone_state()
            self._state["microphone"]["status"] = "starting"
        if audio_utils.sd is None:
            with self._lock:
                self._state["microphone"]["status"] = "error"
                self._state["microphone"]["last_error"] = "sounddevice is not available."
            return {"ok": False, "message": "sounddevice is not available."}
        self._mic_stop_event.clear()
        self._mic_thread = threading.Thread(target=self._run_microphone_loop, daemon=True)
        self._mic_thread.start()
        return {"ok": True, "message": "Microphone monitor started."}

    def stop_microphone(self) -> dict[str, Any]:
        self._mic_stop_event.set()
        with self._lock:
            self._state["microphone"]["status"] = "stopping"
        return {"ok": True, "message": "Microphone stop requested."}

    def _run_calculation(self, expression: str) -> None:
        try:
            trace = run_flux_computation_trace(
                self.project_root,
                expression,
                dictionary_path=self.dictionary_path,
                auto_calibrate=True,
                calibration_repeats=1,
                save_visuals=False,
                on_event=self._consume_calculation_event,
            )
            with self._lock:
                self._state["calculation"]["status"] = "completed"
                self._state["calculation"]["final_summary"] = trace
                self._state["system"]["busy"] = False
        except Exception as exc:
            with self._lock:
                self._state["calculation"]["status"] = "error"
                self._state["calculation"]["last_error"] = str(exc)
                self._state["system"]["busy"] = False
                self._state["system"]["last_error"] = str(exc)

    def _run_audio_diagnostics(self, *, tone_test: bool, frequency: float | None) -> None:
        output_dir = self.project_root / "outputs" / "dashboard_audio_diagnostics"
        try:
            if tone_test:
                result = run_audio_tone_tests(
                    self.project_root,
                    output_dir=output_dir,
                    frequency=frequency,
                    input_device=self.experimental_audio.get("input_device"),
                    output_device=self.experimental_audio.get("output_device"),
                )
            else:
                result = run_audio_diagnostic_suite(
                    self.project_root,
                    output_dir=output_dir,
                    input_device=self.experimental_audio.get("input_device"),
                    output_device=self.experimental_audio.get("output_device"),
                )
            with self._lock:
                self._state["audio_diagnostics"]["status"] = "completed"
                self._state["audio_diagnostics"]["result"] = result
                self._state["audio_diagnostics"]["updated_at"] = utc_now().isoformat()
                self._state["audio_diagnostics"]["output_dir"] = str(output_dir)
                self._state["audio_diagnostics"]["last_error"] = ""
        except Exception as exc:
            with self._lock:
                self._state["audio_diagnostics"]["status"] = "error"
                self._state["audio_diagnostics"]["last_error"] = str(exc)
                self._state["audio_diagnostics"]["updated_at"] = utc_now().isoformat()

    def _run_translator_diagnostics(self) -> None:
        output_dir = self.project_root / "outputs" / "dashboard_translator_diagnostics"
        try:
            result = run_translator_diagnostics(self.project_root, output_dir=output_dir)
            with self._lock:
                self._state["translator_diagnostics"]["status"] = "completed"
                self._state["translator_diagnostics"]["result"] = result
                self._state["translator_diagnostics"]["updated_at"] = utc_now().isoformat()
                self._state["translator_diagnostics"]["output_dir"] = str(output_dir)
                self._state["translator_diagnostics"]["last_error"] = ""
        except Exception as exc:
            with self._lock:
                self._state["translator_diagnostics"]["status"] = "error"
                self._state["translator_diagnostics"]["last_error"] = str(exc)
                self._state["translator_diagnostics"]["updated_at"] = utc_now().isoformat()

    def _run_phantasm_phi(self, program_text: str, steps: int) -> None:
        with self._lock:
            self._state["phantasm"]["status"] = "running"
            self._state["phantasm"]["started_at"] = utc_now().isoformat()
        try:
            result = self.phantasm.run_phi_text(program_text, steps=steps)
            with self._lock:
                self._state["phantasm"].update(result)
                self._state["phantasm"]["status"] = result.get("status", "completed")
                self._state["phantasm"]["updated_at"] = utc_now().isoformat()
                self._state["phantasm"]["last_error"] = result.get("error", "")
        except Exception as exc:
            with self._lock:
                self._state["phantasm"]["status"] = "error"
                self._state["phantasm"]["last_error"] = str(exc)
                self._state["phantasm"]["updated_at"] = utc_now().isoformat()

    def _run_phantasm_pasm(self, program_text: str, steps: int) -> None:
        with self._lock:
            self._state["phantasm"]["status"] = "running"
            self._state["phantasm"]["started_at"] = utc_now().isoformat()
        try:
            result = self.phantasm.run_pasm_text(program_text, steps=steps)
            with self._lock:
                self._state["phantasm"].update(result)
                self._state["phantasm"]["source_kind"] = "pasm"
                self._state["phantasm"]["status"] = result.get("status", "completed")
                self._state["phantasm"]["updated_at"] = utc_now().isoformat()
                self._state["phantasm"]["last_error"] = result.get("error", "")
        except Exception as exc:
            with self._lock:
                self._state["phantasm"]["status"] = "error"
                self._state["phantasm"]["last_error"] = str(exc)
                self._state["phantasm"]["updated_at"] = utc_now().isoformat()

    def _refresh_audio_inventory(self) -> None:
        try:
            result = run_audio_diagnostic_suite(
                self.project_root,
                output_dir=self.project_root / "outputs" / "dashboard_audio_diagnostics",
                input_device=self.experimental_audio.get("input_device"),
                output_device=self.experimental_audio.get("output_device"),
            )
        except Exception as exc:
            with self._lock:
                self._state["audio_diagnostics"]["status"] = "error"
                self._state["audio_diagnostics"]["last_error"] = str(exc)
            return
        with self._lock:
            self._state["audio_diagnostics"]["status"] = "ready"
            self._state["audio_diagnostics"]["result"] = result
            self._state["audio_diagnostics"]["updated_at"] = utc_now().isoformat()
            self._state["audio_diagnostics"]["output_dir"] = str(self.project_root / "outputs" / "dashboard_audio_diagnostics")

    def _consume_calculation_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            calc = self._state["calculation"]
            calc["events"].append(
                {
                    "timestamp": utc_now().isoformat(),
                    "type": event.get("type"),
                    "label": event.get("label", ""),
                }
            )
            calc["events"] = calc["events"][-120:]
            event_type = event.get("type")
            if event_type == "session_started":
                calc["status"] = "running"
                calc["validation"] = event.get("validation", {})
            elif event_type == "expression_parsed":
                calc["parsed_expression"] = event.get("parsed_expression", {})
                calc["classical_expected"] = event.get("classical_expected")
                calc["plan"] = event.get("plan", {})
            elif event_type == "step_started":
                calc["current_step"] = {
                    "step_index": event.get("step_index"),
                    "label": event.get("label"),
                    "primitive_expression": event.get("primitive_expression"),
                    "runes": event.get("runes", []),
                    "fid_id": event.get("fid_id"),
                    "expected_result": event.get("expected_result"),
                }
            elif event_type == "step_frame":
                calc["live_frame"] = {
                    "step_index": event.get("step_index"),
                    "label": event.get("label"),
                    "primitive_expression": event.get("primitive_expression"),
                    "frame_index": event.get("frame_index"),
                    "frames_total": event.get("frames_total"),
                    "state": event.get("state"),
                    "metrics": event.get("metrics"),
                    "field_peak": event.get("field_peak"),
                }
            elif event_type == "step_finished":
                calc["steps"].append(event.get("summary", {}))
                calc["steps"] = calc["steps"][-60:]
            elif event_type == "session_finished":
                calc["final_summary"] = event.get("summary", {})

    def _run_microphone_loop(self) -> None:
        sample_rate = int(self.experimental_audio.get("sample_rate", self.config["audio"]["sample_rate"]))
        chunk_seconds = 0.25
        input_device = self.experimental_audio.get("input_device")
        if input_device in (None, ""):
            input_device = audio_utils.choose_preferred_device("input")
        input_extra = audio_utils.wasapi_settings_if_available(input_device, kind="input")
        try:
            for chunk in audio_utils.iter_microphone_chunks(
                chunk_seconds,
                sample_rate,
                self.config["audio"]["channels"],
                device=input_device,
                extra_settings=input_extra,
            ):
                waveform = downsample_waveform(chunk)
                rms = float(np.sqrt(np.mean(chunk**2)))
                peak = float(np.max(np.abs(chunk)))
                dominant_frequency = dominant_frequency_hz(chunk, sample_rate)
                with self._lock:
                    self._state["microphone"]["status"] = "running"
                    self._state["microphone"]["waveform"] = waveform
                    self._state["microphone"]["rms"] = rms
                    self._state["microphone"]["peak"] = peak
                    self._state["microphone"]["dominant_frequency_hz"] = dominant_frequency
                    self._state["microphone"]["input_device"] = input_device
                    self._state["microphone"]["updated_at"] = utc_now().isoformat()
                    self._state["microphone"]["sample_rate"] = sample_rate
                if self._mic_stop_event.is_set():
                    break
        except Exception as exc:
            with self._lock:
                self._state["microphone"]["status"] = "error"
                self._state["microphone"]["last_error"] = str(exc)
        finally:
            with self._lock:
                if self._state["microphone"]["status"] != "error":
                    self._state["microphone"]["status"] = "idle"

    @staticmethod
    def _empty_calculation_state() -> dict[str, Any]:
        return {
            "expression": "",
            "status": "idle",
            "parsed_expression": {},
            "classical_expected": None,
            "plan": {},
            "current_step": {},
            "live_frame": {},
            "steps": [],
            "events": [],
            "final_summary": {},
            "validation": {},
            "last_error": "",
        }

    @staticmethod
    def _empty_microphone_state() -> dict[str, Any]:
        return {
            "status": "idle",
            "waveform": [],
            "rms": 0.0,
            "peak": 0.0,
            "dominant_frequency_hz": 0.0,
            "sample_rate": 0,
            "input_device": None,
            "updated_at": "",
            "last_error": "",
        }

    @staticmethod
    def _empty_audio_diagnostics_state() -> dict[str, Any]:
        return {
            "status": "idle",
            "tone_test_requested": False,
            "requested_frequency": None,
            "updated_at": "",
            "output_dir": "",
            "result": {},
            "last_error": "",
        }

    @staticmethod
    def _empty_translator_diagnostics_state() -> dict[str, Any]:
        return {
            "status": "idle",
            "updated_at": "",
            "output_dir": "",
            "result": {},
            "last_error": "",
        }

    @staticmethod
    def _empty_assistant_state() -> dict[str, Any]:
        return {
            "messages": [
                {
                    "role": "assistant",
                    "text": "KaiOS local listo. Puedes pedir calculos FSC, diagnosticos o ejecuciones PhantASM.",
                    "intent": "welcome",
                    "timestamp": utc_now().isoformat(),
                }
            ],
            "last_intent": "",
            "last_error": "",
        }

    @staticmethod
    def _empty_phantasm_state() -> dict[str, Any]:
        return {
            "status": "idle",
            "source_kind": "phi",
            "source": "",
            "compiled_phi": "",
            "steps_requested": 0,
            "steps_executed": 0,
            "stdout": "",
            "registers": {},
            "kv": {},
            "observables": {},
            "started_at": "",
            "updated_at": "",
            "last_error": "",
        }


def dominant_frequency_hz(chunk: np.ndarray, sample_rate: int) -> float:
    if len(chunk) == 0:
        return 0.0
    windowed = chunk * np.hanning(len(chunk))
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(windowed), d=1.0 / sample_rate)
    valid = (freqs >= 40.0) & (freqs <= 5000.0)
    if not np.any(valid):
        return 0.0
    idx = int(np.argmax(spectrum[valid]))
    return float(freqs[valid][idx])


def downsample_waveform(chunk: np.ndarray, target_points: int = 256) -> list[float]:
    if len(chunk) == 0:
        return []
    indices = np.linspace(0, len(chunk) - 1, num=min(target_points, len(chunk)), dtype=int)
    return [float(chunk[index]) for index in indices]
