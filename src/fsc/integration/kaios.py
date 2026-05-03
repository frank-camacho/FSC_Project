from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class KaiIntent:
    name: str
    payload: dict[str, Any]


class KaiAssistant:
    """Small KaiOS-compatible command layer for the local FSC dashboard."""

    def __init__(
        self,
        *,
        calculate: Callable[[str], dict[str, Any]],
        run_translator_diagnostics: Callable[[], dict[str, Any]],
        run_audio_diagnostics: Callable[[], dict[str, Any]],
        run_phantasm: Callable[[str], dict[str, Any]],
        snapshot: Callable[[], dict[str, Any]],
    ) -> None:
        self.calculate = calculate
        self.run_translator_diagnostics = run_translator_diagnostics
        self.run_audio_diagnostics = run_audio_diagnostics
        self.run_phantasm = run_phantasm
        self.snapshot = snapshot

    def handle_text(self, text: str) -> dict[str, Any]:
        intent = parse_intent(text)
        if intent.name == "calculate":
            expression = str(intent.payload["expression"])
            result = self.calculate(expression)
            return {
                "text": f"Calculo FSC iniciado para {expression}.",
                "intent": intent.name,
                "meta": result,
            }
        if intent.name == "translator_diagnostics":
            result = self.run_translator_diagnostics()
            return {
                "text": "Diagnostico del traductor iniciado.",
                "intent": intent.name,
                "meta": result,
            }
        if intent.name == "audio_diagnostics":
            result = self.run_audio_diagnostics()
            return {
                "text": "Diagnostico de audio iniciado.",
                "intent": intent.name,
                "meta": result,
            }
        if intent.name == "phantasm":
            program = str(intent.payload["program"])
            result = self.run_phantasm(program)
            return {
                "text": "Programa PhantASM enviado a ejecucion.",
                "intent": intent.name,
                "meta": result,
            }
        if intent.name == "status":
            snapshot = self.snapshot()
            calc_status = snapshot.get("calculation", {}).get("status", "idle")
            phi_status = snapshot.get("phantasm", {}).get("status", "idle")
            return {
                "text": f"Estado: calculadora={calc_status}, phantasm={phi_status}.",
                "intent": intent.name,
                "meta": {
                    "calculation": snapshot.get("calculation", {}),
                    "phantasm": snapshot.get("phantasm", {}),
                },
            }
        return {
            "text": "No pude convertir ese mensaje en una accion FSC.",
            "intent": "unknown",
            "meta": {"input": text},
        }


def parse_intent(text: str) -> KaiIntent:
    normalized = text.lower().strip()

    expression = _extract_expression(normalized)
    if expression:
        return KaiIntent("calculate", {"expression": expression})

    if "traductor" in normalized or "translator" in normalized:
        if "diagn" in normalized or "test" in normalized:
            return KaiIntent("translator_diagnostics", {})

    if "audio" in normalized or "microfono" in normalized or "mic" in normalized:
        if "diagn" in normalized or "test" in normalized or "revisa" in normalized:
            return KaiIntent("audio_diagnostics", {})

    if "phantasm" in normalized or "phi" in normalized or ".phi" in normalized:
        return KaiIntent("phantasm", {"program": _default_phi_program()})

    if any(word in normalized for word in ["estado", "status", "resumen", "dashboard"]):
        return KaiIntent("status", {})

    return KaiIntent("unknown", {})


def _extract_expression(text: str) -> str | None:
    direct = re.search(r"\b(\d+\s*[+\-*/]\s*\d+)\b", text)
    if direct:
        return direct.group(1).replace(" ", "")
    command = re.search(r"(?:calcula|calcular|ejecuta|run)\s+([0-9+\-*/\s]+)", text)
    if command:
        candidate = command.group(1).strip().replace(" ", "")
        if re.fullmatch(r"\d+[+\-*/]\d+", candidate):
            return candidate
    return None


def _default_phi_program() -> str:
    return "\n".join(
        [
            "MOV r0, 1",
            "MOV r1, 2",
            "ADD r2, r0, r1",
            "ASSERT_EQ r2, 3",
            'PRINT "OK: phi bridge"',
            "HALT",
        ]
    )
