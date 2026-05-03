from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fsc.utils.serialization import utc_now


def _slugify(value: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in value)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "run"


@dataclass(slots=True)
class RunDescriptor:
    run_id: str
    timestamp: str
    output_dir: Path
    label: str


class OutputManager:
    def __init__(self, project_root: str | Path, outputs_dir: str | Path = "outputs") -> None:
        self.project_root = Path(project_root)
        self.outputs_dir = self.project_root / outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def create_run_directory(
        self,
        program_id: str,
        label: str | None = None,
        run_id: str | None = None,
        timestamp: str | None = None,
    ) -> RunDescriptor:
        dt = utc_now()
        timestamp = timestamp or dt.isoformat()
        stamp = dt.strftime("%Y%m%d_%H%M%S_%f")
        label = label or program_id
        run_id = run_id or f"RUN_{stamp}"
        output_dir = self.outputs_dir / f"run_{stamp}_{_slugify(label)}"
        output_dir.mkdir(parents=True, exist_ok=True)
        return RunDescriptor(run_id=run_id, timestamp=timestamp, output_dir=output_dir, label=label)


def collect_event_parameters(events: list[Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for event in events:
        params = dict(getattr(event, "params", {}) or {})
        payloads.append(
            {
                "type": getattr(event, "entity_id", "unknown"),
                "entity_type": getattr(event, "entity_type", "unknown"),
                "amplitude": float(params.get("amplitude", getattr(event, "amplitude", 0.0))),
                "sigma": float(params.get("sigma", getattr(event, "sigma", 0.0))),
                "frequency": params.get("omega", params.get("frequency")),
                "duration": int(params.get("duration", getattr(event, "duration", 1))),
                "x0": params.get("x0", getattr(event, "x0", None)),
                "y0": params.get("y0", getattr(event, "y0", None)),
            }
        )
    primary = payloads[0] if payloads else {"type": "unknown", "amplitude": 0.0, "sigma": 0.0, "frequency": None}
    return payloads, primary
