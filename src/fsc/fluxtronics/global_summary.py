from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Any

from fsc.utils.serialization import dump_json


class GlobalSummaryStore:
    def __init__(self, project_root: str | Path, outputs_dir: str | Path = "outputs") -> None:
        self.project_root = Path(project_root)
        self.outputs_dir = self.project_root / outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.outputs_dir / "global_summary.json"
        self.csv_path = self.outputs_dir / "global_summary.csv"

    def append(self, entry: dict[str, Any]) -> None:
        rows = self.load()
        rows.append(entry)
        dump_json(self.json_path, rows)
        self._write_csv(rows)

    def load(self) -> list[dict[str, Any]]:
        if not self.json_path.exists():
            return []
        raw = self.json_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        try:
            payload = json.loads(raw)
            return payload if isinstance(payload, list) else []
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            try:
                payload, _ = decoder.raw_decode(raw)
                return payload if isinstance(payload, list) else []
            except json.JSONDecodeError:
                return []

    def _write_csv(self, rows: list[dict[str, Any]]) -> None:
        flat_rows = [flatten_global_summary_row(row) for row in rows]
        if not flat_rows:
            return
        fieldnames: list[str] = []
        for row in flat_rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_rows)


def flatten_global_summary_row(row: dict[str, Any]) -> dict[str, Any]:
    flat = {
        "run_id": row.get("run_id"),
        "timestamp": row.get("timestamp"),
        "program_id": row.get("program_id"),
        "experiment_name": row.get("experiment_name"),
        "scenario_name": row.get("scenario_name"),
        "seed": row.get("seed"),
        "repeat_index": row.get("repeat_index"),
        "alpha": row.get("field_parameters", {}).get("alpha"),
        "beta": row.get("field_parameters", {}).get("beta"),
        "gamma": row.get("field_parameters", {}).get("gamma"),
        "eta": row.get("field_parameters", {}).get("eta"),
        "nonlinearity": row.get("field_parameters", {}).get("nonlinearity"),
        "type": row.get("primary_event", {}).get("type"),
        "amplitude": row.get("primary_event", {}).get("amplitude"),
        "sigma": row.get("primary_event", {}).get("sigma"),
        "frequency": row.get("primary_event", {}).get("frequency"),
        "peak_frame": row.get("metrics", {}).get("peak_frame"),
        "peak_abs": row.get("metrics", {}).get("peak_abs"),
        "max_spatial_contrast": row.get("metrics", {}).get("max_spatial_contrast"),
        "max_variance": row.get("metrics", {}).get("max_variance"),
        "max_active_regions": row.get("metrics", {}).get("max_active_regions"),
        "mean_frame_delta": row.get("metrics", {}).get("mean_frame_delta"),
        "time_to_dissipation": row.get("metrics", {}).get("time_to_dissipation"),
        "time_to_stabilization": row.get("metrics", {}).get("time_to_stabilization"),
        "is_finite": row.get("metrics", {}).get("is_finite"),
        "gif_path": row.get("visual_outputs", {}).get("gif_path"),
        "frames_dir": row.get("visual_outputs", {}).get("frames_dir"),
        "output_dir": row.get("output_dir"),
    }
    flat["event_types"] = ",".join(item.get("type", "unknown") for item in row.get("events", []))
    return flat
