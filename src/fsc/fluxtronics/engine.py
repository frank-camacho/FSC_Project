from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from fsc.utils.serialization import dump_json, to_serializable

from .field import FieldIntegrator
from .global_summary import GlobalSummaryStore
from .metrics import compute_field_metrics, summarize_dynamics, write_metrics_csv, write_metrics_jsonl
from .output_manager import OutputManager, collect_event_parameters
from .renderer import render_sequence
from .translator import ProgramTranslator


class FluxEngine:
    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root)
        self.translator = ProgramTranslator(self.project_root)
        self.output_manager = OutputManager(self.project_root)
        self.global_summary = GlobalSummaryStore(self.project_root)

    def run(
        self,
        program,
        output_dir: str | Path | None = None,
        run_metadata: dict[str, Any] | None = None,
        frame_observer=None,
    ) -> dict[str, Any]:
        run_metadata = run_metadata or {}
        requested_output = str(output_dir) if output_dir is not None else None
        program_id = program.metadata.get("program_id", "flux_program")
        descriptor = self.output_manager.create_run_directory(
            program_id=program_id,
            label=run_metadata.get("scenario_name") or run_metadata.get("experiment_name") or program_id,
            run_id=run_metadata.get("run_id"),
            timestamp=run_metadata.get("timestamp"),
        )
        output_dir = descriptor.output_dir
        integrator = FieldIntegrator(program.field)
        state = integrator.initial_state()
        states: list[np.ndarray] = []
        metrics: list[dict[str, Any]] = []
        previous = None
        original_program = deepcopy(program)
        original_events, primary_event = collect_event_parameters(original_program.events)
        expanded_events = self.translator.expand_events(program)
        program.events = expanded_events
        expanded_event_parameters, _ = collect_event_parameters(expanded_events)
        for frame_index in range(program.field.frames):
            injection = self.translator.injection_map(program, frame_index)
            state = integrator.step(state, injection)
            states.append(state.copy())
            metric_row = compute_field_metrics(
                state,
                previous,
                active_threshold=program.field.metrics_active_threshold,
                frame_index=frame_index,
            )
            metrics.append(metric_row)
            if frame_observer is not None:
                frame_observer(
                    {
                        "frame_index": frame_index,
                        "state": state.copy(),
                        "injection": injection.copy(),
                        "metrics": metric_row,
                        "program_id": program_id,
                    }
                )
            previous = state.copy()
        render_outputs = render_sequence(states, output_dir, program.render)
        summary = summarize_dynamics(metrics, active_threshold=program.field.metrics_active_threshold)
        write_metrics_csv(output_dir / "metrics.csv", metrics)
        write_metrics_jsonl(output_dir / "metrics.jsonl", metrics)
        dump_json(output_dir / "summary.json", summary)
        dump_json(output_dir / "program_snapshot.json", to_serializable(asdict(original_program)))
        final_state_path = output_dir / "final_state.npy"
        np.save(final_state_path, states[-1] if states else state)

        run_record = {
            "run_id": descriptor.run_id,
            "timestamp": descriptor.timestamp,
            "program_id": program_id,
            "experiment_name": run_metadata.get("experiment_name"),
            "scenario_name": run_metadata.get("scenario_name"),
            "seed": run_metadata.get("seed"),
            "repeat_index": run_metadata.get("repeat_index"),
            "requested_output": requested_output,
            "output_dir": str(descriptor.output_dir),
            "field_parameters": {
                "alpha": program.field.alpha,
                "beta": program.field.beta,
                "gamma": program.field.gamma,
                "eta": program.field.eta,
                "nonlinearity": program.field.nonlinearity,
                "laplacian": program.field.laplacian,
                "boundary": program.field.boundary,
                "state_clip": program.field.state_clip,
            },
            "primary_event": primary_event,
            "events": original_events,
            "expanded_events": expanded_event_parameters,
            "metrics": summary,
            "visual_outputs": render_outputs,
            "artifacts": {
                "final_state_path": str(final_state_path),
            },
            "run_metadata": run_metadata,
        }
        dump_json(output_dir / "run_record.json", run_record)
        self.global_summary.append(run_record)
        return {
            "run_id": descriptor.run_id,
            "timestamp": descriptor.timestamp,
            "program_id": program_id,
            "experiment_name": run_metadata.get("experiment_name"),
            "scenario_name": run_metadata.get("scenario_name"),
            "output_dir": str(descriptor.output_dir),
            "frames": len(states),
            "render_outputs": render_outputs,
            "metrics_path": str(output_dir / "metrics.csv"),
            "final_state_path": str(final_state_path),
            "summary": summary,
        }
