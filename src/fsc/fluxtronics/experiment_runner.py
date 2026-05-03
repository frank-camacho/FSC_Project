from __future__ import annotations

import itertools
import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from fsc.utils.serialization import dump_json

from .engine import FluxEngine
from .program import load_program


DEFAULT_EXPERIMENTS = {
    "imp_repro": {
        "program": "assets/programs/expressive_case_a_r_imp.yaml",
        "repeats": 5,
    },
    "amplitude_sweep": {
        "program": "assets/programs/expressive_case_a_r_imp.yaml",
        "amplitudes": [0.6, 1.4, 2.6],
    },
    "interaction_test": {
        "program": "assets/programs/expressive_case_a_r_imp.yaml",
        "distances": {"far": 30, "medium": 18, "near": 8},
    },
    "duration_test": {
        "program": "assets/programs/expressive_case_b_r_sus.yaml",
        "durations": [16, 36, 64],
    },
}


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def run_experiment(
    project_root: str | Path,
    experiment_name: str,
    repeats: int | None = None,
    seed: int = 123,
) -> list[dict[str, Any]]:
    project_root = Path(project_root)
    if experiment_name not in DEFAULT_EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment_name}")
    set_reproducible_seed(seed)
    config = DEFAULT_EXPERIMENTS[experiment_name]
    engine = FluxEngine(project_root)
    base_program = load_program(project_root / config["program"])
    results: list[dict[str, Any]] = []

    if experiment_name == "imp_repro":
        total_repeats = repeats or int(config["repeats"])
        for repeat_index in range(total_repeats):
            candidate = deepcopy(base_program)
            candidate.metadata["program_id"] = f"{base_program.metadata['program_id']}_REP_{repeat_index + 1}"
            result = engine.run(
                candidate,
                run_metadata={
                    "experiment_name": experiment_name,
                    "scenario_name": "fixed_impulse",
                    "seed": seed,
                    "repeat_index": repeat_index + 1,
                },
            )
            results.append(result)
    elif experiment_name == "amplitude_sweep":
        for amplitude in config["amplitudes"]:
            candidate = deepcopy(base_program)
            candidate.metadata["program_id"] = f"{base_program.metadata['program_id']}_AMP_{str(amplitude).replace('.', '_')}"
            candidate.events[0].params["amplitude"] = amplitude
            candidate.events[0].amplitude = amplitude
            result = engine.run(
                candidate,
                run_metadata={
                    "experiment_name": experiment_name,
                    "scenario_name": f"amplitude_{amplitude}",
                    "seed": seed,
                    "repeat_index": 1,
                },
            )
            results.append(result)
    elif experiment_name == "interaction_test":
        base_x = base_program.events[0].params.get("x0", 48)
        y0 = base_program.events[0].params.get("y0", 48)
        for label, distance in config["distances"].items():
            candidate = deepcopy(base_program)
            first = candidate.events[0]
            second = deepcopy(first)
            first.params["x0"] = base_x - distance // 2
            first.x0 = first.params["x0"]
            second.params["x0"] = base_x + distance // 2
            second.x0 = second.params["x0"]
            second.params["y0"] = y0
            second.y0 = y0
            candidate.events.append(second)
            candidate.metadata["program_id"] = f"{base_program.metadata['program_id']}_INT_{label.upper()}"
            result = engine.run(
                candidate,
                run_metadata={
                    "experiment_name": experiment_name,
                    "scenario_name": label,
                    "seed": seed,
                    "repeat_index": 1,
                },
            )
            results.append(result)
    elif experiment_name == "duration_test":
        for duration in config["durations"]:
            candidate = deepcopy(base_program)
            candidate.metadata["program_id"] = f"{base_program.metadata['program_id']}_DUR_{duration}"
            candidate.events[0].params["duration"] = duration
            candidate.events[0].duration = duration
            result = engine.run(
                candidate,
                run_metadata={
                    "experiment_name": experiment_name,
                    "scenario_name": f"duration_{duration}",
                    "seed": seed,
                    "repeat_index": 1,
                },
            )
            results.append(result)
    return results


def limited_parameter_grid(
    ranges: dict[str, list[float]],
    max_runs: int = 12,
) -> list[dict[str, float]]:
    keys = list(ranges.keys())
    combinations = [dict(zip(keys, values, strict=False)) for values in itertools.product(*(ranges[key] for key in keys))]
    if len(combinations) <= max_runs:
        return combinations
    step = max(1, len(combinations) // max_runs)
    return combinations[::step][:max_runs]


def run_generic_parameter_sweep(
    project_root: str | Path,
    program_path: str | Path,
    ranges: dict[str, list[float]],
    max_runs: int = 12,
    seed: int = 123,
) -> list[dict[str, Any]]:
    set_reproducible_seed(seed)
    project_root = Path(project_root)
    engine = FluxEngine(project_root)
    base_program = load_program(project_root / program_path if not Path(program_path).is_absolute() else program_path)
    combinations = limited_parameter_grid(ranges, max_runs=max_runs)
    results: list[dict[str, Any]] = []
    for index, combo in enumerate(combinations, start=1):
        candidate = deepcopy(base_program)
        candidate.metadata["program_id"] = f"{base_program.metadata['program_id']}_GRID_{index:03d}"
        for key in ["alpha", "beta", "gamma", "eta"]:
            if key in combo:
                setattr(candidate.field, key, combo[key])
        for event in candidate.events:
            if "amplitude" in combo:
                event.params["amplitude"] = combo["amplitude"]
                event.amplitude = combo["amplitude"]
            if "sigma" in combo:
                event.params["sigma"] = combo["sigma"]
                event.sigma = combo["sigma"]
        result = engine.run(
            candidate,
            run_metadata={
                "experiment_name": "generic_parameter_sweep",
                "scenario_name": f"grid_{index:03d}",
                "seed": seed,
                "repeat_index": 1,
                "sweep_parameters": combo,
            },
        )
        results.append(result)
    return results


def save_experiment_results(project_root: str | Path, experiment_name: str, results: list[dict[str, Any]]) -> Path:
    project_root = Path(project_root)
    path = project_root / "outputs" / f"{experiment_name}_results.json"
    dump_json(path, results)
    return path


def format_experiment_results(results: list[dict[str, Any]]) -> str:
    payload = []
    for result in results:
        payload.append(
            {
                "run_id": result.get("run_id"),
                "program_id": result.get("program_id"),
                "experiment_name": result.get("experiment_name"),
                "scenario_name": result.get("scenario_name"),
                "output_dir": result.get("output_dir"),
                "summary": result.get("summary"),
            }
        )
    return json.dumps(payload, indent=2)
