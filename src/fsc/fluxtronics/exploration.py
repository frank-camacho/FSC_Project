from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from .engine import FluxEngine
from .program import load_program


DEFAULT_EXPRESSIVE_CASES = [
    "assets/programs/expressive_case_a_r_imp.yaml",
    "assets/programs/expressive_case_b_r_sus.yaml",
    "assets/programs/expressive_case_c_r_osc.yaml",
    "assets/programs/expressive_case_d_imp_sus.yaml",
    "assets/programs/expressive_case_e_asc_osc.yaml",
]


DEFAULT_PARAMETER_PROFILES = [
    {
        "profile": "legacy_reference",
        "field": {"alpha": 0.94, "beta": 0.16, "gamma": 0.08, "eta": 1.0, "nonlinearity": "tanh", "state_clip": 12.0},
        "amplitude_scale": 1.0,
        "sigma_scale": 1.0,
    },
    {
        "profile": "tanh_balanced",
        "field": {"alpha": 0.84, "beta": 0.11, "gamma": 0.18, "eta": 3.6, "nonlinearity": "tanh", "state_clip": 12.0},
        "amplitude_scale": 1.5,
        "sigma_scale": 1.0,
    },
    {
        "profile": "expressive_tanh",
        "field": {"alpha": 0.82, "beta": 0.1, "gamma": 0.22, "eta": 4.2, "nonlinearity": "tanh", "state_clip": 12.0},
        "amplitude_scale": 1.8,
        "sigma_scale": 0.95,
    },
    {
        "profile": "cubic_contrast",
        "field": {"alpha": 0.8, "beta": 0.09, "gamma": 0.24, "eta": 4.4, "nonlinearity": "cubic", "state_clip": 12.0},
        "amplitude_scale": 1.9,
        "sigma_scale": 0.9,
    },
    {
        "profile": "impulsive_cubic",
        "field": {"alpha": 0.76, "beta": 0.08, "gamma": 0.28, "eta": 5.0, "nonlinearity": "cubic", "state_clip": 12.0},
        "amplitude_scale": 2.1,
        "sigma_scale": 0.85,
    },
    {
        "profile": "stable_expressive",
        "field": {"alpha": 0.85, "beta": 0.12, "gamma": 0.2, "eta": 3.8, "nonlinearity": "tanh", "state_clip": 12.0},
        "amplitude_scale": 1.6,
        "sigma_scale": 1.05,
    },
]


def apply_profile(program, profile: dict[str, Any], render_enabled: bool) -> Any:
    candidate = deepcopy(program)
    for key, value in profile["field"].items():
        setattr(candidate.field, key, value)
    for event in candidate.events:
        params = dict(event.params)
        params["amplitude"] = float(params.get("amplitude", event.amplitude)) * float(profile["amplitude_scale"])
        params["sigma"] = float(params.get("sigma", event.sigma)) * float(profile["sigma_scale"])
        if event.entity_id == "R_OSC":
            params.setdefault("phase", 1.57079632679)
        event.params = params
        event.amplitude = params["amplitude"]
        event.sigma = params["sigma"]
    candidate.render.normalize_mode = "percentile_clip"
    candidate.render.auto_scale = True
    candidate.render.percentile_low = 1.0
    candidate.render.percentile_high = 99.0
    candidate.render.contrast_gain = 1.45
    candidate.render.visual_gamma = 0.9
    candidate.render.save_frames = render_enabled
    candidate.render.save_gif = render_enabled
    candidate.render.save_mp4 = False
    return candidate


def expressiveness_score(summary: dict[str, Any], saturated: bool) -> float:
    peak = min(summary.get("peak_abs", 0.0) / 6.0, 1.0)
    contrast = min(summary.get("max_spatial_contrast", 0.0) / 0.12, 1.0)
    variance = min(summary.get("max_variance", 0.0) / 1.2, 1.0)
    delta = min(summary.get("mean_frame_delta", 0.0) / 0.03, 1.0)
    activity = min(summary.get("max_active_regions", 0) / 8.0, 1.0)
    stable = 1.0 if summary.get("is_finite", False) else 0.0
    saturation_penalty = 0.85 if saturated else 1.0
    return stable * saturation_penalty * (0.3 * peak + 0.25 * contrast + 0.2 * variance + 0.15 * delta + 0.1 * activity)


def run_case_suite(project_root: str | Path, case_paths: list[str] | None, output_dir: str | Path) -> list[dict[str, Any]]:
    project_root = Path(project_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    engine = FluxEngine(project_root)
    results: list[dict[str, Any]] = []
    for case_path in case_paths or DEFAULT_EXPRESSIVE_CASES:
        program = load_program(project_root / case_path if not Path(case_path).is_absolute() else case_path)
        case_id = program.metadata.get("program_id", Path(case_path).stem)
        result = engine.run(
            program,
            output_dir / case_id,
            run_metadata={"experiment_name": "case_suite", "scenario_name": case_id},
        )
        results.append(
            {
                "case_id": case_id,
                "program_path": str(case_path),
                "run_id": result["run_id"],
                "output_dir": result["output_dir"],
                **result["summary"],
            }
        )
    return results


def run_parameter_sweep(
    project_root: str | Path,
    output_dir: str | Path,
    case_paths: list[str] | None = None,
    profiles: list[dict[str, Any]] | None = None,
    render_top_n: int = 1,
) -> list[dict[str, Any]]:
    project_root = Path(project_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    engine = FluxEngine(project_root)
    rows: list[dict[str, Any]] = []
    cases = case_paths or DEFAULT_EXPRESSIVE_CASES
    profiles = profiles or DEFAULT_PARAMETER_PROFILES
    for case_path in cases:
        base_program = load_program(project_root / case_path if not Path(case_path).is_absolute() else case_path)
        case_id = base_program.metadata.get("program_id", Path(case_path).stem)
        for profile in profiles:
            candidate = apply_profile(base_program, profile, render_enabled=False)
            run_dir = output_dir / "raw_runs" / case_id / profile["profile"]
            result = engine.run(
                candidate,
                run_dir,
                run_metadata={"experiment_name": "parameter_sweep", "scenario_name": f"{case_id}_{profile['profile']}"},
            )
            summary = result["summary"]
            row = {
                "case_id": case_id,
                "profile": profile["profile"],
                "run_id": result["run_id"],
                "output_dir": result["output_dir"],
                "alpha": candidate.field.alpha,
                "beta": candidate.field.beta,
                "gamma": candidate.field.gamma,
                "eta": candidate.field.eta,
                "nonlinearity": candidate.field.nonlinearity,
                "amplitude_scale": profile["amplitude_scale"],
                "sigma_scale": profile["sigma_scale"],
                "peak_abs": summary.get("peak_abs", 0.0),
                "max_spatial_contrast": summary.get("max_spatial_contrast", 0.0),
                "max_variance": summary.get("max_variance", 0.0),
                "max_active_regions": summary.get("max_active_regions", 0),
                "mean_frame_delta": summary.get("mean_frame_delta", 0.0),
                "time_to_dissipation": summary.get("time_to_dissipation"),
                "time_to_stabilization": summary.get("time_to_stabilization"),
                "stable": bool(summary.get("is_finite", False)),
            }
            row["saturated"] = bool(summary.get("peak_abs", 0.0) >= 0.98 * float(candidate.field.state_clip or 1e9))
            row["expressiveness_score"] = expressiveness_score(summary, saturated=row["saturated"]) if row["stable"] else 0.0
            rows.append(row)

    import csv
    import json

    summary_csv = output_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)

    cases_grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        cases_grouped.setdefault(row["case_id"], []).append(row)

    representatives: list[dict[str, Any]] = []
    for case_id, case_rows in cases_grouped.items():
        ranked = sorted(case_rows, key=lambda item: item["expressiveness_score"], reverse=True)[:render_top_n]
        for row in ranked:
            representatives.append(row)
            original_program_path = next(path for path in cases if load_program(project_root / path if not Path(path).is_absolute() else path).metadata.get("program_id", Path(path).stem) == case_id)
            base_program = load_program(project_root / original_program_path if not Path(original_program_path).is_absolute() else original_program_path)
            profile = next(item for item in profiles if item["profile"] == row["profile"])
            candidate = apply_profile(base_program, profile, render_enabled=True)
            representative = engine.run(
                candidate,
                output_dir / "representatives" / case_id / row["profile"],
                run_metadata={"experiment_name": "parameter_sweep_representative", "scenario_name": f"{case_id}_{row['profile']}"},
            )
            row["representative_run_id"] = representative["run_id"]
            row["representative_output_dir"] = representative["output_dir"]

    with (output_dir / "representatives.json").open("w", encoding="utf-8") as handle:
        json.dump(representatives, handle, indent=2)
    return rows
