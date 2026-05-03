from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fsc.fluxtronics.engine import FluxEngine
from fsc.utils.serialization import dump_json, dump_yaml

from .calculator import build_result_dictionary
from .compiler import ACCUMULATOR_Y, compile_expression, program_from_payload
from .parser import evaluate_expression_for_validation, parse_expression
from .result_dictionary import load_result_dictionary
from .translator import translate_final_state, translate_final_state_path


def run_parallel_flux_calculation(
    project_root: str | Path,
    expression_a: str,
    expression_b: str,
    dictionary_path: str | Path = "outputs/result_dictionary.json",
    auto_calibrate: bool = True,
    calibration_repeats: int = 3,
    rebuild_dictionary: bool = False,
    save_visuals: bool = True,
) -> dict[str, Any]:
    project_root = Path(project_root)
    dictionary_file = _resolve_path(project_root, dictionary_path)
    if rebuild_dictionary or (auto_calibrate and not dictionary_file.exists()):
        build_result_dictionary(project_root, repeats=calibration_repeats, dictionary_path=dictionary_file, save_visuals=False)
    result_dictionary = load_result_dictionary(dictionary_file)

    parsed = [parse_expression(expression_a), parse_expression(expression_b)]
    lane_positions = [28.0, 70.0]
    compiled = [
        compile_expression(parsed[0], save_visuals=False, lane_y=lane_positions[0], program_id_prefix="PAIR_A"),
        compile_expression(parsed[1], save_visuals=False, lane_y=lane_positions[1], program_id_prefix="PAIR_B"),
    ]
    merged_payload = _merge_payloads(compiled, save_visuals=save_visuals)
    merged_program = program_from_payload(merged_payload)

    engine = FluxEngine(project_root)
    baseline_results = []
    baseline_states = []
    for expression, lane_y in zip(parsed, lane_positions, strict=False):
        single_compiled = compile_expression(expression, save_visuals=False, lane_y=lane_y, program_id_prefix="BASELINE")
        single_program = program_from_payload(single_compiled.program_payload)
        single_result = engine.run(
            single_program,
            run_metadata={
                "experiment_name": "flux_calculator_parallel_baseline",
                "scenario_name": expression.expression_id,
            },
        )
        baseline_results.append(single_result)
        baseline_states.append(np.load(single_result["final_state_path"]))

    pair_result = engine.run(
        merged_program,
        run_metadata={
            "experiment_name": "flux_calculator_parallel",
            "scenario_name": f"{parsed[0].expression_id}__{parsed[1].expression_id}",
        },
    )
    output_dir = Path(pair_result["output_dir"])
    compiled_program_path = output_dir / "parallel_compiled_program.yaml"
    dump_yaml(compiled_program_path, merged_payload)

    pair_state = np.load(pair_result["final_state_path"])
    lane_results = []
    lane_errors = []
    for expression, lane_y, baseline_state, baseline_result in zip(parsed, lane_positions, baseline_states, baseline_results, strict=False):
        canonical_pair_state = canonicalize_lane_state(pair_state, lane_y)
        canonical_baseline_state = canonicalize_lane_state(baseline_state, lane_y)
        translation = translate_final_state(canonical_pair_state, result_dictionary)
        baseline_translation = translate_final_state(canonical_baseline_state, result_dictionary)
        lane_error = _relative_error(canonical_pair_state, canonical_baseline_state)
        lane_errors.append(lane_error)
        lane_results.append(
            {
                "expression": expression.raw_expression,
                "expected_classical": evaluate_expression_for_validation(expression),
                "lane_y": lane_y,
                "translation": translation,
                "baseline_translation": baseline_translation,
                "lane_interference_error": lane_error,
                "baseline_output_dir": baseline_result["output_dir"],
            }
        )

    global_translation = translate_final_state_path(pair_result["final_state_path"], result_dictionary)
    superposed_state = baseline_states[0] + baseline_states[1]
    superposition_error = _relative_error(pair_state, superposed_state)
    novelty = assess_novelty(global_translation, result_dictionary)

    summary = {
        "expressions": [expression_a, expression_b],
        "layout": {
            "lane_positions": lane_positions,
            "encoding": "parallel_unary_slot_lanes",
        },
        "compiled_program_path": str(compiled_program_path),
        "dictionary_path": str(dictionary_file),
        "global_state": {
            "translation": global_translation,
            "is_novel_output_state": novelty["is_novel"],
            "novelty_reason": novelty["reason"],
        },
        "lane_results": lane_results,
        "interference": {
            "superposition_error": superposition_error,
            "lane_interference_error_mean": float(np.mean(lane_errors)),
            "lane_interference_error_max": float(np.max(lane_errors)),
            "max_abs_difference": float(np.max(np.abs(pair_state - superposed_state))),
        },
        "output_dir": str(output_dir),
        "gif_path": pair_result["render_outputs"].get("gif_path", ""),
        "final_state_path": pair_result["final_state_path"],
        "run_id": pair_result["run_id"],
        "metrics": pair_result["summary"],
    }
    summary_path = output_dir / "parallel_calculator_summary.json"
    dump_json(summary_path, summary)
    return {
        **summary,
        "summary_path": str(summary_path),
    }


def canonicalize_lane_state(
    final_state: np.ndarray,
    source_lane_y: float,
    canonical_lane_y: float = ACCUMULATOR_Y,
    band_half_height: int = 20,
) -> np.ndarray:
    source_lane = int(round(source_lane_y))
    canonical_lane = int(round(canonical_lane_y))
    payload = np.zeros_like(final_state)
    src_start = max(0, source_lane - band_half_height)
    src_end = min(final_state.shape[0], source_lane + band_half_height)
    dst_start = max(0, canonical_lane - band_half_height)
    dst_end = min(final_state.shape[0], dst_start + (src_end - src_start))
    payload[dst_start:dst_end, :] = final_state[src_start : src_start + (dst_end - dst_start), :]
    return payload


def assess_novelty(translation: dict[str, Any], result_dictionary: dict[str, Any]) -> dict[str, Any]:
    prototypes = {prototype["result_id"]: prototype for prototype in result_dictionary.get("result_prototypes", [])}
    prototype = prototypes.get(translation["result_id"])
    if not prototype:
        return {"is_novel": True, "reason": "best prototype missing"}
    tolerance = float(prototype.get("tolerances", {}).get("state_distance_max", 0.0))
    best_distance = float(translation["best_distance"])
    is_novel = best_distance > max(tolerance, 1e-6)
    reason = "global state exceeds single-result tolerance" if is_novel else "global state still fits a known result prototype"
    return {"is_novel": is_novel, "reason": reason}


def _merge_payloads(compiled_programs: list[Any], save_visuals: bool) -> dict[str, Any]:
    base = compiled_programs[0].program_payload
    return {
        "metadata": {
            "program_id": f"PARALLEL_{compiled_programs[0].expression.expression_id.upper()}__{compiled_programs[1].expression.expression_id.upper()}",
            "description": "Two arithmetic expressions executed in the same flux field.",
            "application": "flux_calculator_parallel_v0_1",
            "fid_id": "F_ADD_PARALLEL",
            "expressions": [item.expression.raw_expression for item in compiled_programs],
        },
        "grid": dict(base["grid"]),
        "field": dict(base["field"]),
        "events": [event for item in compiled_programs for event in item.program_payload["events"]],
        "render": {
            **dict(base["render"]),
            "save_frames": save_visuals,
            "save_gif": save_visuals,
        },
    }


def _relative_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    if denom < 1e-8:
        return float(np.linalg.norm(a - b))
    return float(np.linalg.norm(a - b) / denom)


def _resolve_path(project_root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root / path
