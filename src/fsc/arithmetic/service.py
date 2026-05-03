from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import ndimage

from fsc.fluxtronics.engine import FluxEngine
from fsc.utils.serialization import dump_json, dump_yaml

from .calculator import build_result_dictionary
from .compiler import SLOT_COUNT, compile_expression, program_from_payload
from .parser import evaluate_expression_for_validation, parse_expression
from .result_dictionary import load_result_dictionary
from .translator import translate_final_state_path


EventCallback = Callable[[dict[str, Any]], None]
USER_LITERAL_MAX = 6
SUBTRACTION_COMPLEMENT_BASE = 6


def run_flux_computation_trace(
    project_root: str | Path,
    expression_text: str,
    *,
    dictionary_path: str | Path = "outputs/result_dictionary.json",
    auto_calibrate: bool = True,
    calibration_repeats: int = 1,
    save_visuals: bool = False,
    on_event: EventCallback | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    dictionary_file = _resolve_path(project_root, dictionary_path)
    if auto_calibrate and not dictionary_file.exists():
        build_result_dictionary(project_root, repeats=calibration_repeats, dictionary_path=dictionary_file, save_visuals=False)
    result_dictionary = load_result_dictionary(dictionary_file)

    expression = parse_expression(expression_text)
    validation = validate_expression_domain(expression)
    emit(on_event, {"type": "session_started", "expression": expression.raw_expression, "validation": validation})

    classical_expected = evaluate_expression_for_validation(expression)
    plan = build_execution_plan(expression)
    emit(
        on_event,
        {
            "type": "expression_parsed",
            "expression": expression.raw_expression,
            "parsed_expression": {
                "operand_left": expression.operand_left,
                "operator": expression.operator,
                "operand_right": expression.operand_right,
            },
            "classical_expected": classical_expected,
            "plan": plan,
        },
    )

    engine = FluxEngine(project_root)
    steps: list[dict[str, Any]] = []
    current_values = {
        "accumulator": 0,
        "remaining": expression.operand_left,
        "quotient": 0,
    }

    if expression.operator in {"+", "-"}:
        if expression.operator == "+":
            step = run_primitive_step(
                engine,
                result_dictionary,
                expression.raw_expression,
                step_index=1,
                label="primitive_add",
                expected_result=classical_expected,
                save_visuals=save_visuals,
                on_event=on_event,
            )
            steps.append(step)
            final_value = int(step["translation"]["predicted_value"])
        else:
            transformed_rhs = SUBTRACTION_COMPLEMENT_BASE - expression.operand_right
            primitive_expression = f"{expression.operand_left}+{transformed_rhs}"
            raw_expected = expression.operand_left + transformed_rhs
            step = run_primitive_step(
                engine,
                result_dictionary,
                primitive_expression,
                step_index=1,
                label="primitive_sub_via_complement_add",
                expected_result=raw_expected,
                save_visuals=save_visuals,
                on_event=on_event,
                parent_operator="-",
            )
            raw_predicted = int(step["translation"]["predicted_value"])
            step["decoded_result"] = raw_predicted - SUBTRACTION_COMPLEMENT_BASE
            step["decode_rule"] = f"raw_result - {SUBTRACTION_COMPLEMENT_BASE}"
            steps.append(step)
            final_value = step["decoded_result"]
    elif expression.operator == "*":
        final_value = 0
        for iteration in range(expression.operand_right):
            primitive_expression = f"{current_values['accumulator']}+{expression.operand_left}"
            expected = current_values["accumulator"] + expression.operand_left
            step = run_primitive_step(
                engine,
                result_dictionary,
                primitive_expression,
                step_index=len(steps) + 1,
                label=f"multiply_accumulate_{iteration + 1}",
                expected_result=expected,
                save_visuals=save_visuals,
                on_event=on_event,
                parent_operator="*",
            )
            steps.append(step)
            final_value = int(step["translation"]["predicted_value"])
            current_values["accumulator"] = final_value
        if expression.operand_right == 0:
            final_value = 0
    elif expression.operator == "/":
        final_value = 0
        if expression.operand_left == 0:
            final_value = 0
        else:
            while current_values["remaining"] > 0:
                transformed_rhs = SUBTRACTION_COMPLEMENT_BASE - expression.operand_right
                step_sub = run_primitive_step(
                    engine,
                    result_dictionary,
                    f"{current_values['remaining']}+{transformed_rhs}",
                    step_index=len(steps) + 1,
                    label=f"division_subtract_{len(steps) + 1}",
                    expected_result=current_values["remaining"] + transformed_rhs,
                    save_visuals=save_visuals,
                    on_event=on_event,
                    parent_operator="/",
                )
                steps.append(step_sub)
                raw_remaining = int(step_sub["translation"]["predicted_value"])
                current_values["remaining"] = raw_remaining - SUBTRACTION_COMPLEMENT_BASE
                step_sub["decoded_result"] = current_values["remaining"]
                step_sub["decode_rule"] = f"raw_result - {SUBTRACTION_COMPLEMENT_BASE}"
                step_add = run_primitive_step(
                    engine,
                    result_dictionary,
                    f"{current_values['quotient']}+1",
                    step_index=len(steps) + 1,
                    label=f"division_increment_{len(steps) + 1}",
                    expected_result=current_values["quotient"] + 1,
                    save_visuals=save_visuals,
                    on_event=on_event,
                    parent_operator="/",
                )
                steps.append(step_add)
                current_values["quotient"] = int(step_add["translation"]["predicted_value"])
                final_value = current_values["quotient"]
    else:
        raise ValueError(f"Unsupported operator: {expression.operator}")

    confidence = float(steps[-1]["translation"]["confidence"]) if steps else 1.0
    final_summary = {
        "expression": expression.raw_expression,
        "parsed_expression": {
            "operand_left": expression.operand_left,
            "operator": expression.operator,
            "operand_right": expression.operand_right,
        },
        "classical_expected": classical_expected,
        "execution_mode": plan["mode"],
        "steps": steps,
        "final_result": {
            "predicted_value": final_value,
            "expected_classical": classical_expected,
            "matches": final_value == classical_expected,
            "confidence": confidence,
            "step_count": len(steps),
            "remainder": current_values["remaining"] if expression.operator == "/" else None,
        },
        "dictionary_path": str(dictionary_file),
    }
    if steps:
        result_path = Path(steps[-1]["output_dir"]) / "computation_trace.json"
        dump_json(result_path, final_summary)
        final_summary["trace_path"] = str(result_path)
    emit(on_event, {"type": "session_finished", "summary": final_summary})
    return final_summary


def validate_expression_domain(expression) -> dict[str, Any]:
    if max(expression.operand_left, expression.operand_right) > USER_LITERAL_MAX:
        raise ValueError(f"Dashboard calculator v1 accepts operands within 0..{USER_LITERAL_MAX}.")
    if expression.operator == "+":
        result = evaluate_expression_for_validation(expression)
        if result > SLOT_COUNT:
            raise ValueError(f"Addition result must stay within 0..{SLOT_COUNT}.")
    if expression.operator == "-":
        if expression.operand_left < expression.operand_right:
            raise ValueError("Subtraction currently requires a non-negative result in FSC v1.")
        if expression.operand_left + (SUBTRACTION_COMPLEMENT_BASE - expression.operand_right) > SLOT_COUNT:
            raise ValueError("Subtraction complement transform exceeds the current FSC field capacity.")
    if expression.operator == "*":
        result = evaluate_expression_for_validation(expression)
        if result > SLOT_COUNT:
            raise ValueError(f"Multiplication currently requires result <= {SLOT_COUNT}.")
    if expression.operator == "/":
        if expression.operand_right == 0:
            raise ValueError("Division by zero is not supported.")
        if expression.operand_left % expression.operand_right != 0:
            raise ValueError("Division currently requires an exact integer quotient in FSC v1.")
        quotient = evaluate_expression_for_validation(expression)
        if quotient > SLOT_COUNT:
            raise ValueError(f"Division quotient must stay within 0..{SLOT_COUNT}.")
    return {"supported": True, "slot_capacity": SLOT_COUNT}


def build_execution_plan(expression) -> dict[str, Any]:
    if expression.operator in {"+", "-"}:
        if expression.operator == "-":
            return {
                "mode": "complement_addition",
                "primitive_count": 1,
                "description": f"Subtraction is encoded as bounded complement addition with base {SUBTRACTION_COMPLEMENT_BASE}.",
                "rune_sequence": [
                    f"R_NUM_{expression.operand_left}",
                    "R_OP_ADD",
                    f"R_NUM_{SUBTRACTION_COMPLEMENT_BASE - expression.operand_right}",
                    "R_EVAL",
                ],
                "decode_rule": f"raw_result - {SUBTRACTION_COMPLEMENT_BASE}",
            }
        return {
            "mode": "primitive_flux_operation",
            "primitive_count": 1,
            "description": f"Direct FSC primitive for {expression.operator}.",
            "rune_sequence": expression.tokens,
        }
    if expression.operator == "*":
        return {
            "mode": "repeated_addition",
            "primitive_count": expression.operand_right,
            "description": "Multiplication is decomposed into repeated FSC additions.",
            "rune_sequences": [
                ["R_NUM_ACC", "R_OP_ADD", f"R_NUM_{expression.operand_left}", "R_EVAL"]
                for _ in range(max(expression.operand_right, 1))
            ],
        }
    return {
        "mode": "repeated_complement_subtraction_with_increment",
        "primitive_count": expression.operand_left // max(expression.operand_right, 1) * 2 if expression.operand_right else 0,
        "description": "Division is decomposed into complement-coded FSC subtraction steps plus FSC quotient increments.",
        "rune_sequences": [
            [
                f"R_NUM_{expression.operand_left}",
                "R_OP_ADD",
                f"R_NUM_{SUBTRACTION_COMPLEMENT_BASE - expression.operand_right}",
                "R_EVAL",
            ],
            ["R_NUM_0", "R_OP_ADD", "R_NUM_1", "R_EVAL"],
        ],
    }


def run_primitive_step(
    engine: FluxEngine,
    result_dictionary: dict[str, Any],
    expression_text: str,
    *,
    step_index: int,
    label: str,
    expected_result: int,
    save_visuals: bool,
    on_event: EventCallback | None,
    parent_operator: str | None = None,
) -> dict[str, Any]:
    expression = parse_expression(expression_text)
    compiled = compile_expression(expression, save_visuals=save_visuals, program_id_prefix="DASH")
    program = program_from_payload(compiled.program_payload)
    emit(
        on_event,
        {
            "type": "step_started",
            "step_index": step_index,
            "label": label,
            "primitive_expression": expression.raw_expression,
            "runes": compiled.runes,
            "fid_id": compiled.fid_id,
            "expected_result": expected_result,
        },
    )

    frame_observer = build_frame_observer(on_event, step_index, label, expression.raw_expression, program.field.frames)
    engine_result = engine.run(
        program,
        run_metadata={
            "experiment_name": "dashboard_calculator",
            "scenario_name": f"{label}_{expression.expression_id}",
            "parent_operator": parent_operator or expression.operator,
            "primitive_expression": expression.raw_expression,
            "step_index": step_index,
        },
        frame_observer=frame_observer,
    )
    output_dir = Path(engine_result["output_dir"])
    compiled_program_path = output_dir / "compiled_program.yaml"
    dump_yaml(compiled_program_path, compiled.program_payload)
    translation = translate_final_state_path(engine_result["final_state_path"], result_dictionary, operator=expression.operator)
    step_summary = {
        "step_index": step_index,
        "label": label,
        "primitive_expression": expression.raw_expression,
        "primitive_operator": expression.operator,
        "fid_id": compiled.fid_id,
        "runes": compiled.runes,
        "expected_result": expected_result,
        "translation": translation,
        "output_dir": engine_result["output_dir"],
        "compiled_program_path": str(compiled_program_path),
        "final_state_path": engine_result["final_state_path"],
        "metrics": engine_result["summary"],
        "matches_expected": int(translation["predicted_value"]) == expected_result,
    }
    emit(
        on_event,
        {
            "type": "step_finished",
            "step_index": step_index,
            "label": label,
            "summary": step_summary,
        },
    )
    return step_summary


def build_frame_observer(
    on_event: EventCallback | None,
    step_index: int,
    label: str,
    expression_text: str,
    frames_total: int,
) -> EventCallback:
    def _observer(payload: dict[str, Any]) -> None:
        state = np.asarray(payload["state"], dtype=np.float32)
        emit(
            on_event,
            {
                "type": "step_frame",
                "step_index": step_index,
                "label": label,
                "primitive_expression": expression_text,
                "frame_index": payload["frame_index"],
                "frames_total": frames_total,
                "state": downsample_state(state).tolist(),
                "metrics": payload["metrics"],
                "field_peak": float(np.max(np.abs(state))),
            },
        )

    return _observer


def downsample_state(state: np.ndarray, target_shape: tuple[int, int] = (32, 32)) -> np.ndarray:
    zoom = (
        target_shape[0] / max(state.shape[0], 1),
        target_shape[1] / max(state.shape[1], 1),
    )
    return ndimage.zoom(state, zoom=zoom, order=1).astype(np.float32)


def emit(on_event: EventCallback | None, payload: dict[str, Any]) -> None:
    if on_event is not None:
        on_event(payload)


def _resolve_path(project_root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root / path
