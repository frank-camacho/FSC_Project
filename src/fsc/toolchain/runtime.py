from __future__ import annotations

from pathlib import Path
from typing import Any

from fsc.arithmetic.calculator import build_result_dictionary
from fsc.arithmetic.compiler import compile_expression, program_from_payload
from fsc.arithmetic.parser import parse_expression
from fsc.arithmetic.result_dictionary import load_result_dictionary
from fsc.arithmetic.translator import translate_final_state_path
from fsc.fluxtronics.engine import FluxEngine
from fsc.utils.serialization import dump_json, dump_yaml

from .backend import compile_ir_to_backend_bundle
from .blocks import build_default_block_library
from .frontend import evaluate_source_classically, load_source_program, parse_source_program
from .ir import FSCOperationIR, FSCProgramIR, FSCScheduleIR, lower_frontend_to_ir
from .planner import build_execution_schedule


def compile_source_program(
    project_root: str | Path,
    source: str | Path,
    *,
    output_dir: str | Path | None = None,
    dictionary_path: str | Path = "outputs/result_dictionary.json",
) -> dict[str, Any]:
    project_root = Path(project_root)
    source_program = _load_source(project_root, source)
    program_ir = lower_frontend_to_ir(source_program)
    block_library = build_default_block_library()
    schedule = build_execution_schedule(program_ir, block_library)
    bundle = compile_ir_to_backend_bundle(
        project_root,
        source_program,
        program_ir,
        schedule,
        block_library,
        output_dir=output_dir,
        dictionary_path=dictionary_path,
    )
    classical_validation = evaluate_source_classically(source_program)
    frontend_validation_path = Path(bundle["bundle_dir"]) / "frontend_validation.json"
    dump_json(frontend_validation_path, classical_validation)
    return {
        **bundle,
        "frontend_validation_path": str(frontend_validation_path),
        "source_program": source_program,
        "program_ir": program_ir,
        "schedule": schedule,
        "block_library": block_library,
        "classical_validation": classical_validation,
    }


def run_source_program(
    project_root: str | Path,
    source: str | Path,
    *,
    output_dir: str | Path | None = None,
    dictionary_path: str | Path = "outputs/result_dictionary.json",
    auto_calibrate: bool = True,
    calibration_repeats: int = 3,
    save_visuals: bool = True,
) -> dict[str, Any]:
    project_root = Path(project_root)
    dictionary_file = _resolve_path(project_root, dictionary_path)
    if auto_calibrate and not dictionary_file.exists():
        build_result_dictionary(project_root, repeats=calibration_repeats, dictionary_path=dictionary_file, save_visuals=False)

    compilation = compile_source_program(
        project_root,
        source,
        output_dir=output_dir,
        dictionary_path=dictionary_file,
    )
    result_dictionary = load_result_dictionary(dictionary_file)
    engine = FluxEngine(project_root)

    program_ir: FSCProgramIR = compilation["program_ir"]
    schedule: FSCScheduleIR = compilation["schedule"]
    bundle_dir = Path(compilation["bundle_dir"])
    compiled_steps_dir = Path(compilation["compiled_steps_dir"])
    operations = {operation.op_id: operation for module in program_ir.modules for operation in module.operations}
    values = {value.value_id: value for value in program_ir.values}
    classical_trace = {entry["target"]: entry for entry in compilation["classical_validation"]["trace"]}
    runtime_values = {value.value_id: value.literal for value in program_ir.values if value.kind == "const"}
    operation_results: dict[str, dict[str, Any]] = {}
    execution_trace: list[dict[str, Any]] = []

    for event in schedule.planned_events:
        operation = operations[event.operation_id]
        resolved_inputs = [_resolve_runtime_value(value_id, values, runtime_values) for value_id in operation.inputs]
        expression_text = _build_expression_text(operation, resolved_inputs)
        arithmetic_expression = parse_expression(expression_text)
        compiled = compile_expression(
            arithmetic_expression,
            save_visuals=save_visuals,
            program_id_prefix=f"TC_{program_ir.program_id.upper()}",
        )
        compiled.program_payload["metadata"]["toolchain_parent_program_id"] = program_ir.program_id
        compiled.program_payload["metadata"]["toolchain_step_id"] = event.step_id
        compiled.program_payload["metadata"]["toolchain_operation_id"] = operation.op_id
        compiled.program_payload["metadata"]["logical_window"] = {
            "start": event.logical_start,
            "end": event.logical_end,
            "read_at": event.read_at,
        }
        step_program_path = compiled_steps_dir / f"{event.step_id}.yaml"
        dump_yaml(step_program_path, compiled.program_payload)
        program = program_from_payload(compiled.program_payload)
        engine_result = engine.run(
            program,
            run_metadata={
                "experiment_name": "fsc_toolchain",
                "scenario_name": f"{program_ir.program_id}_{operation.target_name}",
                "board_id": event.board_id,
                "logical_step_id": event.step_id,
            },
        )
        translation = translate_final_state_path(engine_result["final_state_path"], result_dictionary)
        runtime_values[operation.output] = translation["predicted_value"]
        trace_entry = {
            "step_id": event.step_id,
            "operation_id": operation.op_id,
            "target_name": operation.target_name,
            "board_id": event.board_id,
            "block_name": operation.block_name,
            "input_values": resolved_inputs,
            "expression_text": expression_text,
            "compiled_program_path": str(step_program_path),
            "engine_run_id": engine_result["run_id"],
            "engine_output_dir": engine_result["output_dir"],
            "final_state_path": engine_result["final_state_path"],
            "translation": translation,
            "metrics": engine_result["summary"],
            "validation": {
                "expected_classical": classical_trace.get(operation.target_name, {}).get("value"),
                "matches": classical_trace.get(operation.target_name, {}).get("value") == translation["predicted_value"],
                "note": "Classical expectation is recorded for evaluation only.",
            },
        }
        operation_results[operation.output] = trace_entry
        execution_trace.append(trace_entry)

    emitted_outputs = []
    for planned_read in schedule.planned_reads:
        if planned_read.source_value not in runtime_values:
            raise ValueError(f"Read source '{planned_read.source_value}' was not materialized.")
        source_trace = operation_results.get(planned_read.source_value, {})
        emitted_outputs.append(
            {
                "read_id": planned_read.read_id,
                "target_name": planned_read.target_name,
                "logical_time": planned_read.logical_time,
                "predicted_value": runtime_values[planned_read.source_value],
                "confidence": source_trace.get("translation", {}).get("confidence"),
                "result_id": source_trace.get("translation", {}).get("result_id"),
                "source_operation_id": planned_read.source_operation_id,
                "engine_output_dir": source_trace.get("engine_output_dir"),
            }
        )

    classical_emissions = compilation["classical_validation"]["emissions"]
    validation = {
        "expected_emissions": classical_emissions,
        "matches": [
            {
                "name": emission["name"],
                "expected_classical": emission["value"],
                "predicted_value": next(
                    item["predicted_value"] for item in emitted_outputs if item["target_name"] == emission["name"]
                ),
                "matches": next(
                    item["predicted_value"] for item in emitted_outputs if item["target_name"] == emission["name"]
                )
                == emission["value"],
            }
            for emission in classical_emissions
        ],
        "note": "Classical evaluation is used only for validation. Emitted values come from translated fluxtronic states.",
    }
    final_output = emitted_outputs[-1] if emitted_outputs else None
    execution_result = {
        "program_id": program_ir.program_id,
        "source_path": compilation["source_path"],
        "ir_path": compilation["ir_path"],
        "schedule_path": compilation["schedule_path"],
        "compiled_program_yaml": compilation["compiled_program_yaml"],
        "compiled_program_json": compilation["compiled_program_json"],
        "dictionary_path": str(dictionary_file),
        "execution_mode": "sequential_flux_jobs",
        "execution_trace": execution_trace,
        "emitted_outputs": emitted_outputs,
        "final_output": final_output,
        "final_state_path": execution_trace[-1]["final_state_path"] if execution_trace else None,
        "confidence": final_output["confidence"] if final_output else None,
        "validation": validation,
    }
    execution_result_path = bundle_dir / "execution_result.json"
    dump_json(execution_result_path, execution_result)
    return {
        **execution_result,
        "execution_result_path": str(execution_result_path),
        "bundle_dir": str(bundle_dir),
    }


def _load_source(project_root: Path, source: str | Path):
    if isinstance(source, Path):
        path = source if source.is_absolute() else project_root / source
        return load_source_program(path)
    path = Path(str(source))
    if "\n" not in str(source) and path.suffix and ((path.is_absolute() and path.exists()) or (project_root / path).exists()):
        resolved = path if path.is_absolute() else project_root / path
        return load_source_program(resolved)
    return parse_source_program(str(source), program_id="inline_program")


def _build_expression_text(operation: FSCOperationIR, resolved_inputs: list[int]) -> str:
    if operation.op_name == "add":
        return f"{resolved_inputs[0]}+{resolved_inputs[1]}"
    if operation.op_name == "sub":
        return f"{resolved_inputs[0]}-{resolved_inputs[1]}"
    raise NotImplementedError(f"Runtime backend does not support operation '{operation.op_name}'.")


def _resolve_runtime_value(value_id: str, values: dict[str, Any], runtime_values: dict[str, int | None]) -> int:
    if value_id not in runtime_values or runtime_values[value_id] is None:
        value = values[value_id]
        raise ValueError(f"Value '{value.source_symbol or value_id}' is not available at runtime.")
    return int(runtime_values[value_id])


def _resolve_path(project_root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root / path
