from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fsc.fluxtronics.engine import FluxEngine
from fsc.utils.serialization import dump_json, dump_yaml, utc_now

from .compiler import compile_expression, program_from_payload
from .parser import evaluate_expression_for_validation, parse_expression
from .result_dictionary import (
    build_calibration_expression_plan,
    build_dictionary_payload,
    load_result_dictionary,
    save_result_dictionary,
    state_to_fingerprint,
    summarize_metrics,
)
from .translator import translate_final_state_path


def build_result_dictionary(
    project_root: str | Path,
    repeats: int = 3,
    dictionary_path: str | Path = "outputs/result_dictionary.json",
    calibration_summary_path: str | Path = "outputs/arithmetic_calibration_summary.json",
    save_visuals: bool = False,
) -> dict[str, Any]:
    project_root = Path(project_root)
    dictionary_file = _resolve_path(project_root, dictionary_path)
    calibration_summary_file = _resolve_path(project_root, calibration_summary_path)
    engine = FluxEngine(project_root)

    records: list[dict[str, Any]] = []
    for operator_name, expressions in build_calibration_expression_plan().items():
        for expression_text in expressions:
            expression = parse_expression(expression_text)
            expected_result = evaluate_expression_for_validation(expression)
            for repeat_index in range(repeats):
                compiled = compile_expression(expression, save_visuals=save_visuals)
                program = program_from_payload(compiled.program_payload)
                result = engine.run(
                    program,
                    run_metadata={
                        "experiment_name": "arithmetic_calibration",
                        "scenario_name": expression.expression_id,
                        "repeat_index": repeat_index + 1,
                        "operator": operator_name,
                    },
                )
                output_dir = Path(result["output_dir"])
                compiled_program_path = output_dir / "compiled_program.yaml"
                dump_yaml(compiled_program_path, compiled.program_payload)
                final_state = np.load(result["final_state_path"])
                records.append(
                    {
                        "run_id": result["run_id"],
                        "expression": expression.raw_expression,
                        "operator": operator_name,
                        "expected_result": expected_result,
                        "fingerprint": state_to_fingerprint(final_state),
                        "metric_centroid": summarize_metrics(result["summary"]),
                        "output_dir": str(output_dir),
                        "compiled_program_path": str(compiled_program_path),
                        "final_state_path": result["final_state_path"],
                    }
                )

    dictionary_payload = build_dictionary_payload(records)
    save_result_dictionary(dictionary_file, dictionary_payload)
    calibration_summary = {
        "generated_at": utc_now().isoformat(),
        "dictionary_path": str(dictionary_file),
        "records": [
            {
                "run_id": record["run_id"],
                "expression": record["expression"],
                "operator": record["operator"],
                "expected_result": record["expected_result"],
                "output_dir": record["output_dir"],
                "compiled_program_path": record["compiled_program_path"],
            }
            for record in records
        ],
    }
    dump_json(calibration_summary_file, calibration_summary)
    return {
        "dictionary_path": str(dictionary_file),
        "calibration_summary_path": str(calibration_summary_file),
        "prototype_count": len(dictionary_payload["result_prototypes"]),
        "records": calibration_summary["records"],
    }


def run_flux_calculation(
    project_root: str | Path,
    expression_text: str,
    dictionary_path: str | Path = "outputs/result_dictionary.json",
    auto_calibrate: bool = True,
    calibration_repeats: int = 3,
    save_visuals: bool = True,
) -> dict[str, Any]:
    project_root = Path(project_root)
    dictionary_file = _resolve_path(project_root, dictionary_path)
    expression = parse_expression(expression_text)
    if expression.operator in {"-", "*", "/"}:
        from .service import run_flux_computation_trace

        trace = run_flux_computation_trace(
            project_root,
            expression_text,
            dictionary_path=dictionary_file,
            auto_calibrate=auto_calibrate,
            calibration_repeats=calibration_repeats,
            save_visuals=save_visuals,
        )
        final_step = trace["steps"][-1] if trace["steps"] else {}
        result_payload = dict(final_step.get("translation", {}))
        result_payload["predicted_value"] = trace["final_result"]["predicted_value"]
        result_payload["confidence"] = trace["final_result"]["confidence"]
        expected_result = trace["classical_expected"]
        summary_payload = {
            "expression": expression.raw_expression,
            "parsed_expression": {
                "operand_left": expression.operand_left,
                "operator": expression.operator,
                "operand_right": expression.operand_right,
            },
            "fid_id": final_step.get("fid_id"),
            "runes": final_step.get("runes", []),
            "compiled_program_path": final_step.get("compiled_program_path", ""),
            "result": result_payload,
            "validation": {
                "expected_classical": expected_result,
                "matches": trace["final_result"]["matches"],
                "note": "Expected classical result is used only for evaluation; inference comes from FSC execution trace.",
            },
            "output_dir": final_step.get("output_dir", ""),
            "gif_path": "",
            "run_id": "",
            "metrics": final_step.get("metrics", {}),
            "result_dictionary_path": str(dictionary_file),
            "final_state_path": final_step.get("final_state_path", ""),
            "execution_trace": trace["steps"],
            "execution_mode": trace["execution_mode"],
        }
        summary_path = Path(summary_payload["output_dir"]) / "calculator_summary.json"
        dump_json(summary_path, summary_payload)
        return {**summary_payload, "summary_path": str(summary_path)}
    if auto_calibrate and not dictionary_file.exists():
        build_result_dictionary(project_root, repeats=calibration_repeats, dictionary_path=dictionary_file, save_visuals=False)
    result_dictionary = load_result_dictionary(dictionary_file)

    compiled = compile_expression(expression, save_visuals=save_visuals)
    program = program_from_payload(compiled.program_payload)
    engine = FluxEngine(project_root)
    engine_result = engine.run(
        program,
        run_metadata={
            "experiment_name": "flux_calculator",
            "scenario_name": expression.expression_id,
        },
    )
    output_dir = Path(engine_result["output_dir"])
    compiled_program_path = output_dir / "compiled_program.yaml"
    dump_yaml(compiled_program_path, compiled.program_payload)

    if expression.operator in {"+", "-"}:
        translation = translate_final_state_path(engine_result["final_state_path"], result_dictionary, operator=expression.operator)
    else:
        translation = translate_final_state_path(engine_result["final_state_path"], result_dictionary)
    expected_result = evaluate_expression_for_validation(expression)
    summary_payload = {
        "expression": expression.raw_expression,
        "parsed_expression": {
            "operand_left": expression.operand_left,
            "operator": expression.operator,
            "operand_right": expression.operand_right,
        },
        "fid_id": compiled.fid_id,
        "runes": compiled.runes,
        "compiled_program_path": str(compiled_program_path),
        "result": translation,
        "validation": {
            "expected_classical": expected_result,
            "matches": translation["predicted_value"] == expected_result,
            "note": "Expected classical result is used only for evaluation; inference comes from final state translation.",
        },
        "output_dir": str(output_dir),
        "gif_path": engine_result["render_outputs"].get("gif_path", ""),
        "run_id": engine_result["run_id"],
        "metrics": engine_result["summary"],
        "result_dictionary_path": str(dictionary_file),
        "final_state_path": engine_result["final_state_path"],
    }
    summary_path = output_dir / "calculator_summary.json"
    dump_json(summary_path, summary_payload)
    return {
        **summary_payload,
        "summary_path": str(summary_path),
    }
def _resolve_path(project_root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root / path
