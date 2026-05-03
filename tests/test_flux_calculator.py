from __future__ import annotations

from pathlib import Path

from fsc.arithmetic.calculator import build_result_dictionary, run_flux_calculation
from fsc.arithmetic.compiler import compile_expression
from fsc.arithmetic.parser import parse_expression


PROJECT_ROOT = Path("C:/FSC_Project")


def test_parse_and_compile_addition_expression() -> None:
    expression = parse_expression("2+3")
    compiled = compile_expression(expression, save_visuals=False)
    assert compiled.fid_id == "F_ADD"
    assert compiled.runes == ["R_NUM_2", "R_OP_ADD", "R_NUM_3", "R_EVAL"]
    right_event = compiled.program_payload["events"][2]
    assert right_event["params"]["slot_offset"] == 2
    expression_4 = parse_expression("4+1")
    compiled_4 = compile_expression(expression_4, save_visuals=False)
    assert compiled_4.runes == ["R_NUM_4", "R_OP_ADD", "R_NUM_1", "R_EVAL"]


def test_flux_calculator_end_to_end() -> None:
    dictionary_path = "outputs/test_result_dictionary.json"
    calibration_summary_path = "outputs/test_arithmetic_calibration_summary.json"
    build_result_dictionary(
        PROJECT_ROOT,
        repeats=1,
        dictionary_path=dictionary_path,
        calibration_summary_path=calibration_summary_path,
        save_visuals=False,
    )
    result = run_flux_calculation(
        PROJECT_ROOT,
        "1+1",
        dictionary_path=dictionary_path,
        auto_calibrate=False,
        save_visuals=False,
    )
    assert result["result"]["predicted_value"] == 2
    assert result["validation"]["matches"] is True
    assert Path(result["summary_path"]).exists()

    subtraction = run_flux_calculation(
        PROJECT_ROOT,
        "4-1",
        dictionary_path=dictionary_path,
        auto_calibrate=False,
        save_visuals=False,
    )
    assert subtraction["result"]["predicted_value"] == 3
    assert subtraction["validation"]["matches"] is True
