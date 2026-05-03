from __future__ import annotations

from pathlib import Path

from fsc.arithmetic.calculator import build_result_dictionary
from fsc.toolchain import build_execution_schedule, compile_source_program, lower_frontend_to_ir, parse_source_program, run_source_program


PROJECT_ROOT = Path("C:/FSC_Project")


def test_lower_frontend_to_ir_and_schedule() -> None:
    source = "x = add(2,3)\ny = add(x,1)\nemit y\n"
    program = parse_source_program(source, program_id="toolchain_test")
    ir = lower_frontend_to_ir(program)
    schedule = build_execution_schedule(ir)
    operations = ir.modules[0].operations
    reads = ir.modules[0].reads

    assert len(operations) == 2
    assert operations[0].block_name == "ADD"
    assert operations[1].dependencies == [operations[0].op_id]
    assert len(reads) == 1
    assert schedule.planned_events[1].logical_start >= schedule.planned_events[0].recovery_until
    assert schedule.planned_reads[0].source_operation_id == operations[1].op_id


def test_run_source_program_end_to_end() -> None:
    dictionary_path = "outputs/test_toolchain_result_dictionary.json"
    calibration_summary_path = "outputs/test_toolchain_arithmetic_calibration_summary.json"
    build_result_dictionary(
        PROJECT_ROOT,
        repeats=1,
        dictionary_path=dictionary_path,
        calibration_summary_path=calibration_summary_path,
        save_visuals=False,
    )
    result = run_source_program(
        PROJECT_ROOT,
        PROJECT_ROOT / "examples" / "toolchain" / "example_b.fsc",
        output_dir=PROJECT_ROOT / "outputs" / "test_toolchain_example_b",
        dictionary_path=dictionary_path,
        auto_calibrate=False,
        save_visuals=False,
    )
    assert result["final_output"]["predicted_value"] == 4
    assert all(item["matches"] for item in result["validation"]["matches"])
    assert Path(result["execution_result_path"]).exists()


def test_compile_source_program_artifacts() -> None:
    result = compile_source_program(
        PROJECT_ROOT,
        PROJECT_ROOT / "examples" / "toolchain" / "example_a.fsc",
        output_dir=PROJECT_ROOT / "outputs" / "test_toolchain_example_a_compile",
    )
    assert Path(result["compiled_program_yaml"]).exists()
    assert Path(result["ir_path"]).exists()
    assert Path(result["schedule_path"]).exists()
