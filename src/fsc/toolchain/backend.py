from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fsc.utils.serialization import dump_json, dump_yaml, utc_now

from .blocks import FluxtronicBlockSpec
from .frontend import FSCSourceProgramAST
from .ir import FSCProgramIR, FSCScheduleIR


def compile_ir_to_backend_bundle(
    project_root: str | Path,
    source_program: FSCSourceProgramAST,
    program_ir: FSCProgramIR,
    schedule: FSCScheduleIR,
    block_library: dict[str, FluxtronicBlockSpec],
    output_dir: str | Path | None = None,
    dictionary_path: str | Path = "outputs/result_dictionary.json",
) -> dict[str, Any]:
    project_root = Path(project_root)
    bundle_dir = _resolve_bundle_dir(project_root, program_ir.program_id, output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    source_path = bundle_dir / "source_program.fsc"
    source_path.write_text(source_program.source_text.strip() + "\n", encoding="utf-8")

    ir_path = bundle_dir / "ir_dump.json"
    schedule_path = bundle_dir / "schedule_dump.json"
    block_library_path = bundle_dir / "block_library_dump.json"
    compiled_program_yaml = bundle_dir / "compiled_program.yaml"
    compiled_program_json = bundle_dir / "compiled_program.json"
    compiled_steps_dir = bundle_dir / "compiled_steps"
    compiled_steps_dir.mkdir(exist_ok=True)

    manifest = _build_manifest(program_ir, schedule, block_library, dictionary_path)
    dump_json(ir_path, asdict(program_ir))
    dump_json(schedule_path, asdict(schedule))
    dump_json(block_library_path, {name: asdict(spec) for name, spec in block_library.items()})
    dump_yaml(compiled_program_yaml, manifest)
    dump_json(compiled_program_json, manifest)

    return {
        "bundle_dir": str(bundle_dir),
        "source_path": str(source_path),
        "ir_path": str(ir_path),
        "schedule_path": str(schedule_path),
        "block_library_path": str(block_library_path),
        "compiled_program_yaml": str(compiled_program_yaml),
        "compiled_program_json": str(compiled_program_json),
        "compiled_steps_dir": str(compiled_steps_dir),
        "manifest": manifest,
    }


def _build_manifest(
    program_ir: FSCProgramIR,
    schedule: FSCScheduleIR,
    block_library: dict[str, FluxtronicBlockSpec],
    dictionary_path: str | Path,
) -> dict[str, Any]:
    operations = {operation.op_id: operation for module in program_ir.modules for operation in module.operations}
    values = {value.value_id: value for value in program_ir.values}
    reads_by_source: dict[str | None, list[Any]] = {}
    for read in schedule.planned_reads:
        reads_by_source.setdefault(read.source_operation_id, []).append(read)

    steps: list[dict[str, Any]] = []
    for event in schedule.planned_events:
        operation = operations[event.operation_id]
        block = block_library[event.block_name]
        input_bindings = []
        for position, value_id in enumerate(operation.inputs):
            value = values[value_id]
            input_bindings.append(
                {
                    "slot": block.inputs[position] if position < len(block.inputs) else f"arg_{position}",
                    "value_id": value.value_id,
                    "kind": value.kind,
                    "literal": value.literal,
                    "source_symbol": value.source_symbol,
                    "source_operation_id": value.source_operation_id,
                }
            )
        steps.append(
            {
                "step_id": event.step_id,
                "operation_id": operation.op_id,
                "target_name": operation.target_name,
                "board_id": event.board_id,
                "block_name": event.block_name,
                "implemented": block.implemented,
                "logical_window": {
                    "start": event.logical_start,
                    "end": event.logical_end,
                    "read_at": event.read_at,
                    "recovery_until": event.recovery_until,
                },
                "dependencies": list(operation.dependencies),
                "input_bindings": input_bindings,
                "output": {
                    "value_id": operation.output,
                    "target_name": operation.target_name,
                },
                "flux_mapping": {
                    "required_runes": list(event.required_runes),
                    "required_fids": list(event.required_fids),
                    "template": _build_flux_template(operation.op_name, input_bindings),
                    "read_mode": block.read_conditions.get("mode", "translate_final_state"),
                },
                "planned_reads": [
                    {
                        "read_id": read.read_id,
                        "target_name": read.target_name,
                        "logical_time": read.logical_time,
                        "read_mode": read.read_mode,
                    }
                    for read in reads_by_source.get(operation.op_id, [])
                ],
            }
        )

    return {
        "metadata": {
            "program_id": program_ir.program_id,
            "backend": "flux_simulator_toolchain_v0_1",
            "dictionary_path": str(dictionary_path),
            "generated_at": utc_now().isoformat(),
        },
        "targets": [asdict(target) for target in program_ir.targets],
        "steps": steps,
        "emits": [asdict(read) for read in schedule.planned_reads],
        "runtime_contract": {
            "execution_mode": "sequential_flux_jobs",
            "readout": "translate_final_state",
            "final_output_source": schedule.planned_reads[-1].target_name if schedule.planned_reads else None,
        },
    }


def _build_flux_template(op_name: str, input_bindings: list[dict[str, Any]]) -> dict[str, Any]:
    if op_name == "add":
        return {
            "fid_id": "F_ADD",
            "rune_sequence": [
                _binding_to_rune(input_bindings[0]),
                "R_OP_ADD",
                _binding_to_rune(input_bindings[1]),
                "R_EVAL",
            ],
            "encoding": "unary_slot_concatenation",
        }
    if op_name == "sub":
        return {
            "fid_id": "F_SUB",
            "rune_sequence": [
                _binding_to_rune(input_bindings[0]),
                "R_OP_SUB",
                _binding_to_rune(input_bindings[1]),
                "R_EVAL",
            ],
            "encoding": "reserved",
        }
    return {"fid_id": f"F_{op_name.upper()}", "rune_sequence": []}


def _binding_to_rune(binding: dict[str, Any]) -> str:
    if binding["kind"] == "const":
        return f"R_NUM_{binding['literal']}"
    return f"REF::{binding['source_symbol']}"


def _resolve_bundle_dir(project_root: Path, program_id: str, output_dir: str | Path | None) -> Path:
    if output_dir is not None:
        path = Path(output_dir)
        return path if path.is_absolute() else project_root / path
    timestamp = utc_now().strftime("%Y%m%d_%H%M%S_%f")
    safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", program_id.strip().lower()).strip("_") or "fsc_program"
    return project_root / "outputs" / "toolchain_runs" / f"{timestamp}_{safe_name}"
