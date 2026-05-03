from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .frontend import FSCAssignmentAST, FSCEmitAST, FSCSourceProgramAST


@dataclass(slots=True)
class FSCBoardTargetIR:
    board_id: str
    backend_kind: str
    capabilities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FSCValueIR:
    value_id: str
    kind: str
    data_type: str = "int"
    literal: int | None = None
    source_symbol: str | None = None
    source_operation_id: str | None = None
    board_id: str = "board_0"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FSCOperationIR:
    op_id: str
    target_name: str
    op_name: str
    block_name: str
    inputs: list[str]
    output: str
    dependencies: list[str] = field(default_factory=list)
    board_id: str = "board_0"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FSCReadIR:
    read_id: str
    source_value: str
    target_name: str
    read_mode: str = "translate_final_state"
    board_id: str = "board_0"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FSCModuleIR:
    module_id: str
    name: str
    operations: list[FSCOperationIR] = field(default_factory=list)
    reads: list[FSCReadIR] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FSCProgramIR:
    program_id: str
    source_text: str
    modules: list[FSCModuleIR]
    values: list[FSCValueIR]
    targets: list[FSCBoardTargetIR]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FSCEventPlanIR:
    step_id: str
    operation_id: str
    block_name: str
    board_id: str
    logical_start: int
    logical_end: int
    read_at: int
    recovery_until: int
    required_runes: list[str] = field(default_factory=list)
    required_fids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FSCPlannedReadIR:
    read_id: str
    source_value: str
    target_name: str
    source_operation_id: str | None
    board_id: str
    logical_time: int
    read_mode: str = "translate_final_state"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FSCScheduleIR:
    program_id: str
    planned_events: list[FSCEventPlanIR]
    planned_reads: list[FSCPlannedReadIR]
    metadata: dict[str, Any] = field(default_factory=dict)


def lower_frontend_to_ir(program: FSCSourceProgramAST, target_board_id: str = "board_0") -> FSCProgramIR:
    target = FSCBoardTargetIR(
        board_id=target_board_id,
        backend_kind="flux_simulator_2d",
        capabilities=["CONST", "ADD", "EVAL", "RESULT_READ"],
        metadata={"simulator": "FluxEngine"},
    )
    values: list[FSCValueIR] = []
    modules = [FSCModuleIR(module_id="module_main", name="main")]
    value_ids_by_symbol: dict[str, str] = {}
    value_index: dict[str, FSCValueIR] = {}
    const_cache: dict[int, str] = {}
    operations = modules[0].operations
    reads = modules[0].reads

    def ensure_const_value(literal: int) -> str:
        if literal in const_cache:
            return const_cache[literal]
        value_id = f"const_{literal}"
        value = FSCValueIR(
            value_id=value_id,
            kind="const",
            literal=literal,
            source_symbol=str(literal),
            board_id=target_board_id,
        )
        values.append(value)
        value_index[value_id] = value
        const_cache[literal] = value_id
        return value_id

    for statement in program.statements:
        if isinstance(statement, FSCAssignmentAST):
            input_ids: list[str] = []
            dependencies: list[str] = []
            for argument in statement.args:
                if argument.kind == "const":
                    input_ids.append(ensure_const_value(int(argument.value)))
                    continue
                symbol = str(argument.value)
                if symbol not in value_ids_by_symbol:
                    raise ValueError(f"Undefined identifier '{symbol}' at line {statement.line_number}.")
                value_id = value_ids_by_symbol[symbol]
                input_ids.append(value_id)
                source_value = value_index[value_id]
                if source_value.source_operation_id:
                    dependencies.append(source_value.source_operation_id)

            op_id = f"op_{len(operations) + 1:03d}_{statement.target}"
            output_id = f"value_{statement.target}"
            operations.append(
                FSCOperationIR(
                    op_id=op_id,
                    target_name=statement.target,
                    op_name=statement.op_name,
                    block_name=statement.op_name.upper(),
                    inputs=input_ids,
                    output=output_id,
                    dependencies=sorted(set(dependencies)),
                    board_id=target_board_id,
                    metadata={"line_number": statement.line_number},
                )
            )
            output_value = FSCValueIR(
                value_id=output_id,
                kind="op_result",
                source_symbol=statement.target,
                source_operation_id=op_id,
                board_id=target_board_id,
                metadata={"line_number": statement.line_number},
            )
            values.append(output_value)
            value_index[output_id] = output_value
            value_ids_by_symbol[statement.target] = output_id
            continue

        if statement.value_name not in value_ids_by_symbol:
            raise ValueError(f"Cannot emit undefined value '{statement.value_name}'.")
        source_value = value_index[value_ids_by_symbol[statement.value_name]]
        reads.append(
            FSCReadIR(
                read_id=f"read_{len(reads) + 1:03d}_{statement.value_name}",
                source_value=source_value.value_id,
                target_name=statement.value_name,
                board_id=target_board_id,
                metadata={"line_number": statement.line_number},
            )
        )

    return FSCProgramIR(
        program_id=program.program_id,
        source_text=program.source_text,
        modules=modules,
        values=values,
        targets=[target],
        metadata={
            "frontend": "fsc_minimal_dsl",
            "statement_count": len(program.statements),
            "operation_count": len(operations),
            "read_count": len(reads),
        },
    )
