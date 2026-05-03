from __future__ import annotations

from dataclasses import dataclass

from .blocks import FluxtronicBlockSpec, build_default_block_library
from .ir import FSCEventPlanIR, FSCPlannedReadIR, FSCProgramIR, FSCScheduleIR


@dataclass(slots=True)
class SchedulerConfig:
    default_emit_duration: int = 48
    default_stabilization_gap: int = 12
    default_recovery_gap: int = 6
    read_latency: int = 0
    initial_time: int = 0


def build_execution_schedule(
    program_ir: FSCProgramIR,
    block_library: dict[str, FluxtronicBlockSpec] | None = None,
    config: SchedulerConfig | None = None,
) -> FSCScheduleIR:
    library = block_library or build_default_block_library()
    schedule_config = config or SchedulerConfig()
    planned_events: list[FSCEventPlanIR] = []
    planned_reads: list[FSCPlannedReadIR] = []
    current_time = schedule_config.initial_time
    event_by_operation: dict[str, FSCEventPlanIR] = {}
    value_operation_index = {value.value_id: value.source_operation_id for value in program_ir.values}

    for module in program_ir.modules:
        for operation in module.operations:
            block = _require_block(library, operation.block_name)
            emit_duration = int(block.temporal_template.get("emit_duration", schedule_config.default_emit_duration))
            stabilization_gap = int(block.temporal_template.get("stabilization_gap", schedule_config.default_stabilization_gap))
            recovery_gap = int(block.temporal_template.get("recovery_gap", schedule_config.default_recovery_gap))
            logical_start = current_time
            logical_end = logical_start + emit_duration
            read_at = logical_end + stabilization_gap + schedule_config.read_latency
            recovery_until = read_at + recovery_gap
            event = FSCEventPlanIR(
                step_id=f"step_{len(planned_events) + 1:03d}_{operation.target_name}",
                operation_id=operation.op_id,
                block_name=operation.block_name,
                board_id=operation.board_id,
                logical_start=logical_start,
                logical_end=logical_end,
                read_at=read_at,
                recovery_until=recovery_until,
                required_runes=list(block.required_runes),
                required_fids=list(block.required_fids),
                metadata={
                    "dependencies": list(operation.dependencies),
                    "line_number": operation.metadata.get("line_number"),
                    "recovery_gap": recovery_gap,
                },
            )
            planned_events.append(event)
            event_by_operation[operation.op_id] = event
            current_time = recovery_until

        for read in module.reads:
            source_operation_id = value_operation_index.get(read.source_value)
            logical_time = current_time
            if source_operation_id and source_operation_id in event_by_operation:
                logical_time = event_by_operation[source_operation_id].read_at
            planned_reads.append(
                FSCPlannedReadIR(
                    read_id=read.read_id,
                    source_value=read.source_value,
                    target_name=read.target_name,
                    source_operation_id=source_operation_id,
                    board_id=read.board_id,
                    logical_time=logical_time,
                    read_mode=read.read_mode,
                    metadata={"line_number": read.metadata.get("line_number")},
                )
            )

    return FSCScheduleIR(
        program_id=program_ir.program_id,
        planned_events=planned_events,
        planned_reads=planned_reads,
        metadata={
            "scheduler": "sequential_dependency_scheduler",
            "total_logical_time": max((event.recovery_until for event in planned_events), default=0),
            "board_count": len(program_ir.targets),
        },
    )


def _require_block(library: dict[str, FluxtronicBlockSpec], block_name: str) -> FluxtronicBlockSpec:
    if block_name not in library:
        raise KeyError(f"Block '{block_name}' is not registered in the library.")
    return library[block_name]
