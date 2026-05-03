from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class FluxtronicBlockSpec:
    name: str
    inputs: list[str]
    outputs: list[str]
    required_runes: list[str] = field(default_factory=list)
    required_fids: list[str] = field(default_factory=list)
    temporal_template: dict[str, int] = field(default_factory=dict)
    read_conditions: dict[str, Any] = field(default_factory=dict)
    supported_targets: list[str] = field(default_factory=lambda: ["board_0"])
    implemented: bool = True
    description: str = ""


def build_default_block_library() -> dict[str, FluxtronicBlockSpec]:
    return {
        "CONST": FluxtronicBlockSpec(
            name="CONST",
            inputs=[],
            outputs=["value"],
            required_runes=["R_NUM_*"],
            temporal_template={"emit_duration": 0, "stabilization_gap": 0, "recovery_gap": 0},
            description="Literal constant value available to downstream operations.",
        ),
        "ADD": FluxtronicBlockSpec(
            name="ADD",
            inputs=["lhs", "rhs"],
            outputs=["sum"],
            required_runes=["R_OP_ADD", "R_EVAL"],
            required_fids=["F_ADD"],
            temporal_template={"emit_duration": 54, "stabilization_gap": 18, "recovery_gap": 8},
            read_conditions={"mode": "result_dictionary_nearest_neighbor"},
            description="Compile two scalar inputs to the unary-slot additive Fid.",
        ),
        "EVAL": FluxtronicBlockSpec(
            name="EVAL",
            inputs=["state"],
            outputs=["translated_output"],
            required_runes=["R_EVAL"],
            temporal_template={"emit_duration": 18, "stabilization_gap": 0, "recovery_gap": 0},
            read_conditions={"mode": "translate_final_state"},
            description="Trigger result readout from the field.",
        ),
        "RESULT_READ": FluxtronicBlockSpec(
            name="RESULT_READ",
            inputs=["state"],
            outputs=["scalar_output"],
            read_conditions={"mode": "translate_final_state", "artifact": "final_state.npy"},
            temporal_template={"emit_duration": 0, "stabilization_gap": 0, "recovery_gap": 0},
            description="Nearest-prototype read of a finalized fluxtronic state.",
        ),
        "SUB": FluxtronicBlockSpec(
            name="SUB",
            inputs=["lhs", "rhs"],
            outputs=["difference"],
            required_runes=["R_OP_SUB", "R_EVAL"],
            required_fids=["F_SUB"],
            temporal_template={"emit_duration": 54, "stabilization_gap": 18, "recovery_gap": 8},
            implemented=False,
            description="Reserved subtraction block.",
        ),
        "MUL": FluxtronicBlockSpec(
            name="MUL",
            inputs=["lhs", "rhs"],
            outputs=["product"],
            required_runes=["R_OP_MUL", "R_EVAL"],
            required_fids=["F_MUL"],
            temporal_template={"emit_duration": 72, "stabilization_gap": 24, "recovery_gap": 12},
            implemented=False,
            description="Reserved multiplication block.",
        ),
        "COMPARE": FluxtronicBlockSpec(
            name="COMPARE",
            inputs=["lhs", "rhs"],
            outputs=["ordering"],
            implemented=False,
            description="Reserved comparison block.",
        ),
        "MEMORY_CELL": FluxtronicBlockSpec(
            name="MEMORY_CELL",
            inputs=["value"],
            outputs=["stored_value"],
            implemented=False,
            description="Reserved persistent storage block.",
        ),
        "ROUTE": FluxtronicBlockSpec(
            name="ROUTE",
            inputs=["value"],
            outputs=["routed_value"],
            implemented=False,
            description="Reserved routing block across FSC boards.",
        ),
        "STABILIZE": FluxtronicBlockSpec(
            name="STABILIZE",
            inputs=["state"],
            outputs=["stabilized_state"],
            implemented=False,
            description="Reserved stabilization block.",
        ),
        "MODULATE": FluxtronicBlockSpec(
            name="MODULATE",
            inputs=["state", "carrier"],
            outputs=["modulated_state"],
            implemented=False,
            description="Reserved modulation block.",
        ),
    }
