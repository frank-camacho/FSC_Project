from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ArithmeticExpression:
    raw_expression: str
    operand_left: int
    operator: str
    operand_right: int

    @property
    def expression_id(self) -> str:
        operator_map = {
            "+": "plus",
            "-": "minus",
            "*": "times",
            "/": "div",
        }
        operator_name = operator_map.get(self.operator, "op")
        return f"{self.operand_left}_{operator_name}_{self.operand_right}"

    @property
    def tokens(self) -> list[str]:
        operator_map = {
            "+": "ADD",
            "-": "SUB",
            "*": "MUL",
            "/": "DIV",
        }
        return [f"R_NUM_{self.operand_left}", f"R_OP_{operator_map[self.operator]}", f"R_NUM_{self.operand_right}", "R_EVAL"]


@dataclass(slots=True)
class CompiledArithmeticProgram:
    expression: ArithmeticExpression
    fid_id: str
    runes: list[str]
    program_payload: dict[str, Any]


@dataclass(slots=True)
class ResultPrototype:
    result_id: str
    value: int
    prototype_shape: list[int]
    prototype_state: list[float]
    metric_centroid: dict[str, float]
    tolerances: dict[str, float]
    example_run_ids: list[str] = field(default_factory=list)
    source_expressions: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ResultTranslation:
    predicted_value: int
    result_id: str
    confidence: float
    detected_output_state: str
    distances: dict[str, float]
    probabilities: dict[str, float]
