from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


IDENTIFIER_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
ASSIGNMENT_RE = re.compile(rf"^\s*({IDENTIFIER_PATTERN})\s*=\s*({IDENTIFIER_PATTERN})\((.*)\)\s*$")
EMIT_RE = re.compile(rf"^\s*emit\s+({IDENTIFIER_PATTERN})\s*$")


@dataclass(slots=True)
class FSCArgumentAST:
    kind: str
    value: str | int


@dataclass(slots=True)
class FSCAssignmentAST:
    target: str
    op_name: str
    args: list[FSCArgumentAST]
    line_number: int


@dataclass(slots=True)
class FSCEmitAST:
    value_name: str
    line_number: int


@dataclass(slots=True)
class FSCSourceProgramAST:
    program_id: str
    source_text: str
    statements: list[FSCAssignmentAST | FSCEmitAST] = field(default_factory=list)


def parse_source_program(source_text: str, program_id: str = "fsc_program") -> FSCSourceProgramAST:
    statements: list[FSCAssignmentAST | FSCEmitAST] = []
    for line_number, raw_line in enumerate(source_text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        emit_match = EMIT_RE.match(line)
        if emit_match:
            statements.append(FSCEmitAST(value_name=emit_match.group(1), line_number=line_number))
            continue
        assignment_match = ASSIGNMENT_RE.match(line)
        if not assignment_match:
            raise ValueError(f"Unsupported FSC statement at line {line_number}: {raw_line}")
        target, op_name, raw_args = assignment_match.groups()
        args = [_parse_argument(chunk.strip(), line_number) for chunk in raw_args.split(",") if chunk.strip()]
        if len(args) != 2:
            raise ValueError(f"Operation '{op_name}' at line {line_number} expects exactly 2 arguments.")
        statements.append(FSCAssignmentAST(target=target, op_name=op_name.lower(), args=args, line_number=line_number))
    return FSCSourceProgramAST(program_id=program_id, source_text=source_text, statements=statements)


def load_source_program(path: str | Path) -> FSCSourceProgramAST:
    path = Path(path)
    return parse_source_program(path.read_text(encoding="utf-8"), program_id=path.stem)


def evaluate_source_classically(program: FSCSourceProgramAST) -> dict[str, Any]:
    symbol_table: dict[str, int] = {}
    emissions: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    for statement in program.statements:
        if isinstance(statement, FSCEmitAST):
            if statement.value_name not in symbol_table:
                raise ValueError(f"Cannot emit undefined value '{statement.value_name}'.")
            emissions.append({"name": statement.value_name, "value": symbol_table[statement.value_name]})
            continue
        left = _resolve_argument_value(statement.args[0], symbol_table)
        right = _resolve_argument_value(statement.args[1], symbol_table)
        if statement.op_name == "add":
            value = left + right
        elif statement.op_name == "sub":
            value = left - right
        else:
            raise NotImplementedError(f"Unsupported FSC operation: {statement.op_name}")
        symbol_table[statement.target] = value
        trace.append(
            {
                "target": statement.target,
                "op_name": statement.op_name,
                "args": [left, right],
                "value": value,
                "line_number": statement.line_number,
            }
        )
    return {
        "symbol_table": symbol_table,
        "emissions": emissions,
        "trace": trace,
    }


def _parse_argument(token: str, line_number: int) -> FSCArgumentAST:
    if token.isdigit():
        return FSCArgumentAST(kind="const", value=int(token))
    if re.fullmatch(IDENTIFIER_PATTERN, token):
        return FSCArgumentAST(kind="ref", value=token)
    raise ValueError(f"Invalid argument '{token}' at line {line_number}.")


def _resolve_argument_value(argument: FSCArgumentAST, symbol_table: dict[str, int]) -> int:
    if argument.kind == "const":
        return int(argument.value)
    name = str(argument.value)
    if name not in symbol_table:
        raise ValueError(f"Undefined identifier '{name}'.")
    return symbol_table[name]
