from __future__ import annotations

import re

from .models import ArithmeticExpression


MAX_LITERAL_VALUE = 12
EXPRESSION_PATTERN = re.compile(r"^\s*(\d{1,2})\s*([+\-*/])\s*(\d{1,2})\s*$")


def parse_expression(expression: str) -> ArithmeticExpression:
    match = EXPRESSION_PATTERN.match(expression)
    if not match:
        raise ValueError("Expression must be of the form a+b, a-b, a*b or a/b with operands in the range 0..12.")
    left, operator, right = match.groups()
    left_value = int(left)
    right_value = int(right)
    if left_value > MAX_LITERAL_VALUE or right_value > MAX_LITERAL_VALUE:
        raise ValueError("Operands must stay in the range 0..12.")
    return ArithmeticExpression(
        raw_expression=f"{left_value}{operator}{right_value}",
        operand_left=left_value,
        operator=operator,
        operand_right=right_value,
    )


def evaluate_expression_for_validation(expression: ArithmeticExpression) -> int:
    if expression.operator == "+":
        return expression.operand_left + expression.operand_right
    if expression.operator == "-":
        return expression.operand_left - expression.operand_right
    if expression.operator == "*":
        return expression.operand_left * expression.operand_right
    if expression.operator == "/":
        if expression.operand_right == 0:
            raise ValueError("Division by zero is not supported.")
        if expression.operand_left % expression.operand_right != 0:
            raise ValueError("Division currently requires an exact integer quotient.")
        return expression.operand_left // expression.operand_right
    raise ValueError(f"Unsupported operator: {expression.operator}")
