from __future__ import annotations

from copy import deepcopy

from fsc.fluxtronics.models import FieldConfig, FluxEvent, FluxProgram, RenderConfig
from fsc.fluxtronics.arithmetic_signals import MAX_ARITHMETIC_VALUE

from .models import ArithmeticExpression, CompiledArithmeticProgram


GRID_WIDTH = 176
GRID_HEIGHT = 96
ACCUMULATOR_Y = 70
SLOT_X0 = 18
SLOT_PITCH = 11
SLOT_COUNT = MAX_ARITHMETIC_VALUE


def compile_expression(
    expression: ArithmeticExpression,
    save_visuals: bool = True,
    *,
    lane_y: float = ACCUMULATOR_Y,
    start_offset: int = 0,
    program_id_prefix: str = "CALC",
) -> CompiledArithmeticProgram:
    if expression.operator not in {"+", "-"}:
        raise NotImplementedError("Flux calculator runtime primitives currently support only addition and subtraction.")
    if max(expression.operand_left, expression.operand_right) > SLOT_COUNT:
        raise NotImplementedError(f"Flux calculator runtime primitives currently support literals up to {SLOT_COUNT}.")
    if expression.operator == "+" and expression.operand_left + expression.operand_right > SLOT_COUNT:
        raise NotImplementedError(f"Flux calculator runtime primitives currently support addition results up to {SLOT_COUNT}.")
    if expression.operator == "-" and expression.operand_left < expression.operand_right:
        raise NotImplementedError("Flux calculator runtime primitives currently support non-negative subtraction only.")
    payload = build_program_payload(
        expression,
        save_visuals=save_visuals,
        lane_y=lane_y,
        start_offset=start_offset,
        program_id_prefix=program_id_prefix,
    )
    fid_id = "F_ADD" if expression.operator == "+" else "F_SUB"
    return CompiledArithmeticProgram(
        expression=expression,
        fid_id=fid_id,
        runes=expression.tokens,
        program_payload=payload,
    )


def program_from_payload(payload: dict) -> FluxProgram:
    field = FieldConfig(
        width=int(payload["grid"]["width"]),
        height=int(payload["grid"]["height"]),
        frames=int(payload["field"]["frames"]),
        dt=float(payload["field"]["dt"]),
        alpha=float(payload["field"]["alpha"]),
        beta=float(payload["field"]["beta"]),
        gamma=float(payload["field"]["gamma"]),
        eta=float(payload["field"]["eta"]),
        nonlinearity=str(payload["field"]["nonlinearity"]),
        laplacian=str(payload["field"]["laplacian"]),
        boundary=str(payload["field"]["boundary"]),
        state_clip=payload["field"].get("state_clip"),
        metrics_active_threshold=float(payload["field"].get("metrics_active_threshold", 0.1)),
    )
    render = RenderConfig(
        colormap=str(payload["render"]["colormap"]),
        normalize_mode=str(payload["render"]["normalize_mode"]),
        fps=int(payload["render"]["fps"]),
        save_frames=bool(payload["render"]["save_frames"]),
        save_gif=bool(payload["render"]["save_gif"]),
        save_mp4=bool(payload["render"].get("save_mp4", False)),
        auto_scale=bool(payload["render"].get("auto_scale", False)),
        vmin=payload["render"].get("vmin"),
        vmax=payload["render"].get("vmax"),
        percentile_low=float(payload["render"].get("percentile_low", 2.0)),
        percentile_high=float(payload["render"].get("percentile_high", 98.0)),
        contrast_gain=float(payload["render"].get("contrast_gain", 1.0)),
        visual_gamma=float(payload["render"].get("visual_gamma", 1.0)),
    )
    events = [
        FluxEvent(
            entity_id=item["entity_id"],
            entity_type=item.get("entity_type", "rune"),
            start_time=int(item["start_time"]),
            duration=int(item.get("duration", item.get("params", {}).get("duration", 1))),
            x0=item.get("x0", item.get("params", {}).get("x0")),
            y0=item.get("y0", item.get("params", {}).get("y0")),
            amplitude=float(item.get("amplitude", item.get("params", {}).get("amplitude", 1.0))),
            sigma=float(item.get("sigma", item.get("params", {}).get("sigma", 4.0))),
            params=deepcopy(item.get("params", {})),
        )
        for item in payload["events"]
    ]
    return FluxProgram(metadata=deepcopy(payload["metadata"]), field=field, render=render, events=events)


def build_program_payload(
    expression: ArithmeticExpression,
    save_visuals: bool = True,
    *,
    lane_y: float = ACCUMULATOR_Y,
    start_offset: int = 0,
    program_id_prefix: str = "CALC",
) -> dict:
    operand_left = expression.operand_left
    operand_right = expression.operand_right
    operator = expression.operator
    operator_entity = "R_OP_ADD" if operator == "+" else "R_OP_SUB"
    right_slot_offset = operand_left if operator == "+" else max(operand_left - operand_right, 0)
    right_amplitude = 0.42 if operator == "+" else -0.42
    operator_amplitude = 0.08 if operator == "+" else -0.11
    encoding = "unary_slot_concatenation" if operator == "+" else "unary_slot_cancellation"
    application = "flux_calculator_v0_2"
    fid_id = "F_ADD" if operator == "+" else "F_SUB"
    return {
        "metadata": {
            "program_id": f"{program_id_prefix}_{expression.expression_id.upper()}",
            "description": f"Flux arithmetic program for {expression.raw_expression}",
            "application": application,
            "fid_id": fid_id,
            "expression": expression.raw_expression,
            "encoding": encoding,
            "operator": expression.operator,
            "operand_left": operand_left,
            "operand_right": operand_right,
            "lane_y": lane_y,
        },
        "grid": {"width": GRID_WIDTH, "height": GRID_HEIGHT},
        "field": {
            "frames": 72,
            "dt": 1.0,
            "alpha": 0.97,
            "beta": 0.012,
            "gamma": 0.0,
            "eta": 1.0,
            "nonlinearity": "identity",
            "laplacian": "von_neumann",
            "boundary": "clamp",
            "state_clip": 6.0,
            "metrics_active_threshold": 0.1,
        },
        "events": [
            {
                "entity_id": f"R_NUM_{operand_left}",
                "entity_type": "rune",
                "start_time": 8 + start_offset,
                "params": {
                    "value": operand_left,
                    "slot_offset": 0,
                    "slot_x0": SLOT_X0,
                    "slot_pitch": SLOT_PITCH,
                    "lane_y": lane_y,
                    "amplitude": 0.42,
                    "sigma": 2.1,
                    "duration": 6,
                    "neutral_amplitude": 0.025,
                    "role": "operand_left",
                    "x0": SLOT_X0,
                    "y0": lane_y,
                },
            },
            {
                "entity_id": operator_entity,
                "entity_type": "rune",
                "start_time": 22 + start_offset,
                "params": {
                    "slot_count": SLOT_COUNT,
                    "slot_x0": SLOT_X0,
                    "slot_pitch": SLOT_PITCH,
                    "lane_y": lane_y,
                    "bridge_y": lane_y - 20,
                    "amplitude": operator_amplitude,
                    "sigma": 4.5,
                    "duration": 8,
                    "role": "operator",
                    "x0": SLOT_X0 + (SLOT_COUNT * SLOT_PITCH) / 2.0,
                    "y0": lane_y - 10,
                },
            },
            {
                "entity_id": f"R_NUM_{operand_right}",
                "entity_type": "rune",
                "start_time": 34 + start_offset,
                "params": {
                    "value": operand_right,
                    "slot_offset": right_slot_offset,
                    "slot_x0": SLOT_X0,
                    "slot_pitch": SLOT_PITCH,
                    "lane_y": lane_y,
                    "amplitude": right_amplitude,
                    "sigma": 2.1,
                    "duration": 6,
                    "neutral_amplitude": 0.025,
                    "role": "operand_right",
                    "x0": SLOT_X0,
                    "y0": lane_y,
                },
            },
            {
                "entity_id": "R_EVAL",
                "entity_type": "rune",
                "start_time": 48 + start_offset,
                "params": {
                    "slot_count": SLOT_COUNT,
                    "slot_x0": SLOT_X0,
                    "slot_pitch": SLOT_PITCH,
                    "lane_y": lane_y,
                    "amplitude": 0.12,
                    "sigma": 5.5,
                    "duration": 18,
                    "role": "evaluate",
                    "x0": SLOT_X0 + (SLOT_COUNT * SLOT_PITCH) / 2.0,
                    "y0": lane_y,
                },
            },
        ],
        "render": {
            "colormap": "magma",
            "normalize_mode": "global",
            "fps": 16,
            "save_frames": save_visuals,
            "save_gif": save_visuals,
            "save_mp4": False,
            "auto_scale": False,
            "vmin": 0.0,
            "vmax": 2.5,
            "contrast_gain": 1.0,
            "visual_gamma": 1.0,
        },
    }
