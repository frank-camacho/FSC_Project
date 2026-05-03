from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from fsc.arithmetic.parser import parse_expression
from fsc.utils.serialization import dump_json, load_json, utc_now


CALIBRATION_EXPRESSIONS_BY_OPERATOR = {
    "add": [f"{left}+{right}" for left in range(7) for right in range(7) if left + right <= 12],
}
CALIBRATION_EXPRESSIONS = CALIBRATION_EXPRESSIONS_BY_OPERATOR["add"]
METRIC_KEYS = [
    "max_variance",
    "max_spatial_contrast",
    "max_active_regions",
    "mean_frame_delta",
    "time_to_dissipation",
    "time_to_stabilization",
]


def state_to_fingerprint(final_state: np.ndarray, pooled_size: int = 12) -> np.ndarray:
    if final_state.ndim != 2:
        raise ValueError("Expected a 2D field state.")
    height, width = final_state.shape
    block_h = max(height // pooled_size, 1)
    block_w = max(width // pooled_size, 1)
    trimmed = final_state[: pooled_size * block_h, : pooled_size * block_w]
    pooled = trimmed.reshape(pooled_size, block_h, pooled_size, block_w).mean(axis=(1, 3))
    return pooled.astype(np.float32).reshape(-1)


def summarize_metrics(summary: dict[str, Any]) -> dict[str, float | None]:
    payload: dict[str, float | None] = {}
    for key in METRIC_KEYS:
        value = summary.get(key)
        payload[key] = None if value is None else float(value)
    return payload


def build_dictionary_payload(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    groups_by_operator: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        groups[int(record["expected_result"])].append(record)
        groups_by_operator[str(record.get("operator", "add"))][int(record["expected_result"])].append(record)

    prototypes: list[dict[str, Any]] = []
    for value in sorted(groups.keys()):
        members = groups[value]
        prototypes.append(_build_value_prototype(value, members))

    operator_prototypes = {
        operator: [
            _build_value_prototype(value, members, operator=operator)
            for value, members in sorted(grouped.items(), key=lambda item: item[0])
        ]
        for operator, grouped in groups_by_operator.items()
    }

    return {
        "generated_at": utc_now().isoformat(),
        "application": "flux_calculator_v0_2",
        "calibration_expressions": CALIBRATION_EXPRESSIONS_BY_OPERATOR,
        "feature_space": {
            "type": "downsampled_final_state",
            "pooled_shape": [12, 12],
        },
        "metric_keys": METRIC_KEYS,
        "result_prototypes": prototypes,
        "operator_prototypes": operator_prototypes,
        "calibration_runs": [
            {
                "run_id": record["run_id"],
                "expression": record["expression"],
                "operator": record.get("operator", expression_operator(record["expression"])),
                "expected_result": record["expected_result"],
                "output_dir": record["output_dir"],
                "compiled_program_path": record["compiled_program_path"],
            }
            for record in records
        ],
    }


def build_calibration_expression_plan() -> dict[str, list[str]]:
    return CALIBRATION_EXPRESSIONS_BY_OPERATOR


def expression_operator(expression_text: str) -> str:
    parsed = parse_expression(expression_text)
    return {
        "+": "add",
        "-": "sub",
        "*": "mul",
        "/": "div",
    }[parsed.operator]


def _build_value_prototype(value: int, members: list[dict[str, Any]], operator: str | None = None) -> dict[str, Any]:
    states = np.asarray([member["fingerprint"] for member in members], dtype=float)
    prototype = np.mean(states, axis=0)
    state_distances = np.linalg.norm(states - prototype, axis=1)
    metric_payload = {}
    for key in METRIC_KEYS:
        values = [member["metric_centroid"].get(key) for member in members if member["metric_centroid"].get(key) is not None]
        metric_payload[key] = float(np.mean(values)) if values else None
    payload = {
        "result_id": f"R_RES_{value}",
        "value": value,
        "prototype_state": {
            "shape": [12, 12],
            "data": [float(item) for item in prototype],
        },
        "metric_centroid": metric_payload,
        "tolerances": {
            "state_distance_mean": float(np.mean(state_distances)) if len(state_distances) else 0.0,
            "state_distance_max": float(np.max(state_distances)) if len(state_distances) else 0.0,
        },
        "example_run_ids": [member["run_id"] for member in members],
        "source_expressions": sorted({member["expression"] for member in members}),
    }
    if operator is not None:
        payload["operator"] = operator
    return payload


def save_result_dictionary(path: str | Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    dump_json(path, payload)
    return path


def load_result_dictionary(path: str | Path) -> dict[str, Any]:
    return load_json(path)
