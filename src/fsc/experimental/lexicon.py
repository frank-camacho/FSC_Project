from __future__ import annotations

from .models import FidProfile, RuneProfile


def build_rune_library() -> dict[str, RuneProfile]:
    return {
        "R_IMP": RuneProfile(
            rune_id="R_IMP",
            classical_label="impulse_core",
            canonical_matrix=[
                [0, 0, 1, 0, 0],
                [0, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
                [0, 1, 1, 1, 0],
                [0, 0, 1, 0, 0],
            ],
            classical_vector=[0.82, 0.92, 0.35, 0.18],
            aliases=("impulse", "tap", "hit", "burst"),
            frequency_ratio=1.0,
            default_amplitude=1.0,
        ),
        "R_SUS": RuneProfile(
            rune_id="R_SUS",
            classical_label="sustain_plateau",
            canonical_matrix=[
                [0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0],
            ],
            classical_vector=[0.74, 0.2, 0.94, 0.08],
            aliases=("sustain", "hold", "steady", "plateau"),
            frequency_ratio=1.5,
            default_amplitude=0.85,
        ),
        "R_ASC": RuneProfile(
            rune_id="R_ASC",
            classical_label="ascending_diagonal",
            canonical_matrix=[
                [0, 0, 0, 0, 1],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0],
                [1, 0, 0, 0, 0],
            ],
            classical_vector=[0.45, 0.82, 0.16, 0.94],
            aliases=("ascend", "rise", "up", "ramp"),
            frequency_ratio=2.0,
            default_amplitude=0.88,
        ),
        "R_OSC": RuneProfile(
            rune_id="R_OSC",
            classical_label="oscillatory_checker",
            canonical_matrix=[
                [1, 0, 1, 0, 1],
                [0, 1, 0, 1, 0],
                [1, 0, 1, 0, 1],
                [0, 1, 0, 1, 0],
                [1, 0, 1, 0, 1],
            ],
            classical_vector=[0.58, 0.56, 0.52, 0.62],
            aliases=("oscillate", "wave", "swing", "cycle"),
            frequency_ratio=2.75,
            default_amplitude=0.8,
        ),
        "R_DBL": RuneProfile(
            rune_id="R_DBL",
            classical_label="double_pulse",
            canonical_matrix=[
                [1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1],
                [0, 0, 0, 0, 0],
                [1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1],
            ],
            classical_vector=[0.64, 0.72, 0.44, 0.48],
            aliases=("double", "pair", "repeat", "two"),
            frequency_ratio=3.5,
            default_amplitude=0.92,
        ),
    }


def build_fid_library() -> dict[str, FidProfile]:
    return {
        "F_TRANSLATE_MIRROR": FidProfile(
            fid_id="F_TRANSLATE_MIRROR",
            description="Empuja la semilla hacia su reflejo horizontal para traducir la geometria al attractor espejo.",
            transform_mode="mirror_x",
            field_overrides={"alpha": 0.88, "beta": 0.16, "gamma": 0.1, "eta": 1.35},
            target_gain=0.95,
            target_decay=0.975,
            event_gain=0.85,
        ),
        "F_TOKEN_RESONANCE": FidProfile(
            fid_id="F_TOKEN_RESONANCE",
            description="Amplifica la firma de runas derivada de tokens hasta estabilizar una clase de salida.",
            transform_mode="identity",
            field_overrides={"alpha": 0.9, "beta": 0.13, "gamma": 0.14, "eta": 1.3},
            target_gain=0.72,
            target_decay=0.97,
            event_gain=1.0,
            drift_x=1,
            transform_blend=0.08,
        ),
        "F_COMPRESS_STABLE": FidProfile(
            fid_id="F_COMPRESS_STABLE",
            description="Contrae la semilla hacia un attractor compacto y mas estable para compresion FSC.",
            transform_mode="compact_center",
            field_overrides={"alpha": 0.92, "beta": 0.2, "gamma": 0.08, "eta": 1.15},
            target_gain=0.82,
            target_decay=0.985,
            event_gain=0.7,
        ),
        "F_BRIDGE_CLASSICAL": FidProfile(
            fid_id="F_BRIDGE_CLASSICAL",
            description="Mantiene una dinamica neutra para tender un puente interpretable entre runas y representaciones clasicas.",
            transform_mode="identity",
            field_overrides={"alpha": 0.9, "beta": 0.12, "gamma": 0.1, "eta": 1.2},
            target_gain=0.68,
            target_decay=0.97,
            event_gain=0.92,
        ),
    }
