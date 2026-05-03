from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

from fsc.config import load_config
from fsc.utils.serialization import dump_json, utc_now

from .audio import AudibleWaveSubsystem
from .compressor import FSCCompressor
from .interpreter import RuneInterpreter
from .lexicon import build_fid_library, build_rune_library
from .models import AudibleAudioConfig, ExperimentalFieldConfig, TranslatorConfidenceConfig
from .translator import DynamicTranslator, related_translation_examples, strip_internal_fields
from .visualization import save_matrix_panel, save_state_heatmap


def build_experimental_stack(
    project_root: str | Path,
    config_path: str | Path = "config.yaml",
    *,
    output_device: str | int | None = None,
    input_device: str | int | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    config = load_config(project_root / config_path if not Path(config_path).is_absolute() else config_path)
    experimental_cfg = config.get("experimental", {})
    field_config = config_dataclass_from_section(ExperimentalFieldConfig, experimental_cfg.get("field", {}))
    audio_config = config_dataclass_from_section(AudibleAudioConfig, experimental_cfg.get("audio", {}))
    confidence_config = config_dataclass_from_section(TranslatorConfidenceConfig, experimental_cfg.get("translator", {}))
    if output_device is not None:
        audio_config.output_device = output_device
    if input_device is not None:
        audio_config.input_device = input_device

    rune_library = build_rune_library()
    fid_library = build_fid_library()
    return {
        "config": config,
        "field_config": field_config,
        "audio_config": audio_config,
        "confidence_config": confidence_config,
        "rune_library": rune_library,
        "fid_library": fid_library,
        "translator": DynamicTranslator(field_config, rune_library, fid_library, confidence_config=confidence_config),
        "compressor": FSCCompressor(field_config, rune_library, fid_library),
        "interpreter": RuneInterpreter(field_config, rune_library, fid_library),
        "audio": AudibleWaveSubsystem(audio_config, rune_library),
    }


def run_dynamic_unification_suite(
    project_root: str | Path,
    output_dir: str | Path = "outputs/dynamic_unification",
    config_path: str | Path = "config.yaml",
    play_audio: bool = False,
    monitor_microphone: bool = False,
    output_device: str | int | None = None,
    input_device: str | int | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.mkdir(parents=True, exist_ok=True)

    stack = build_experimental_stack(
        project_root,
        config_path,
        output_device=output_device,
        input_device=input_device,
    )
    field_config = stack["field_config"]
    audio_config = stack["audio_config"]
    audio_config.monitor_microphone = monitor_microphone or audio_config.monitor_microphone

    translator = stack["translator"]
    compressor = stack["compressor"]
    interpreter = stack["interpreter"]
    audio = stack["audio"]

    shared_source_pattern = [
        [0, 0, 0, 0, 1],
        [0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0],
    ]

    translator_primary = translator.translate(
        shared_source_pattern,
        input_type="binary_matrix",
        fid_id="F_TRANSLATE_MIRROR",
        output_mode="matrix",
    )
    save_matrix_panel(
        output_path / "translator_patterns.png",
        [
            shared_source_pattern,
            translator_primary["translated_output"]["matrix"],
            translator_primary["fingerprint"]["binary_map"],
        ],
        ["Input Pattern", "Translated Pattern", "Attractor Fingerprint"],
    )
    save_state_heatmap(output_path / "translator_final_state.png", translator_primary["_execution"].final_state, "Translator Final State")

    translated_matrix = translator_primary["translated_output"]["matrix"]
    compressor_result = compressor.compress(translated_matrix, input_type="binary_matrix", fid_id="F_COMPRESS_STABLE")
    save_matrix_panel(
        output_path / "compressor_reconstruction.png",
        [
            translated_matrix,
            compressor_result["strategies"]["attractor_fingerprint"]["reconstructed_output"],
            compressor_result["strategies"]["prototype_rune"]["reconstructed_output"],
        ],
        ["Translated Input", "Attractor Reconstruction", "Prototype Reconstruction"],
    )

    interpreter_roundtrip = interpreter.roundtrip(translated_matrix, input_type="binary_matrix", fid_id="F_BRIDGE_CLASSICAL")
    token_bridge = interpreter.classical_to_fsc(["oscillate", "hold"], input_type="token_sequence", fid_id="F_BRIDGE_CLASSICAL")
    rune_bridge = interpreter.rune_to_classical_bridge(translator_primary["output_rune_id"], fid_id="F_BRIDGE_CLASSICAL")
    save_matrix_panel(
        output_path / "interpreter_roundtrip.png",
        [
            translated_matrix,
            interpreter_roundtrip["fsc_to_classical"]["matrix"],
        ],
        ["Classical Input", "Roundtrip Decoding"],
    )

    audio_runes = interpreter_roundtrip["classical_to_fsc"]["rune_sequence"] or translator_primary["encoded_runes"]
    audio_result = audio.emit_rune_sequence(
        audio_runes,
        output_path,
        pattern_label="dynamic_unification_shared_stack",
        play_audio=play_audio,
        monitor_microphone=monitor_microphone,
    )

    translator_results = {
        "shared_source_pattern": shared_source_pattern,
        "primary_experiment": strip_internal_fields(translator_primary),
        "examples": related_translation_examples(translator),
        "artifacts": {
            "pattern_plot": str(output_path / "translator_patterns.png"),
            "final_state_plot": str(output_path / "translator_final_state.png"),
        },
    }
    compressor_results = {
        "source": "translator.primary_experiment.translated_output.matrix",
        **strip_internal_fields(compressor_result),
        "artifacts": {
            "reconstruction_plot": str(output_path / "compressor_reconstruction.png"),
        },
    }
    interpreter_results = {
        "source": "compressor/translator shared matrix",
        "roundtrip": {key: value for key, value in interpreter_roundtrip.items() if not key.startswith("_")},
        "token_bridge": {key: value for key, value in token_bridge.items() if not key.startswith("_")},
        "rune_bridge": rune_bridge,
        "artifacts": {
            "roundtrip_plot": str(output_path / "interpreter_roundtrip.png"),
        },
    }

    dump_json(output_path / "translator_results.json", translator_results)
    dump_json(output_path / "compressor_results.json", compressor_results)
    dump_json(output_path / "interpreter_results.json", interpreter_results)

    summary = {
        "architecture": {
            "encoders": "src/fsc/experimental/encoders.py",
            "field_dynamics": "src/fsc/experimental/field_core.py",
            "translators": "src/fsc/experimental/translator.py",
            "compressors": "src/fsc/experimental/compressor.py",
            "interpreters": "src/fsc/experimental/interpreter.py",
            "audio_subsystem": "src/fsc/experimental/audio.py",
            "experiment_runner": "src/fsc/experimental/experiment_runner.py",
            "outputs": str(output_path),
        },
        "shared_context": {
            "source_pattern": shared_source_pattern,
            "translated_matrix": translated_matrix,
            "rune_sequence_for_audio": audio_runes,
            "field_config": field_config,
            "audio_config": audio_config,
        },
        "experiments": {
            "A_dynamic_translator": {
                "translation_confidence": translator_primary["translation_confidence"],
                "similarity_score": translator_primary["similarity_score"],
                "normalized_score": translator_primary["normalized_score"],
                "margin": translator_primary["margin"],
                "stability_score": translator_primary["stability_score"],
                "attractor_id": translator_primary["attractor_id"],
                "confidence_details": translator_primary["confidence_details"],
            },
            "B_fsc_compression": {
                "attractor_similarity": compressor_result["strategies"]["attractor_fingerprint"]["similarity_score"],
                "prototype_similarity": compressor_result["strategies"]["prototype_rune"]["similarity_score"],
                "stability_score": compressor_result["shared_metrics"]["stability_score"],
                "attractor_id": compressor_result["shared_metrics"]["attractor_id"],
            },
            "C_bidirectional_interpreter": {
                "consistency_score": interpreter_roundtrip["consistency_score"],
                "stability_score": interpreter_roundtrip["stability_score"],
                "attractor_id": interpreter_roundtrip["attractor_id"],
            },
            "D_audible_audio": {
                "event_count": len(audio_result["events"]),
                "frequencies_hz": [event["frequency_hz"] for event in audio_result["events"]],
                "playback_status": audio_result["playback_status"],
                "capture_results": audio_result["capture_results"],
                "microphone_response": audio_result["microphone_response"],
            },
        },
        "artifact_paths": {
            "translator_results": str(output_path / "translator_results.json"),
            "compressor_results": str(output_path / "compressor_results.json"),
            "interpreter_results": str(output_path / "interpreter_results.json"),
            "audio_trace": str(output_path / "audio_trace.json"),
            "experiment_summary": str(output_path / "experiment_summary.json"),
        },
    }
    dump_json(output_path / "experiment_summary.json", summary)
    return summary


def run_audio_diagnostic_suite(
    project_root: str | Path,
    output_dir: str | Path = "outputs/audio_diagnostics",
    config_path: str | Path = "config.yaml",
    *,
    output_device: str | int | None = None,
    input_device: str | int | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.mkdir(parents=True, exist_ok=True)
    stack = build_experimental_stack(
        project_root,
        config_path,
        output_device=output_device,
        input_device=input_device,
    )
    return stack["audio"].run_audio_diagnostics(output_path)


def run_audio_tone_tests(
    project_root: str | Path,
    output_dir: str | Path = "outputs/audio_diagnostics",
    config_path: str | Path = "config.yaml",
    *,
    frequency: float | None = None,
    duration: float | None = None,
    output_device: str | int | None = None,
    input_device: str | int | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root)
    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.mkdir(parents=True, exist_ok=True)
    stack = build_experimental_stack(
        project_root,
        config_path,
        output_device=output_device,
        input_device=input_device,
    )
    return stack["audio"].run_tone_test(output_path, frequency=frequency, duration=duration)


def run_translator_diagnostics(
    project_root: str | Path,
    output_dir: str | Path = "outputs/translator_validation",
    config_path: str | Path = "config.yaml",
) -> dict[str, Any]:
    project_root = Path(project_root)
    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.mkdir(parents=True, exist_ok=True)

    stack = build_experimental_stack(project_root, config_path)
    translator = stack["translator"]
    confidence_config = stack["confidence_config"]

    cases = {
        "clear_translation": translator.translate(
            [
                [0, 0, 0, 0, 1],
                [0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0],
                [1, 0, 0, 0, 0],
            ],
            input_type="binary_matrix",
            fid_id="F_TRANSLATE_MIRROR",
            output_mode="matrix",
        ),
        "token_resonance": translator.translate(
            ["oscillate"],
            input_type="token_sequence",
            fid_id="F_TOKEN_RESONANCE",
            output_mode="rune",
        ),
        "ambiguous_compression_like": translator.translate(
            [
                [1, 1, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 0, 0, 1],
            ],
            input_type="binary_matrix",
            fid_id="F_COMPRESS_STABLE",
            output_mode="fingerprint",
        ),
    }

    checks = {
        "high_similarity_high_separation_implies_high_confidence": bool(
            cases["clear_translation"]["similarity_score"] > 0.98
            and cases["clear_translation"]["margin"] > 0.08
            and cases["clear_translation"]["translation_confidence"] > 0.75
        ),
        "ambiguous_case_reduces_confidence": bool(
            cases["ambiguous_compression_like"]["margin"] < 0.02
            and cases["ambiguous_compression_like"]["translation_confidence"] < 0.45
        ),
        "moderate_case_stays_between_clear_and_ambiguous": bool(
            cases["ambiguous_compression_like"]["translation_confidence"]
            < cases["token_resonance"]["translation_confidence"]
            < cases["clear_translation"]["translation_confidence"]
        ),
    }

    payload = {
        "timestamp": utc_now(),
        "confidence_formula": {
            "mode": confidence_config.translator_confidence_mode,
            "formula": "0.30*similarity_component + 0.25*margin_component + 0.20*normalized_softmax + 0.15*stability + 0.10*fingerprint_quality",
            "temperature": confidence_config.confidence_temperature,
            "similarity_floor": confidence_config.similarity_floor,
            "margin_reference": confidence_config.margin_reference,
        },
        "cases": {name: strip_internal_fields(result) for name, result in cases.items()},
        "checks": checks,
    }
    dump_json(output_path / "translator_diagnostics.json", payload)
    return payload


def config_dataclass_from_section(cls: type[Any], section: dict[str, Any]) -> Any:
    valid_keys = {field.name for field in fields(cls)}
    filtered = {key: value for key, value in section.items() if key in valid_keys}
    return cls(**filtered)
