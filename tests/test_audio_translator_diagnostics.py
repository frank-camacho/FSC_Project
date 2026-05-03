from __future__ import annotations

import json
from pathlib import Path

from fsc.experimental.audio import analyze_signal, build_frequency_sequence, sequence_detection_report, synthesize_pure_tone
from fsc.experimental.experiment_runner import build_experimental_stack, run_audio_diagnostic_suite, run_translator_diagnostics


PROJECT_ROOT = Path("C:/FSC_Project")


def test_translator_confidence_recalibration_behaves_monotonically() -> None:
    stack = build_experimental_stack(PROJECT_ROOT)
    translator = stack["translator"]

    clear_case = translator.translate(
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
    )
    ambiguous_case = translator.translate(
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
    )

    assert clear_case["similarity_score"] > 0.98
    assert clear_case["margin"] > 0.08
    assert clear_case["translation_confidence"] > 0.75
    assert ambiguous_case["margin"] < 0.02
    assert ambiguous_case["translation_confidence"] < clear_case["translation_confidence"]
    assert ambiguous_case["translation_confidence"] < 0.45


def test_run_translator_diagnostics_writes_artifact(tmp_path: Path) -> None:
    payload = run_translator_diagnostics(PROJECT_ROOT, output_dir=tmp_path)
    artifact = tmp_path / "translator_diagnostics.json"
    assert artifact.exists()
    parsed = json.loads(artifact.read_text(encoding="utf-8"))
    assert parsed["checks"]["high_similarity_high_separation_implies_high_confidence"] is True
    assert payload["checks"]["ambiguous_case_reduces_confidence"] is True


def test_signal_analysis_detects_pure_tone_and_sequence() -> None:
    sample_rate = 48000
    tone = synthesize_pure_tone(440.0, 0.8, sample_rate, amplitude=0.24)
    tone_analysis = analyze_signal(tone, sample_rate, expected_frequency=440.0)
    assert abs(tone_analysis["dominant_frequency_hz"] - 440.0) < 2.0
    assert tone_analysis["absolute_error_hz"] < 2.0

    sequence = build_frequency_sequence(
        [220.0, 440.0, 880.0],
        duration=0.4,
        sample_rate=sample_rate,
        amplitude=0.24,
        inter_tone_gap=0.05,
    )
    report = sequence_detection_report(
        sequence,
        sequence,
        [220.0, 440.0, 880.0],
        sample_rate,
        duration=0.4,
        inter_tone_gap=0.05,
    )
    assert report["order_match"] is True
    assert all(segment["match"] for segment in report["segments"])


def test_audio_diagnostic_suite_generates_inventory_artifacts(tmp_path: Path) -> None:
    payload = run_audio_diagnostic_suite(PROJECT_ROOT, output_dir=tmp_path)
    assert (tmp_path / "audio_devices.json").exists()
    assert (tmp_path / "audio_diagnostics.json").exists()
    assert "os_processing_diagnostics" in payload
