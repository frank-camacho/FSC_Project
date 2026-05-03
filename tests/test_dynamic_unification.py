from __future__ import annotations

import json
from pathlib import Path

from fsc.experimental import run_dynamic_unification_suite


PROJECT_ROOT = Path("C:/FSC_Project")


def test_dynamic_unification_suite_generates_expected_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "dynamic_unification_suite"
    summary = run_dynamic_unification_suite(PROJECT_ROOT, output_dir=output_dir)

    expected_files = [
        output_dir / "translator_results.json",
        output_dir / "compressor_results.json",
        output_dir / "interpreter_results.json",
        output_dir / "audio_trace.json",
        output_dir / "experiment_summary.json",
        output_dir / "audible_trace.wav",
        output_dir / "audible_trace_spectrogram.png",
    ]
    assert all(path.exists() for path in expected_files)
    assert summary["experiments"]["A_dynamic_translator"]["similarity_score"] > 0.5
    assert summary["experiments"]["B_fsc_compression"]["attractor_similarity"] > 0.5
    assert summary["experiments"]["C_bidirectional_interpreter"]["consistency_score"] > 0.5


def test_audio_trace_remains_audible_and_logged(tmp_path: Path) -> None:
    output_dir = tmp_path / "dynamic_unification_audio"
    run_dynamic_unification_suite(PROJECT_ROOT, output_dir=output_dir)
    trace = json.loads((output_dir / "audio_trace.json").read_text(encoding="utf-8"))

    assert trace["audible_wave_mode"] is True
    assert trace["sample_rate"] >= 8000
    assert trace["events"]
    assert all(150.0 <= float(event["frequency_hz"]) <= 5000.0 for event in trace["events"])
