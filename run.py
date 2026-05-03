from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fsc.experimental import run_audio_diagnostic_suite, run_audio_tone_tests, run_translator_diagnostics  # noqa: E402
from fsc.fluxtronics.experiment_runner import (  # noqa: E402
    format_experiment_results,
    run_experiment,
    run_generic_parameter_sweep,
    save_experiment_results,
)
from fsc.utils.serialization import to_serializable  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fluxtronic experiment runner")
    parser.add_argument(
        "--experiment",
        default="",
        help="Experiment name: imp_repro, amplitude_sweep, interaction_test, duration_test, generic_sweep, translator_validation",
    )
    parser.add_argument("--audio-diagnostics", action="store_true")
    parser.add_argument("--tone-test", action="store_true")
    parser.add_argument("--translator-diagnostics", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--frequency", type=float, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--input-device", default="")
    parser.add_argument("--output-device", default="")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--program", default="assets/programs/expressive_case_a_r_imp.yaml")
    parser.add_argument("--max-runs", type=int, default=12)
    parser.add_argument("--alpha", default="")
    parser.add_argument("--beta", default="")
    parser.add_argument("--gamma", default="")
    parser.add_argument("--eta", default="")
    parser.add_argument("--amplitude", default="")
    parser.add_argument("--sigma", default="")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.audio_diagnostics:
        output_dir = args.output or "outputs/audio_diagnostics"
        result = run_audio_diagnostic_suite(
            PROJECT_ROOT,
            output_dir=output_dir,
            output_device=args.output_device or None,
            input_device=args.input_device or None,
        )
        print(json.dumps(to_serializable(result), indent=2))
        print(f"Saved: {PROJECT_ROOT / output_dir}")
        return

    if args.tone_test:
        output_dir = args.output or "outputs/audio_diagnostics"
        result = run_audio_tone_tests(
            PROJECT_ROOT,
            output_dir=output_dir,
            frequency=args.frequency,
            duration=args.duration,
            output_device=args.output_device or None,
            input_device=args.input_device or None,
        )
        print(json.dumps(to_serializable(result), indent=2))
        print(f"Saved: {PROJECT_ROOT / output_dir}")
        return

    if args.translator_diagnostics:
        output_dir = args.output or "outputs/translator_validation"
        result = run_translator_diagnostics(PROJECT_ROOT, output_dir=output_dir)
        print(json.dumps(to_serializable(result), indent=2))
        print(f"Saved: {PROJECT_ROOT / output_dir}")
        return

    if args.experiment == "translator_validation":
        output_dir = args.output or "outputs/translator_validation"
        result = run_translator_diagnostics(PROJECT_ROOT, output_dir=output_dir)
        print(json.dumps(to_serializable(result), indent=2))
        print(f"Saved: {PROJECT_ROOT / output_dir}")
        return

    if args.experiment == "generic_sweep":
        ranges = {}
        for key in ["alpha", "beta", "gamma", "eta", "amplitude", "sigma"]:
            value = getattr(args, key)
            if value:
                ranges[key] = [float(item) for item in value.split(",") if item.strip()]
        results = run_generic_parameter_sweep(
            PROJECT_ROOT,
            args.program,
            ranges=ranges,
            max_runs=args.max_runs,
            seed=args.seed,
        )
        output_path = save_experiment_results(PROJECT_ROOT, "generic_parameter_sweep", results)
        print(format_experiment_results(results))
        print(f"Saved: {output_path}")
        return

    if args.experiment:
        results = run_experiment(PROJECT_ROOT, args.experiment, repeats=args.repeats, seed=args.seed)
        output_path = save_experiment_results(PROJECT_ROOT, args.experiment, results)
        print(format_experiment_results(results))
        print(f"Saved: {output_path}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
