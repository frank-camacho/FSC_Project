from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from fsc.arithmetic.calculator import build_result_dictionary, run_flux_calculation
from fsc.arithmetic.parallel_calculator import run_parallel_flux_calculation
from fsc.acoustic.classifier import RuneClassifier
from fsc.acoustic.dataset import process_dataset, read_processed_dataset
from fsc.acoustic.inference import AcousticTranslator
from fsc.config import load_config
from fsc.dashboard import serve_dashboard
from fsc.experimental import (
    run_audio_diagnostic_suite,
    run_audio_tone_tests,
    run_dynamic_unification_suite,
    run_translator_diagnostics,
)
from fsc.fluxtronics.engine import FluxEngine
from fsc.fluxtronics.experiment_runner import (
    format_experiment_results,
    run_experiment,
    run_generic_parameter_sweep,
    save_experiment_results,
)
from fsc.fluxtronics.exploration import run_case_suite, run_parameter_sweep
from fsc.fluxtronics.program import load_program
from fsc.fluxtronics.rune_dictionary import build_rune_dictionary
from fsc.fluxtronics.rune_phase_boundary import analyze_rune_phase_boundary
from fsc.knowledge.dictionary import DictionaryStore
from fsc.knowledge.semantics import SemanticRegistry
from fsc.logging_utils import setup_logging
from fsc.toolchain import compile_source_program, run_source_program
from fsc.utils.audio import record_audio, save_audio
from fsc.utils.serialization import dump_yaml, to_serializable


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FSC acoustic translator and fluxtronic engine")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML relative to project root.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    record = subparsers.add_parser("record-dataset", help="Record labeled WAV examples from microphone.")
    record.add_argument("--label", required=True)
    record.add_argument("--seconds", type=float, default=2.0)
    record.add_argument("--count", type=int, default=1)

    process = subparsers.add_parser("process-dataset", help="Extract relational tables from raw WAV folders.")
    process.add_argument("--raw-dir", default="data/raw")
    process.add_argument("--output", default="data/processed/dataset.jsonl")

    train = subparsers.add_parser("train", help="Train the rune classifier.")
    train.add_argument("--dataset", default="data/processed/dataset.jsonl")
    train.add_argument("--model-out", default="data/models/rune_classifier.joblib")

    infer_file = subparsers.add_parser("infer-file", help="Infer runes from a WAV file.")
    infer_file.add_argument("--input", required=True)
    infer_file.add_argument("--model", default="data/models/rune_classifier.joblib")

    infer_live = subparsers.add_parser("infer-live", help="Run live microphone inference.")
    infer_live.add_argument("--model", default="data/models/rune_classifier.joblib")
    infer_live.add_argument("--iterations", type=int, default=None)
    infer_live.add_argument("--log", default="")

    inspect_proto = subparsers.add_parser("inspect-proto-runas", help="List current proto-rune candidates.")

    render_program = subparsers.add_parser("render-program", help="Execute a fluxtronic program.")
    render_program.add_argument("--program", required=True)
    render_program.add_argument("--output", default="outputs/flux")

    case_suite = subparsers.add_parser("run-case-suite", help="Run the expressive Fluxtronic case suite A-E.")
    case_suite.add_argument("--output", default="outputs/expressive_cases")

    sweep = subparsers.add_parser("explore-parameters", help="Run a compact parameter sweep for expressive flux dynamics.")
    sweep.add_argument("--output", default="outputs/parameter_sweep")
    sweep.add_argument("--render-top-n", type=int, default=1)

    experiment = subparsers.add_parser("run-experiment", help="Run a controlled experiment by name.")
    experiment.add_argument("--name", required=True, choices=["imp_repro", "amplitude_sweep", "interaction_test", "duration_test"])
    experiment.add_argument("--repeats", type=int, default=None)
    experiment.add_argument("--seed", type=int, default=123)

    generic_sweep = subparsers.add_parser("run-generic-sweep", help="Run a limited parameter sweep over a base program.")
    generic_sweep.add_argument("--program", required=True)
    generic_sweep.add_argument("--seed", type=int, default=123)
    generic_sweep.add_argument("--max-runs", type=int, default=12)
    generic_sweep.add_argument("--alpha", default="")
    generic_sweep.add_argument("--beta", default="")
    generic_sweep.add_argument("--gamma", default="")
    generic_sweep.add_argument("--eta", default="")
    generic_sweep.add_argument("--amplitude", default="")
    generic_sweep.add_argument("--sigma", default="")

    rune_dictionary = subparsers.add_parser("build-rune-dictionary", help="Cluster fluxtronic runs into an automatic rune dictionary.")
    rune_dictionary.add_argument("--summary", default="outputs/global_summary.json")
    rune_dictionary.add_argument("--output", default="outputs/rune_dictionary.json")
    rune_dictionary.add_argument("--plot", default="outputs/rune_dictionary_pca.png")
    rune_dictionary.add_argument("--seed", type=int, default=123)
    rune_dictionary.add_argument("--max-clusters", type=int, default=8)
    rune_dictionary.add_argument("--include-compositions", action="store_true")

    rune_phase = subparsers.add_parser("analyze-rune-phase-boundary", help="Detect the phase boundary between two automatically discovered runes.")
    rune_phase.add_argument("--dictionary", default="outputs/rune_dictionary.json")
    rune_phase.add_argument("--output", default="outputs/rune_phase_boundary.json")
    rune_phase.add_argument("--plot", default="outputs/rune_phase_boundary_pca.png")
    rune_phase.add_argument("--rune-a", default="RUNA_001")
    rune_phase.add_argument("--rune-b", default="RUNA_002")
    rune_phase.add_argument("--boundary-quantile", type=float, default=0.2)
    rune_phase.add_argument("--seed", type=int, default=123)

    calibrate_calc = subparsers.add_parser("calibrate-flux-calculator", help="Build the arithmetic result dictionary from controlled calibration runs.")
    calibrate_calc.add_argument("--repeats", type=int, default=3)
    calibrate_calc.add_argument("--dictionary", default="outputs/result_dictionary.json")
    calibrate_calc.add_argument("--summary", default="outputs/arithmetic_calibration_summary.json")

    flux_calc = subparsers.add_parser("flux-calc", help="Run the minimal FSC / Fluxtronic calculator on an expression like 2+3.")
    flux_calc.add_argument("--expr", required=True)
    flux_calc.add_argument("--dictionary", default="outputs/result_dictionary.json")
    flux_calc.add_argument("--calibration-repeats", type=int, default=3)
    flux_calc.add_argument("--no-auto-calibrate", action="store_true")
    flux_calc.add_argument("--no-visuals", action="store_true")

    flux_calc_parallel = subparsers.add_parser("flux-calc-parallel", help="Run two arithmetic expressions simultaneously in the same flux field.")
    flux_calc_parallel.add_argument("--expr-a", required=True)
    flux_calc_parallel.add_argument("--expr-b", required=True)
    flux_calc_parallel.add_argument("--dictionary", default="outputs/result_dictionary.json")
    flux_calc_parallel.add_argument("--calibration-repeats", type=int, default=3)
    flux_calc_parallel.add_argument("--no-auto-calibrate", action="store_true")
    flux_calc_parallel.add_argument("--rebuild-dictionary", action="store_true")
    flux_calc_parallel.add_argument("--no-visuals", action="store_true")

    compile_toolchain = subparsers.add_parser("compile-fsc-toolchain", help="Compile a high-level FSC source program to IR, schedule and backend artifacts.")
    compile_toolchain.add_argument("--source", required=True)
    compile_toolchain.add_argument("--output", default="")
    compile_toolchain.add_argument("--dictionary", default="outputs/result_dictionary.json")

    run_toolchain = subparsers.add_parser("run-fsc-toolchain", help="Compile and execute a high-level FSC source program on the current flux simulator backend.")
    run_toolchain.add_argument("--source", required=True)
    run_toolchain.add_argument("--output", default="")
    run_toolchain.add_argument("--dictionary", default="outputs/result_dictionary.json")
    run_toolchain.add_argument("--calibration-repeats", type=int, default=3)
    run_toolchain.add_argument("--no-auto-calibrate", action="store_true")
    run_toolchain.add_argument("--no-visuals", action="store_true")

    preview = subparsers.add_parser("preview-semantic", help="Render a canonical preview of a rune or Fid.")
    preview.add_argument("--entity", required=True)
    preview.add_argument("--output", default="outputs/previews")

    dynamic_stack = subparsers.add_parser(
        "run-dynamic-unification",
        help="Run the shared FSC experimental stack for dynamic translation, compression, interpretation and audible audio.",
    )
    dynamic_stack.add_argument("--output", default="outputs/dynamic_unification")
    dynamic_stack.add_argument("--play-audio", action="store_true")
    dynamic_stack.add_argument("--monitor-mic", action="store_true")
    dynamic_stack.add_argument("--output-device", default="")
    dynamic_stack.add_argument("--input-device", default="")

    audio_diagnostics = subparsers.add_parser(
        "audio-diagnostics",
        help="Enumerate devices and diagnose the audible FSC audio path.",
    )
    audio_diagnostics.add_argument("--output", default="outputs/audio_diagnostics")
    audio_diagnostics.add_argument("--output-device", default="")
    audio_diagnostics.add_argument("--input-device", default="")

    tone_test = subparsers.add_parser(
        "tone-test",
        help="Run controlled audible tone tests and compare loopback against microphone capture.",
    )
    tone_test.add_argument("--output", default="outputs/audio_diagnostics")
    tone_test.add_argument("--frequency", type=float, default=None)
    tone_test.add_argument("--duration", type=float, default=None)
    tone_test.add_argument("--output-device", default="")
    tone_test.add_argument("--input-device", default="")

    translator_diag = subparsers.add_parser(
        "translator-diagnostics",
        help="Run calibration diagnostics for the experimental dynamic translator.",
    )
    translator_diag.add_argument("--output", default="outputs/translator_validation")

    dashboard = subparsers.add_parser(
        "serve-dashboard",
        help="Serve the real-time FSC calculator dashboard over local HTTP.",
    )
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.add_argument("--dictionary", default="outputs/result_dictionary.json")
    dashboard.add_argument("--open-browser", action="store_true")

    promote = subparsers.add_parser("promote-proto", help="Promote a proto-rune into a known rune.")
    promote.add_argument("--proto-id", required=True)
    promote.add_argument("--name", required=True)
    promote.add_argument("--family", default="emergent")

    return parser


def main() -> None:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(PROJECT_ROOT / args.config)

    if args.command == "record-dataset":
        for index in range(args.count):
            audio = record_audio(args.seconds, config["audio"]["sample_rate"], config["audio"]["channels"])
            out_path = PROJECT_ROOT / "data" / "raw" / args.label / f"{args.label.lower()}_{index:03d}.wav"
            save_audio(out_path, audio, config["audio"]["sample_rate"])
            print(out_path)
        return

    if args.command == "process-dataset":
        rows = process_dataset(
            PROJECT_ROOT / args.raw_dir,
            PROJECT_ROOT / args.output,
            config,
            PROJECT_ROOT / "assets" / "runes" / "known",
        )
        print(f"Processed rows: {len(rows)}")
        return

    if args.command == "train":
        rows = read_processed_dataset(PROJECT_ROOT / args.dataset)
        classifier = RuneClassifier(config)
        report = classifier.fit(rows)
        classifier.save(PROJECT_ROOT / args.model_out)
        print(json.dumps(report, indent=2))
        return

    if args.command == "infer-file":
        translator = AcousticTranslator(PROJECT_ROOT, config_path=args.config, model_path=args.model)
        result = translator.infer_file(PROJECT_ROOT / args.input if not Path(args.input).is_absolute() else args.input)
        print(json.dumps(result["observations"], indent=2))
        print(json.dumps(to_serializable(asdict(result["grammar_expression"])), indent=2, default=str))
        return

    if args.command == "infer-live":
        translator = AcousticTranslator(PROJECT_ROOT, config_path=args.config, model_path=args.model)
        log_path = (PROJECT_ROOT / args.log) if args.log else None
        translator.infer_live(model_required=False, iterations=args.iterations, log_path=log_path)
        return

    if args.command == "inspect-proto-runas":
        store = DictionaryStore(config, PROJECT_ROOT)
        for proto in store.load_proto_runes():
            print(json.dumps(to_serializable(asdict(proto)), indent=2, default=str))
        print(json.dumps(store.list_dictionary_status(), indent=2))
        return

    if args.command == "render-program":
        engine = FluxEngine(PROJECT_ROOT)
        program = load_program(PROJECT_ROOT / args.program if not Path(args.program).is_absolute() else args.program)
        result = engine.run(program, PROJECT_ROOT / args.output if not Path(args.output).is_absolute() else args.output)
        print(json.dumps(result, indent=2))
        return

    if args.command == "run-case-suite":
        results = run_case_suite(PROJECT_ROOT, None, PROJECT_ROOT / args.output if not Path(args.output).is_absolute() else args.output)
        print(json.dumps(results, indent=2))
        return

    if args.command == "explore-parameters":
        results = run_parameter_sweep(
            PROJECT_ROOT,
            PROJECT_ROOT / args.output if not Path(args.output).is_absolute() else args.output,
            render_top_n=args.render_top_n,
        )
        print(json.dumps(results[:10], indent=2))
        print(f'Total runs: {len(results)}')
        return

    if args.command == "run-experiment":
        results = run_experiment(PROJECT_ROOT, args.name, repeats=args.repeats, seed=args.seed)
        output_path = save_experiment_results(PROJECT_ROOT, args.name, results)
        print(format_experiment_results(results))
        print(f"Saved: {output_path}")
        return

    if args.command == "run-generic-sweep":
        ranges = {}
        for key in ["alpha", "beta", "gamma", "eta", "amplitude", "sigma"]:
            value = getattr(args, key)
            if value:
                ranges[key] = [float(item) for item in value.split(",") if item.strip()]
        results = run_generic_parameter_sweep(
            PROJECT_ROOT,
            PROJECT_ROOT / args.program if not Path(args.program).is_absolute() else args.program,
            ranges=ranges,
            max_runs=args.max_runs,
            seed=args.seed,
        )
        output_path = save_experiment_results(PROJECT_ROOT, "generic_parameter_sweep", results)
        print(format_experiment_results(results))
        print(f"Saved: {output_path}")
        return

    if args.command == "build-rune-dictionary":
        result = build_rune_dictionary(
            PROJECT_ROOT,
            summary_path=args.summary,
            output_path=args.output,
            plot_path=args.plot,
            include_compositions=args.include_compositions,
            random_state=args.seed,
            max_clusters=args.max_clusters,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "analyze-rune-phase-boundary":
        result = analyze_rune_phase_boundary(
            PROJECT_ROOT,
            dictionary_path=args.dictionary,
            output_path=args.output,
            plot_path=args.plot,
            rune_a=args.rune_a,
            rune_b=args.rune_b,
            boundary_quantile=args.boundary_quantile,
            random_state=args.seed,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "calibrate-flux-calculator":
        result = build_result_dictionary(
            PROJECT_ROOT,
            repeats=args.repeats,
            dictionary_path=args.dictionary,
            calibration_summary_path=args.summary,
            save_visuals=False,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "flux-calc":
        result = run_flux_calculation(
            PROJECT_ROOT,
            args.expr,
            dictionary_path=args.dictionary,
            auto_calibrate=not args.no_auto_calibrate,
            calibration_repeats=args.calibration_repeats,
            save_visuals=not args.no_visuals,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "flux-calc-parallel":
        result = run_parallel_flux_calculation(
            PROJECT_ROOT,
            args.expr_a,
            args.expr_b,
            dictionary_path=args.dictionary,
            auto_calibrate=not args.no_auto_calibrate,
            calibration_repeats=args.calibration_repeats,
            rebuild_dictionary=args.rebuild_dictionary,
            save_visuals=not args.no_visuals,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "compile-fsc-toolchain":
        output_dir = args.output if args.output else None
        result = compile_source_program(
            PROJECT_ROOT,
            PROJECT_ROOT / args.source if not Path(args.source).is_absolute() else args.source,
            output_dir=PROJECT_ROOT / output_dir if output_dir and not Path(output_dir).is_absolute() else output_dir,
            dictionary_path=args.dictionary,
        )
        payload = {
            "bundle_dir": result["bundle_dir"],
            "source_path": result["source_path"],
            "ir_path": result["ir_path"],
            "schedule_path": result["schedule_path"],
            "compiled_program_yaml": result["compiled_program_yaml"],
            "compiled_program_json": result["compiled_program_json"],
            "frontend_validation_path": result["frontend_validation_path"],
        }
        print(json.dumps(payload, indent=2))
        return

    if args.command == "run-fsc-toolchain":
        output_dir = args.output if args.output else None
        result = run_source_program(
            PROJECT_ROOT,
            PROJECT_ROOT / args.source if not Path(args.source).is_absolute() else args.source,
            output_dir=PROJECT_ROOT / output_dir if output_dir and not Path(output_dir).is_absolute() else output_dir,
            dictionary_path=args.dictionary,
            auto_calibrate=not args.no_auto_calibrate,
            calibration_repeats=args.calibration_repeats,
            save_visuals=not args.no_visuals,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "preview-semantic":
        registry = SemanticRegistry(PROJECT_ROOT)
        preview_program = registry.build_preview_program(args.entity)
        preview_path = PROJECT_ROOT / "examples" / f"preview_{args.entity}.yaml"
        dump_yaml(preview_path, preview_program)
        engine = FluxEngine(PROJECT_ROOT)
        program = load_program(preview_path)
        output_dir = PROJECT_ROOT / args.output / args.entity
        result = engine.run(program, output_dir)
        print(json.dumps(result, indent=2))
        return

    if args.command == "run-dynamic-unification":
        result = run_dynamic_unification_suite(
            PROJECT_ROOT,
            output_dir=args.output,
            config_path=args.config,
            play_audio=args.play_audio,
            monitor_microphone=args.monitor_mic,
            output_device=args.output_device or None,
            input_device=args.input_device or None,
        )
        print(json.dumps(to_serializable(result), indent=2))
        return

    if args.command == "audio-diagnostics":
        result = run_audio_diagnostic_suite(
            PROJECT_ROOT,
            output_dir=args.output,
            config_path=args.config,
            output_device=args.output_device or None,
            input_device=args.input_device or None,
        )
        print(json.dumps(to_serializable(result), indent=2))
        return

    if args.command == "tone-test":
        result = run_audio_tone_tests(
            PROJECT_ROOT,
            output_dir=args.output,
            config_path=args.config,
            frequency=args.frequency,
            duration=args.duration,
            output_device=args.output_device or None,
            input_device=args.input_device or None,
        )
        print(json.dumps(to_serializable(result), indent=2))
        return

    if args.command == "translator-diagnostics":
        result = run_translator_diagnostics(
            PROJECT_ROOT,
            output_dir=args.output,
            config_path=args.config,
        )
        print(json.dumps(to_serializable(result), indent=2))
        return

    if args.command == "serve-dashboard":
        serve_dashboard(
            PROJECT_ROOT,
            host=args.host,
            port=args.port,
            dictionary_path=args.dictionary,
            open_browser=args.open_browser,
        )
        return

    if args.command == "promote-proto":
        store = DictionaryStore(config, PROJECT_ROOT)
        rune = store.promote_proto_rune(
            args.proto_id,
            {
                "name": args.name,
                "rune_family": args.family,
                "short_description": f"Promoted rune derived from {args.proto_id}.",
            },
        )
        print(json.dumps(to_serializable(asdict(rune)), indent=2, default=str))
        return


if __name__ == "__main__":
    main()
