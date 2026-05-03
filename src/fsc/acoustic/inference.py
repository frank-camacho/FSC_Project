from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fsc.config import load_config
from fsc.knowledge.dictionary import DictionaryStore
from fsc.knowledge.fids import FidDetector
from fsc.knowledge.grammar import GrammarEngine
from fsc.knowledge.models import RuneEvent
from fsc.utils.audio import iter_microphone_chunks, load_audio, save_audio

from .classifier import PredictionResult, RuneClassifier
from .features import FeatureExtractor
from .models import AudioObservation, RuneTranslationResult
from .scoring import compute_decision, compute_structure_score, load_known_rune_prototypes
from .segmentation import sliding_windows


LOGGER = logging.getLogger(__name__)


class AcousticTranslator:
    def __init__(
        self,
        project_root: str | Path,
        config_path: str | Path = "config.yaml",
        model_path: str | Path | None = None,
        cards_dir: str | Path = "assets/runes/known",
    ) -> None:
        self.project_root = Path(project_root)
        self.config = load_config(self.project_root / config_path)
        self.cards_dir = self.project_root / cards_dir
        self.extractor = FeatureExtractor(self.config)
        self.prototypes = load_known_rune_prototypes(self.cards_dir)
        self.classifier = self._load_classifier(model_path)
        self.dictionary = DictionaryStore(self.config, self.project_root, known_cards_dir=cards_dir)
        self.fid_detector = FidDetector(self.config, self.project_root)
        self.grammar_engine = GrammarEngine(self.config, self.project_root)

    def _load_classifier(self, model_path: str | Path | None) -> RuneClassifier:
        if model_path:
            candidate = self.project_root / model_path if not Path(model_path).is_absolute() else Path(model_path)
            if candidate.exists():
                return RuneClassifier.load(candidate, self.config)
        return RuneClassifier(self.config)

    def infer_file(self, wav_path: str | Path, save_proto_audio: bool = True) -> dict[str, Any]:
        wav_path = Path(wav_path)
        audio, sample_rate = load_audio(wav_path, self.config["audio"]["sample_rate"])
        return self.infer_audio(
            audio,
            sample_rate=sample_rate,
            source_type="file",
            source_name=wav_path.name,
            raw_reference=str(wav_path),
            save_proto_audio=save_proto_audio,
        )

    def infer_audio(
        self,
        audio,
        sample_rate: int,
        source_type: str,
        source_name: str,
        raw_reference: str | None = None,
        save_proto_audio: bool = True,
    ) -> dict[str, Any]:
        windows = sliding_windows(audio, self.config["audio"]["window_size"], self.config["audio"]["hop_length"])
        observations: list[AudioObservation] = []
        rune_events: list[RuneEvent] = []

        for index, window in enumerate(windows):
            observation = self.extractor.extract_observation(
                window=window.samples,
                sample_rate=sample_rate,
                source_type=source_type,
                source_name=source_name,
                window_start=window.start_sample / sample_rate,
                window_end=window.end_sample / sample_rate,
                observation_id=f"OBS_{source_name}_{index:04d}".replace(".", "_"),
                raw_reference=raw_reference,
            )
            translation = self._translate_observation(observation)
            observation.translator = translation
            observations.append(observation)
            self.dictionary.register_observation(observation)

            if translation.final_decision == "known_rune":
                self.dictionary.update_known_rune_usage(translation.predicted_class, translation.confidence)
                rune_events.append(
                    RuneEvent(
                        rune_id=translation.predicted_class,
                        timestamp_start=observation.metadata.window_start,
                        timestamp_end=observation.metadata.window_end,
                        confidence=translation.confidence,
                        source_context={
                            "observation_id": observation.metadata.observation_id,
                            "source_name": source_name,
                        },
                    )
                )
            elif translation.final_decision == "proto_rune":
                proto = self.dictionary.create_or_update_proto_rune(observation)
                if save_proto_audio:
                    proto_audio_path = self.project_root / "data" / "proto_runas" / f"{proto.proto_rune_id}_{observation.metadata.observation_id}.wav"
                    save_audio(proto_audio_path, window.samples, sample_rate)

        fid_results = self.fid_detector.process_events(rune_events)
        grammar_expression = self.grammar_engine.validate(rune_events, fid_results["recognized"])
        return {
            "observations": [obs.to_flat_dict() for obs in observations],
            "rune_events": rune_events,
            "fid_results": fid_results,
            "grammar_expression": grammar_expression,
        }

    def infer_live(
        self,
        model_required: bool = False,
        iterations: int | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        if model_required and self.classifier.pipeline is None:
            raise RuntimeError("infer-live requires a trained model.")
        sample_rate = self.config["audio"]["sample_rate"]
        chunk_seconds = self.config["audio"]["live_chunk_seconds"]
        log_rows = []
        for index, chunk in enumerate(iter_microphone_chunks(chunk_seconds, sample_rate, self.config["audio"]["channels"])):
            result = self.infer_audio(
                chunk,
                sample_rate=sample_rate,
                source_type="microphone",
                source_name=f"live_chunk_{index:04d}",
                save_proto_audio=False,
            )
            for observation in result["observations"]:
                row = {
                    "timestamp": observation["timestamp"],
                    "predicted_class": observation.get("predicted_class", "unknown"),
                    "confidence": observation.get("confidence", 0.0),
                    "structure_score": observation.get("structure_score", 0.0),
                    "novelty_score": observation.get("novelty_score", 1.0),
                    "final_decision": observation.get("final_decision", "noise"),
                }
                log_rows.append(row)
                print(row)
                if row["final_decision"] == "known_rune":
                    print("\a", end="", flush=True)
            if iterations is not None and index + 1 >= iterations:
                break
        if log_path:
            from fsc.utils.serialization import write_jsonl

            write_jsonl(log_path, log_rows)

    def _translate_observation(self, observation: AudioObservation) -> RuneTranslationResult:
        structure_score, subscores = compute_structure_score(observation, self.config, self.prototypes)
        prediction = self._predict(observation)
        final_decision = compute_decision(structure_score, prediction.confidence, self.config)
        return RuneTranslationResult(
            structure_score=structure_score,
            novelty_score=prediction.novelty_score,
            predicted_class=prediction.predicted_class,
            confidence=prediction.confidence,
            distance=prediction.distance,
            final_decision=final_decision,
            structure_subscores=subscores,
        )

    def _predict(self, observation: AudioObservation) -> PredictionResult:
        if self.classifier.pipeline is not None:
            return self.classifier.predict(observation)
        comparisons = self.dictionary.compare_to_known_runes(observation)
        if not comparisons:
            return PredictionResult(predicted_class="unknown", confidence=0.0, distance=1.0, novelty_score=1.0)
        best = comparisons[0]
        confidence = float(1.0 / (1.0 + best["feature_distance"] + best["relation_distance"]))
        novelty = float((best["feature_distance"] + best["relation_distance"]) / (1.0 + best["feature_distance"] + best["relation_distance"]))
        return PredictionResult(
            predicted_class=best["rune_id"],
            confidence=confidence,
            distance=float(best["feature_distance"]),
            novelty_score=novelty,
        )
