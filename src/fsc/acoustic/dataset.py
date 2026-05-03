from __future__ import annotations

from pathlib import Path
from typing import Any

from fsc.utils.audio import load_audio
from fsc.utils.serialization import read_jsonl, write_jsonl

from .features import FeatureExtractor
from .scoring import compute_structure_score, load_known_rune_prototypes
from .segmentation import sliding_windows


def process_dataset(
    raw_dir: str | Path,
    output_path: str | Path,
    config: dict,
    cards_dir: str | Path,
) -> list[dict[str, Any]]:
    raw_dir = Path(raw_dir)
    extractor = FeatureExtractor(config)
    prototypes = load_known_rune_prototypes(cards_dir)
    rows: list[dict[str, Any]] = []
    for wav_path in sorted(raw_dir.glob("*/*.wav")):
        label = wav_path.parent.name
        audio, sample_rate = load_audio(wav_path, config["audio"]["sample_rate"])
        windows = sliding_windows(audio, config["audio"]["window_size"], config["audio"]["hop_length"])
        for index, window in enumerate(windows):
            obs = extractor.extract_observation(
                window=window.samples,
                sample_rate=sample_rate,
                source_type="file",
                source_name=wav_path.name,
                window_start=window.start_sample / sample_rate,
                window_end=window.end_sample / sample_rate,
                observation_id=f"{wav_path.stem}_{index:04d}",
                known_label=label,
                raw_reference=str(wav_path),
            )
            structure_score, subscores = compute_structure_score(obs, config, prototypes)
            row = obs.to_flat_dict()
            row["structure_score"] = structure_score
            row["structure_subscores"] = subscores
            rows.append(row)
    write_jsonl(output_path, rows)
    return rows


def read_processed_dataset(path: str | Path) -> list[dict[str, Any]]:
    return read_jsonl(path)
