from __future__ import annotations

import numpy as np

from fsc.acoustic.features import FeatureExtractor
from fsc.acoustic.scoring import compute_structure_score, load_known_rune_prototypes
from fsc.config import load_config


def test_impulse_features_have_abrupt_attack() -> None:
    config = load_config("C:/FSC_Project/config.yaml")
    extractor = FeatureExtractor(config)
    signal = np.zeros(config["audio"]["window_size"], dtype=np.float32)
    signal[64] = 1.0
    signal[96] = -0.8
    observation = extractor.extract_observation(
        signal,
        sample_rate=config["audio"]["sample_rate"],
        source_type="test",
        source_name="impulse",
        window_start=0.0,
        window_end=0.128,
        observation_id="OBS_TEST_IMP",
    )
    assert observation.continuous.peak_amplitude > 0.9
    assert observation.discrete.attack_class == "abrupt"
    assert observation.relations.peak_gt_rms is True


def test_structure_score_is_normalized() -> None:
    config = load_config("C:/FSC_Project/config.yaml")
    extractor = FeatureExtractor(config)
    t = np.linspace(0, 0.4, int(config["audio"]["sample_rate"] * 0.4), endpoint=False)
    tone = (0.35 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    observation = extractor.extract_observation(
        tone[: config["audio"]["window_size"]],
        sample_rate=config["audio"]["sample_rate"],
        source_type="test",
        source_name="tone",
        window_start=0.0,
        window_end=0.128,
        observation_id="OBS_TEST_TONE",
    )
    prototypes = load_known_rune_prototypes("C:/FSC_Project/assets/runes/known")
    score, subscores = compute_structure_score(observation, config, prototypes)
    assert 0.0 <= score <= 1.0
    assert set(subscores) == {"energy", "temporal", "frequency", "pattern", "relational"}
