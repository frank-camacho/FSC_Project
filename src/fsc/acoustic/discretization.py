from __future__ import annotations

from .models import ContinuousFeatures, DiscreteFeatures, RelationalFeatures


def discretize_features(continuous: ContinuousFeatures, config: dict) -> DiscreteFeatures:
    thresholds = config["discretization"]

    if continuous.rms_energy < thresholds["energy_low"]:
        energy_level = "low"
    elif continuous.rms_energy < thresholds["energy_high"]:
        energy_level = "mid"
    else:
        energy_level = "high"

    if continuous.effective_duration < thresholds["duration_short"]:
        duration_class = "short"
    elif continuous.effective_duration < thresholds["duration_long"]:
        duration_class = "medium"
    else:
        duration_class = "long"

    attack_class = "abrupt" if (
        continuous.crest_factor >= 2.5 and duration_class == "short"
    ) else "gradual"

    freq_stability_class = (
        "stable"
        if continuous.frequency_stability <= thresholds["freq_stability_hz"]
        else "unstable"
    )
    energy_stability_class = (
        "stable"
        if continuous.energy_stability <= thresholds["energy_stability_std"]
        else "variable"
    )

    if continuous.frequency_slope > thresholds["freq_trend_hz_per_step"]:
        freq_trend_class = "up"
    elif continuous.frequency_slope < -thresholds["freq_trend_hz_per_step"]:
        freq_trend_class = "down"
    else:
        freq_trend_class = "flat"

    if continuous.spectral_bandwidth <= thresholds["spectrum_bandwidth_narrow"]:
        spectrum_width_class = "narrow"
    elif continuous.spectral_bandwidth >= thresholds["spectrum_bandwidth_wide"]:
        spectrum_width_class = "wide"
    else:
        spectrum_width_class = "medium"

    if duration_class in {"medium", "long"} and continuous.peak_count <= 1:
        peak_pattern_class = "sustained"
    elif continuous.peak_count <= 0:
        peak_pattern_class = "none"
    elif continuous.peak_count <= 1:
        peak_pattern_class = "single"
    elif continuous.peak_count <= 2:
        peak_pattern_class = "double"
    else:
        peak_pattern_class = "multiple"

    if continuous.periodicity_score < thresholds["periodicity_medium"]:
        periodicity_class = "weak"
    elif continuous.periodicity_score < thresholds["periodicity_high"]:
        periodicity_class = "medium"
    else:
        periodicity_class = "strong"

    return DiscreteFeatures(
        energy_level=energy_level,
        duration_class=duration_class,
        attack_class=attack_class,
        freq_stability_class=freq_stability_class,
        energy_stability_class=energy_stability_class,
        freq_trend_class=freq_trend_class,
        spectrum_width_class=spectrum_width_class,
        peak_pattern_class=peak_pattern_class,
        periodicity_class=periodicity_class,
    )


def derive_relations(
    continuous: ContinuousFeatures,
    discrete: DiscreteFeatures,
    config: dict,
) -> RelationalFeatures:
    thresholds = config["discretization"]
    score_cfg = config["scores"]

    double_interval_ok = (
        thresholds["peak_interval_min"] <= continuous.peak_interval <= thresholds["peak_interval_max"]
    )

    return RelationalFeatures(
        peak_gt_rms=continuous.peak_amplitude >= score_cfg["peak_gt_rms_ratio"] * max(continuous.rms_energy, 1e-6),
        sustained_energy=(
            discrete.duration_class in {"medium", "long"}
            and discrete.energy_stability_class == "stable"
        ),
        abrupt_attack=discrete.attack_class == "abrupt",
        stable_frequency=discrete.freq_stability_class == "stable",
        rising_frequency=discrete.freq_trend_class == "up",
        double_pulse_detected=discrete.peak_pattern_class == "double" and double_interval_ok,
        oscillation_detected=continuous.periodicity_score >= thresholds["oscillation_periodicity_min"],
        monotonic_energy_increase=continuous.energy_slope >= score_cfg["monotonic_slope_min"],
        monotonic_frequency_increase=continuous.frequency_slope >= score_cfg["frequency_slope_min"],
        internal_repetition_detected=(
            continuous.peak_count >= 2 or discrete.periodicity_class in {"medium", "strong"}
        ),
    )
