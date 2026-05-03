from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from fsc.utils.serialization import dump_json, utc_now


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def analyze_rune_phase_boundary(
    project_root: str | Path,
    dictionary_path: str | Path = "outputs/rune_dictionary.json",
    output_path: str | Path = "outputs/rune_phase_boundary.json",
    plot_path: str | Path = "outputs/rune_phase_boundary_pca.png",
    rune_a: str = "RUNA_001",
    rune_b: str = "RUNA_002",
    boundary_quantile: float = 0.2,
    random_state: int = 123,
    outlier_method: str = "isolation_forest",
) -> dict[str, Any]:
    project_root = Path(project_root)
    dictionary_file = _resolve_path(project_root, dictionary_path)
    output_file = _resolve_path(project_root, output_path)
    plot_file = _resolve_path(project_root, plot_path)

    dictionary = json.loads(dictionary_file.read_text(encoding="utf-8"))
    runs = list(dictionary.get("runs", []))
    if not runs:
        raise ValueError("Rune dictionary does not contain run entries.")

    centroids = {row["rune_id"]: row["centroid"] for row in dictionary.get("runes", [])}
    if rune_a not in centroids or rune_b not in centroids:
        available = ", ".join(sorted(centroids.keys()))
        raise ValueError(f"Target runes not available. Found: {available}")

    feature_names = list(dictionary.get("feature_names", []))
    matrix = np.asarray([run["feature_vector"] for run in runs], dtype=float)
    scaler = StandardScaler()
    scaled_runs = scaler.fit_transform(matrix)
    centroid_a = scaler.transform([[centroids[rune_a][name] for name in feature_names]])[0]
    centroid_b = scaler.transform([[centroids[rune_b][name] for name in feature_names]])[0]

    distances_a = np.linalg.norm(scaled_runs - centroid_a, axis=1)
    distances_b = np.linalg.norm(scaled_runs - centroid_b, axis=1)
    ambiguity = np.abs(distances_a - distances_b)
    cluster_probs = soft_assignment(np.column_stack([distances_a, distances_b]), [rune_a, rune_b])
    pca_coordinates = compute_pca_coordinates(scaled_runs, runs)
    outlier_payload = detect_outliers(scaled_runs, random_state=random_state, method=outlier_method)

    non_outlier_scores = ambiguity[~outlier_payload["is_outlier"]] if np.any(~outlier_payload["is_outlier"]) else ambiguity
    boundary_threshold = float(np.quantile(non_outlier_scores, boundary_quantile))

    analyzed_runs: list[dict[str, Any]] = []
    for index, run in enumerate(runs):
        params = extract_parameters(run)
        entry = {
            "run_id": run.get("run_id"),
            "source_rune_id": run.get("rune_id"),
            "primary_event_type": run.get("primary_event_type"),
            "distances": {
                rune_a: float(distances_a[index]),
                rune_b: float(distances_b[index]),
            },
            "cluster_probs": cluster_probs[index],
            "ambiguity_score": float(ambiguity[index]),
            "closest_target_rune": rune_a if distances_a[index] <= distances_b[index] else rune_b,
            "is_boundary": bool(ambiguity[index] <= boundary_threshold and not outlier_payload["is_outlier"][index]),
            "is_outlier": bool(outlier_payload["is_outlier"][index]),
            "outlier_score": float(outlier_payload["score"][index]),
            "parameters": params,
            "feature_vector": [float(value) for value in run.get("feature_vector", [])],
            "pca": [float(value) for value in pca_coordinates[index]],
            "output_dir": run.get("output_dir"),
            "gif_path": run.get("gif_path"),
        }
        analyzed_runs.append(entry)

    analyzed_runs.sort(key=lambda row: row["ambiguity_score"])
    frontier_runs = [row for row in analyzed_runs if row["is_boundary"]]

    payload = {
        "generated_at": utc_now().isoformat(),
        "source_dictionary": str(dictionary_file),
        "target_runes": [rune_a, rune_b],
        "feature_names": feature_names,
        "distance_metric": "euclidean_on_standardized_features",
        "boundary_quantile": float(boundary_quantile),
        "boundary_threshold": boundary_threshold,
        "outlier_detection": {
            "method": outlier_method,
            "outlier_count": int(sum(outlier_payload["is_outlier"])),
        },
        "summary": {
            "total_runs": len(analyzed_runs),
            "frontier_count": len(frontier_runs),
            "outlier_count": int(sum(outlier_payload["is_outlier"])),
            "rune_centroids": {
                rune_a: centroids[rune_a],
                rune_b: centroids[rune_b],
            },
            "frontier_parameter_ranges": summarize_frontier_ranges(frontier_runs),
            "top_frontier_runs": [row["run_id"] for row in frontier_runs[:10]],
        },
        "frontier_runs": frontier_runs,
        "runs": analyzed_runs,
        "visualization": {
            "method": "pca",
            "path": str(plot_file),
        },
    }
    dump_json(output_file, payload)
    write_phase_plot(analyzed_runs, rune_a, rune_b, plot_file)
    return payload


def soft_assignment(distances: np.ndarray, labels: list[str]) -> list[dict[str, float]]:
    weights = np.exp(-distances)
    weights /= np.sum(weights, axis=1, keepdims=True)
    payload: list[dict[str, float]] = []
    for row in weights:
        payload.append({label: float(value) for label, value in zip(labels, row, strict=False)})
    return payload


def compute_pca_coordinates(scaled_runs: np.ndarray, runs: list[dict[str, Any]]) -> np.ndarray:
    inherited = [run.get("pca") for run in runs]
    if all(isinstance(value, list) and len(value) == 2 for value in inherited):
        return np.asarray(inherited, dtype=float)
    if len(scaled_runs) < 2:
        return np.zeros((len(scaled_runs), 2), dtype=float)
    pca = PCA(n_components=2, random_state=123)
    return pca.fit_transform(scaled_runs)


def detect_outliers(
    scaled_runs: np.ndarray,
    random_state: int = 123,
    method: str = "isolation_forest",
) -> dict[str, np.ndarray]:
    if method != "isolation_forest":
        raise ValueError(f"Unsupported outlier method: {method}")
    contamination = min(0.15, max(0.02, 2.0 / max(len(scaled_runs), 1)))
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=200,
    )
    labels = model.fit_predict(scaled_runs)
    scores = -model.score_samples(scaled_runs)
    return {
        "is_outlier": labels == -1,
        "score": scores,
    }


def extract_parameters(run: dict[str, Any]) -> dict[str, Any]:
    primary_event = run.get("primary_event", {}) or {}
    field_parameters = run.get("field_parameters", {}) or {}
    return {
        "amplitude": primary_event.get("amplitude"),
        "sigma": primary_event.get("sigma"),
        "duration": primary_event.get("duration"),
        "frequency": primary_event.get("frequency"),
        "alpha": field_parameters.get("alpha"),
        "beta": field_parameters.get("beta"),
        "gamma": field_parameters.get("gamma"),
        "eta": field_parameters.get("eta"),
        "nonlinearity": field_parameters.get("nonlinearity"),
    }


def summarize_frontier_ranges(frontier_runs: list[dict[str, Any]]) -> dict[str, dict[str, float] | list[str] | None]:
    keys = ["amplitude", "sigma", "duration", "frequency", "alpha", "beta", "gamma", "eta"]
    payload: dict[str, dict[str, float] | list[str] | None] = {}
    for key in keys:
        values = [row["parameters"].get(key) for row in frontier_runs if row["parameters"].get(key) is not None]
        payload[key] = {"min": float(min(values)), "max": float(max(values))} if values else None
    payload["nonlinearities"] = sorted(
        {row["parameters"].get("nonlinearity") for row in frontier_runs if row["parameters"].get("nonlinearity") is not None}
    )
    return payload


def write_phase_plot(
    analyzed_runs: list[dict[str, Any]],
    rune_a: str,
    rune_b: str,
    plot_path: str | Path,
) -> None:
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    coords = np.asarray([row["pca"] for row in analyzed_runs], dtype=float)
    gradient = np.asarray([row["cluster_probs"][rune_b] for row in analyzed_runs], dtype=float)
    boundary_mask = np.asarray([row["is_boundary"] for row in analyzed_runs], dtype=bool)
    outlier_mask = np.asarray([row["is_outlier"] for row in analyzed_runs], dtype=bool)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=gradient,
        cmap="viridis",
        s=52,
        alpha=0.78,
        edgecolors="none",
    )
    if np.any(boundary_mask):
        ax.scatter(
            coords[boundary_mask, 0],
            coords[boundary_mask, 1],
            s=95,
            facecolors="none",
            edgecolors="black",
            linewidths=1.2,
            label="Boundary",
        )
    if np.any(outlier_mask):
        ax.scatter(
            coords[outlier_mask, 0],
            coords[outlier_mask, 1],
            s=90,
            marker="x",
            color="crimson",
            linewidths=1.4,
            label="Outlier",
        )
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label(f"Transition probability -> {rune_b}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Rune Phase Boundary: {rune_a} -> {rune_b}")
    if np.any(boundary_mask) or np.any(outlier_mask):
        ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def _resolve_path(project_root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root / path
