from __future__ import annotations

import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from fsc.utils.serialization import dump_json, utc_now


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


FEATURE_NAMES = [
    "max_variance",
    "max_spatial_contrast",
    "max_active_regions",
    "mean_frame_delta",
    "time_to_dissipation",
    "time_to_stabilization",
]
FIELD_PARAMETER_KEYS = ["alpha", "beta", "gamma", "eta"]
EVENT_PARAMETER_KEYS = ["amplitude", "sigma", "frequency", "duration"]


def build_rune_dictionary(
    project_root: str | Path,
    summary_path: str | Path = "outputs/global_summary.json",
    output_path: str | Path = "outputs/rune_dictionary.json",
    plot_path: str | Path = "outputs/rune_dictionary_pca.png",
    include_compositions: bool = False,
    random_state: int = 123,
    max_clusters: int = 8,
) -> dict[str, Any]:
    project_root = Path(project_root)
    summary_file = _resolve_path(project_root, summary_path)
    output_file = _resolve_path(project_root, output_path)
    plot_file = _resolve_path(project_root, plot_path)

    rows = load_summary_rows(summary_file)
    records = extract_feature_records(rows, include_compositions=include_compositions)
    if not records:
        raise ValueError("No eligible runs found in the global summary.")

    raw_matrix = np.vstack([record["raw_feature_vector"] for record in records]).astype(float)
    clustering = cluster_feature_vectors(raw_matrix, random_state=random_state, max_clusters=max_clusters)
    run_entries = assign_rune_ids(records, clustering)
    write_cluster_plot(run_entries, plot_file)

    dictionary = {
        "generated_at": utc_now().isoformat(),
        "source_summary": str(summary_file),
        "feature_names": FEATURE_NAMES,
        "preprocessing": {
            "imputer": "median",
            "scaler": "standard",
        },
        "scope": {
            "include_compositions": include_compositions,
            "total_runs_in_summary": len(rows),
            "used_run_count": len(run_entries),
            "skipped_run_count": len(rows) - len(run_entries),
        },
        "clustering": {
            "method": clustering["method"],
            "selected_k": clustering["selected_k"],
            "silhouette_score": clustering["silhouette_score"],
            "random_state": random_state,
            "max_clusters": max_clusters,
        },
        "visualization": {
            "method": "pca",
            "path": str(plot_file),
            "explained_variance_ratio": clustering["explained_variance_ratio"],
        },
        "runes": summarize_clusters(run_entries, clustering["centroids"]),
        "runs": run_entries,
    }
    dump_json(output_file, dictionary)
    return dictionary


def load_summary_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    try:
        payload = json.loads(raw)
        return payload if isinstance(payload, list) else []
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        payload, _ = decoder.raw_decode(raw)
        return payload if isinstance(payload, list) else []


def extract_feature_records(
    rows: list[dict[str, Any]],
    include_compositions: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        metrics = resolve_metrics(row)
        if not metrics or not metrics.get("is_finite", False):
            continue
        events = row.get("events", []) or []
        if not include_compositions:
            if len(events) != 1:
                continue
            if events[0].get("entity_type") != "rune":
                continue
        raw_vector = np.asarray(
            [coerce_feature_value(metrics.get(feature_name)) for feature_name in FEATURE_NAMES],
            dtype=float,
        )
        if not np.isfinite(raw_vector).any():
            continue
        primary_event = row.get("primary_event", {}) or {}
        records.append(
            {
                "run_id": row.get("run_id"),
                "timestamp": row.get("timestamp"),
                "program_id": row.get("program_id"),
                "output_dir": row.get("output_dir"),
                "gif_path": row.get("visual_outputs", {}).get("gif_path"),
                "event_signature": ",".join(event.get("type", "unknown") for event in events) or "unknown",
                "primary_event_type": primary_event.get("type"),
                "field_parameters": row.get("field_parameters", {}) or {},
                "primary_event": primary_event,
                "metrics": metrics,
                "raw_features": {feature_name: metrics.get(feature_name) for feature_name in FEATURE_NAMES},
                "raw_feature_vector": raw_vector,
            }
        )
    return records


def resolve_metrics(row: dict[str, Any]) -> dict[str, Any]:
    metrics = dict(row.get("metrics") or {})
    if all(feature_name in metrics for feature_name in FEATURE_NAMES):
        return metrics
    output_dir = row.get("output_dir")
    if not output_dir:
        return metrics
    summary_path = Path(output_dir) / "summary.json"
    if not summary_path.exists():
        return metrics
    try:
        summary_metrics = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return metrics
    merged = dict(summary_metrics)
    merged.update(metrics)
    return merged


def coerce_feature_value(value: Any) -> float:
    if value is None:
        return float("nan")
    return float(value)


def cluster_feature_vectors(
    raw_matrix: np.ndarray,
    random_state: int = 123,
    max_clusters: int = 8,
) -> dict[str, Any]:
    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(raw_matrix)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputed)

    if len(imputed) == 1 or np.allclose(np.std(imputed, axis=0), 0.0):
        labels = np.zeros(len(imputed), dtype=int)
        centroids = np.mean(imputed, axis=0, keepdims=True)
        coordinates = np.zeros((len(imputed), 2), dtype=float)
        return {
            "method": "kmeans",
            "selected_k": 1,
            "silhouette_score": None,
            "labels": labels,
            "centroids": centroids,
            "imputed": imputed,
            "coordinates": coordinates,
            "explained_variance_ratio": [1.0, 0.0],
        }

    best_labels: np.ndarray | None = None
    best_centroids: np.ndarray | None = None
    best_score: float | None = None
    upper_k = min(max_clusters, len(imputed) - 1)

    for n_clusters in range(2, upper_k + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
            labels = model.fit_predict(scaled)
        unique_labels = np.unique(labels)
        if len(unique_labels) < 2 or len(unique_labels) >= len(imputed):
            continue
        score = float(silhouette_score(scaled, labels))
        if best_score is None or score > best_score:
            best_score = score
            best_labels = labels
            best_centroids = scaler.inverse_transform(model.cluster_centers_)

    if best_labels is None or best_centroids is None:
        best_labels = np.zeros(len(imputed), dtype=int)
        best_centroids = np.mean(imputed, axis=0, keepdims=True)
        selected_k = 1
        best_score = None
    else:
        selected_k = int(len(np.unique(best_labels)))

    if len(imputed) >= 2:
        pca = PCA(n_components=2, random_state=random_state)
        coordinates = pca.fit_transform(scaled)
        explained_variance_ratio = [float(value) for value in pca.explained_variance_ratio_]
    else:
        coordinates = np.zeros((len(imputed), 2), dtype=float)
        explained_variance_ratio = [1.0, 0.0]

    return {
        "method": "kmeans",
        "selected_k": selected_k,
        "silhouette_score": best_score,
        "labels": best_labels,
        "centroids": best_centroids,
        "imputed": imputed,
        "coordinates": coordinates,
        "explained_variance_ratio": explained_variance_ratio,
    }


def assign_rune_ids(records: list[dict[str, Any]], clustering: dict[str, Any]) -> list[dict[str, Any]]:
    labels = np.asarray(clustering["labels"])
    coordinates = np.asarray(clustering["coordinates"])
    imputed = np.asarray(clustering["imputed"])
    label_map = {int(label): f"RUNA_{index:03d}" for index, label in enumerate(sorted(np.unique(labels)), start=1)}
    entries: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        entry = dict(record)
        entry.pop("raw_feature_vector", None)
        label = int(labels[index])
        entry["cluster_label"] = label
        entry["rune_id"] = label_map[label]
        entry["feature_vector"] = [float(value) for value in imputed[index]]
        entry["pca"] = [float(coordinates[index][0]), float(coordinates[index][1])]
        entries.append(entry)
    return entries


def summarize_clusters(run_entries: list[dict[str, Any]], centroids: np.ndarray) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in run_entries:
        grouped.setdefault(entry["rune_id"], []).append(entry)

    for rune_id in sorted(grouped.keys()):
        members = grouped[rune_id]
        cluster_label = int(members[0]["cluster_label"])
        event_counts = Counter(entry["primary_event_type"] or "unknown" for entry in members)
        payload.append(
            {
                "rune_id": rune_id,
                "cluster_label": cluster_label,
                "member_count": len(members),
                "centroid": {
                    feature_name: float(centroids[cluster_label][index]) for index, feature_name in enumerate(FEATURE_NAMES)
                },
                "examples": [entry["run_id"] for entry in members[:10]],
                "event_type_counts": dict(event_counts),
                "parameter_ranges": {
                    "field": summarize_numeric_ranges(members, "field_parameters", FIELD_PARAMETER_KEYS),
                    "event": summarize_numeric_ranges(members, "primary_event", EVENT_PARAMETER_KEYS),
                    "nonlinearities": sorted(
                        {
                            entry.get("field_parameters", {}).get("nonlinearity")
                            for entry in members
                            if entry.get("field_parameters", {}).get("nonlinearity") is not None
                        }
                    ),
                },
            }
        )
    return payload


def summarize_numeric_ranges(
    entries: list[dict[str, Any]],
    source_key: str,
    keys: list[str],
) -> dict[str, dict[str, float] | None]:
    ranges: dict[str, dict[str, float] | None] = {}
    for key in keys:
        values = []
        for entry in entries:
            value = entry.get(source_key, {}).get(key)
            if value is None:
                continue
            values.append(float(value))
        ranges[key] = {"min": float(min(values)), "max": float(max(values))} if values else None
    return ranges


def write_cluster_plot(run_entries: list[dict[str, Any]], plot_path: str | Path) -> None:
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    rune_ids = sorted({entry["rune_id"] for entry in run_entries})
    cmap = plt.get_cmap("tab10" if len(rune_ids) <= 10 else "tab20")
    for index, rune_id in enumerate(rune_ids):
        points = np.asarray([entry["pca"] for entry in run_entries if entry["rune_id"] == rune_id], dtype=float)
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=48,
            alpha=0.85,
            label=rune_id,
            color=cmap(index % cmap.N),
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Rune Clusters (PCA)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def _resolve_path(project_root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root / path
