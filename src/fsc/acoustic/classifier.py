from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .models import AudioObservation, continuous_feature_names


def _build_estimator(model_cfg: dict) -> Any:
    algorithm = model_cfg["algorithm"]
    if algorithm == "svm":
        return SVC(probability=True, kernel="rbf", random_state=model_cfg["random_state"])
    if algorithm == "gradient_boosting":
        return GradientBoostingClassifier(random_state=model_cfg["random_state"])
    if algorithm == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            random_state=model_cfg["random_state"],
            max_iter=500,
        )
    return RandomForestClassifier(
        n_estimators=model_cfg["n_estimators"],
        max_depth=model_cfg["max_depth"],
        random_state=model_cfg["random_state"],
    )


@dataclass(slots=True)
class PredictionResult:
    predicted_class: str
    confidence: float
    distance: float
    novelty_score: float


class RuneClassifier:
    def __init__(self, config: dict):
        self.config = config
        self.pipeline: Pipeline | None = None
        self.class_centroids: dict[str, np.ndarray] = {}
        self.feature_names = continuous_feature_names()

    def fit(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        labeled_rows = [row for row in rows if row.get("known_label")]
        if not labeled_rows:
            raise ValueError("No labeled rows found in processed dataset.")
        x = np.asarray([[row[name] for name in self.feature_names] for row in labeled_rows], dtype=float)
        y = np.asarray([row["known_label"] for row in labeled_rows])
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=self.config["model"]["test_size"],
            random_state=self.config["model"]["random_state"],
            stratify=y if len(set(y)) > 1 else None,
        )
        estimator = _build_estimator(self.config["model"])
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )
        self.pipeline.fit(x_train, y_train)
        self.class_centroids = self._compute_centroids(x_train, y_train)
        report = classification_report(y_test, self.pipeline.predict(x_test), output_dict=True, zero_division=0)
        return report

    def _compute_centroids(self, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        if self.pipeline is None:
            return {}
        scaler: StandardScaler = self.pipeline.named_steps["scaler"]
        scaled = scaler.transform(x)
        centroids: dict[str, np.ndarray] = {}
        for label in sorted(set(y.tolist())):
            centroids[label] = np.mean(scaled[y == label], axis=0)
        return centroids

    def predict(self, observation: AudioObservation) -> PredictionResult:
        if self.pipeline is None:
            return PredictionResult(predicted_class="unknown", confidence=0.0, distance=1.0, novelty_score=1.0)
        vector = observation.feature_vector().reshape(1, -1)
        predicted = str(self.pipeline.predict(vector)[0])
        model = self.pipeline.named_steps["model"]
        if hasattr(model, "predict_proba"):
            probabilities = self.pipeline.predict_proba(vector)[0]
            confidence = float(np.max(probabilities))
        elif hasattr(model, "decision_function"):
            decisions = np.atleast_1d(self.pipeline.decision_function(vector))
            confidence = float(1.0 / (1.0 + np.exp(-np.max(decisions))))
        else:
            confidence = 0.5
        distance = self.distance_to_known(observation)
        novelty = float(distance / (distance + self.config["scores"]["novelty_distance_scale"]))
        return PredictionResult(
            predicted_class=predicted,
            confidence=confidence,
            distance=distance,
            novelty_score=novelty,
        )

    def distance_to_known(self, observation: AudioObservation) -> float:
        if self.pipeline is None or not self.class_centroids:
            return 1.0
        scaler: StandardScaler = self.pipeline.named_steps["scaler"]
        vector = scaler.transform(observation.feature_vector().reshape(1, -1))[0]
        distances = [float(np.linalg.norm(vector - centroid)) for centroid in self.class_centroids.values()]
        return min(distances) if distances else 1.0

    def save(self, path: str | Path) -> None:
        if self.pipeline is None:
            raise ValueError("Cannot save an unfitted model.")
        payload = {
            "pipeline": self.pipeline,
            "class_centroids": self.class_centroids,
            "feature_names": self.feature_names,
            "config": self.config["model"],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str | Path, config: dict) -> "RuneClassifier":
        bundle = joblib.load(path)
        instance = cls(config=config)
        instance.pipeline = bundle["pipeline"]
        instance.class_centroids = bundle.get("class_centroids", {})
        instance.feature_names = bundle.get("feature_names", continuous_feature_names())
        return instance
