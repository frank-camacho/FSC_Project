from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from fsc.acoustic.models import AudioObservation, continuous_feature_names, relation_feature_names
from fsc.utils.serialization import dump_json, dump_yaml, load_yaml, to_serializable, utc_now

from .models import KnownRune, ObservationRecord, ProtoRuneCandidate, RuneVariant


class DictionaryStore:
    def __init__(
        self,
        config: dict,
        project_root: str | Path,
        known_cards_dir: str | Path = "assets/runes/known",
    ) -> None:
        self.config = config
        self.project_root = Path(project_root)
        self.base_dir = self.project_root / config["dictionary"]["base_dir"]
        self.known_cards_dir = self.project_root / known_cards_dir
        self.sqlite_path = self.project_root / config["dictionary"]["sqlite_path"]
        self._ensure_dirs()
        self._init_db()

    def _ensure_dirs(self) -> None:
        for relative in [
            "runes",
            "proto_runes",
            "variants",
            "media",
            "observations",
            "fids",
            "proto_fids",
            "fid_variants",
        ]:
            (self.base_dir / relative).mkdir(parents=True, exist_ok=True)

    def _init_db(self) -> None:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.sqlite_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    observation_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    raw_reference TEXT,
                    structure_score REAL NOT NULL,
                    novelty_score REAL NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    final_decision TEXT NOT NULL,
                    relational_table_json TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def register_observation(self, observation: AudioObservation) -> ObservationRecord:
        record = ObservationRecord.from_observation(observation)
        payload_json = json.dumps(to_serializable(record.relational_table), ensure_ascii=False)
        with sqlite3.connect(self.sqlite_path) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO observations (
                    observation_id,
                    timestamp,
                    source_type,
                    source_name,
                    raw_reference,
                    structure_score,
                    novelty_score,
                    predicted_class,
                    confidence,
                    final_decision,
                    relational_table_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.observation_id,
                    record.timestamp,
                    record.source_type,
                    record.source_name,
                    record.raw_reference,
                    record.structure_score,
                    record.novelty_score,
                    record.predicted_class,
                    record.confidence,
                    record.final_decision,
                    payload_json,
                ),
            )
            connection.commit()
        dump_json(self.base_dir / "observations" / f"{record.observation_id}.json", asdict(record))
        return record

    def compare_to_known_runes(self, observation: AudioObservation) -> list[dict[str, Any]]:
        comparisons = []
        for payload in self._load_known_payloads():
            comparisons.append(
                {
                    "rune_id": payload["rune_id"],
                    "feature_distance": self._feature_distance(
                        observation,
                        payload.get("canonical_prototype", payload.get("expected_features", {})),
                    ),
                    "relation_distance": self._relation_distance(
                        observation,
                        payload.get("relational_signature", payload.get("relations_typical", {})),
                    ),
                }
            )
        return sorted(comparisons, key=lambda item: item["feature_distance"] + item["relation_distance"])

    def compare_to_proto_runes(self, observation: AudioObservation) -> list[dict[str, Any]]:
        comparisons = []
        for proto in self.load_proto_runes():
            comparisons.append(
                {
                    "proto_rune_id": proto.proto_rune_id,
                    "feature_distance": self._feature_distance_from_dict(observation_features(observation), proto.prototype_features),
                    "relation_distance": self._relation_distance_from_dict(observation_relations(observation), proto.prototype_relations),
                }
            )
        return sorted(comparisons, key=lambda item: item["feature_distance"] + item["relation_distance"])

    def create_or_update_proto_rune(self, observation: AudioObservation) -> ProtoRuneCandidate:
        proto_matches = self.compare_to_proto_runes(observation)
        cfg = self.config["dictionary"]
        if proto_matches:
            match = proto_matches[0]
            if (
                match["feature_distance"] <= cfg["proto_match_feature_distance"]
                and match["relation_distance"] <= cfg["proto_match_relation_distance"]
            ):
                proto = self._load_proto(match["proto_rune_id"])
                updated = self._update_proto(proto, observation)
                self._save_proto(updated)
                return updated

        proto_id = self._next_identifier("PR_AUD", self.base_dir / "proto_runes")
        proto = ProtoRuneCandidate(
            proto_rune_id=proto_id,
            creation_timestamp=observation.metadata.timestamp,
            status="proto_rune_candidate",
            modality="audio",
            origin_observation_ids=[observation.metadata.observation_id],
            support_count=1,
            recurring_sessions=[observation.metadata.source_name],
            prototype_features=observation_features(observation),
            prototype_relations=observation_relations(observation),
            relation_support={name: int(getattr(observation.relations, name)) for name in relation_feature_names()},
            mean_structure_score=float(observation.translator.structure_score if observation.translator else 0.0),
            mean_novelty_score=float(observation.translator.novelty_score if observation.translator else 1.0),
            stability_estimate=0.0,
            recurrence_estimate=0.0,
            promotion_candidate=False,
            notes=["Created from unmatched structured observation."],
        )
        proto.promotion_candidate = self.evaluate_promotion(proto.proto_rune_id, proto_override=proto)["promote"]
        self._save_proto(proto)
        return proto

    def update_known_rune_usage(self, rune_id: str, confidence: float) -> None:
        path = self._find_known_rune_path(rune_id)
        if path is None:
            return
        payload = load_yaml(path)
        usage = payload.setdefault("usage_stats", {})
        usage["examples_count"] = int(usage.get("examples_count", 0)) + 1
        usage["confidence_mean"] = float(
            (usage.get("confidence_mean", 0.0) * (usage["examples_count"] - 1) + confidence)
            / usage["examples_count"]
        )
        usage["last_seen"] = utc_now().isoformat()
        dump_yaml(path, payload)

    def evaluate_promotion(
        self,
        proto_rune_id: str,
        proto_override: ProtoRuneCandidate | None = None,
    ) -> dict[str, Any]:
        proto = proto_override or self._load_proto(proto_rune_id)
        cfg = self.config["dictionary"]["promotion"]
        relational_coherence = sum(proto.prototype_relations.values()) / max(len(proto.prototype_relations), 1)
        known_distances = self.compare_features_relations(proto.prototype_features, proto.prototype_relations)
        separability = known_distances[0]["relation_distance"] if known_distances else 1.0
        promote = all(
            [
                proto.support_count >= cfg["min_support_count"],
                proto.recurrence_estimate >= cfg["recurrence_threshold"],
                proto.mean_structure_score >= cfg["structure_threshold"],
                proto.stability_estimate <= cfg["max_intra_cluster_dispersion"],
                relational_coherence >= cfg["min_relational_coherence"],
                separability >= cfg["separability_threshold"],
            ]
        )
        return {
            "promote": promote,
            "relational_coherence": relational_coherence,
            "separability": separability,
        }

    def promote_proto_rune(self, proto_rune_id: str, new_rune_metadata: dict[str, Any]) -> KnownRune:
        proto = self._load_proto(proto_rune_id)
        rune_id = new_rune_metadata.get("rune_id") or self._next_known_rune_id(new_rune_metadata.get("name", "NEW"))
        payload = KnownRune(
            rune_id=rune_id,
            name=new_rune_metadata.get("name", rune_id),
            version=new_rune_metadata.get("version", "1.0"),
            status="validated_rune",
            modality="audio",
            origin_type=new_rune_metadata.get("origin_type", "hybrid"),
            rune_family=new_rune_metadata.get("rune_family", "emergent"),
            short_description=new_rune_metadata.get("short_description", "Promoted from proto-rune."),
            formal_definition=new_rune_metadata.get("formal_definition", "Structured acoustic pattern promoted from proto-rune."),
            canonical_prototype=proto.prototype_features,
            feature_ranges={name: {"center": value} for name, value in proto.prototype_features.items()},
            relational_signature=proto.prototype_relations,
            decision_rules=new_rune_metadata.get("decision_rules", {}),
            history={
                "first_seen": proto.creation_timestamp,
                "last_updated": utc_now().isoformat(),
                "promotion_history": [f"Promoted from {proto_rune_id}"],
                "validation_notes": new_rune_metadata.get("validation_notes", []),
            },
            variant_ids=[],
            parent_proto_rune_ids=[proto_rune_id],
            usage_stats={"examples_count": proto.support_count, "sessions_count": len(proto.recurring_sessions)},
            functional_role=new_rune_metadata.get("functional_role", []),
        )
        dump_yaml(self.base_dir / "runes" / f"{rune_id}.yaml", asdict(payload))
        proto.status = "validated_rune"
        proto.promotion_candidate = True
        proto.notes.append(f"Promoted to {rune_id}.")
        self._save_proto(proto)
        return payload

    def create_variant(
        self,
        parent_rune_id: str,
        proto_rune_id: str | None = None,
        observation: AudioObservation | None = None,
    ) -> RuneVariant:
        if proto_rune_id is None and observation is None:
            raise ValueError("create_variant requires a proto_rune_id or observation.")
        parent_path = self._find_known_rune_path(parent_rune_id)
        if parent_path is None:
            raise FileNotFoundError(f"Unknown parent rune: {parent_rune_id}")
        parent_payload = load_yaml(parent_path)
        if proto_rune_id is not None:
            proto = self._load_proto(proto_rune_id)
            feature_source = proto.prototype_features
            relation_source = proto.prototype_relations
            support_count = proto.support_count
        else:
            assert observation is not None
            feature_source = observation_features(observation)
            relation_source = observation_relations(observation)
            support_count = 1
        variant_id = self._next_identifier(f"RV_{parent_rune_id}", self.base_dir / "variants")
        parent_features = parent_payload.get("canonical_prototype", {})
        feature_differences = {
            name: float(feature_source.get(name, 0.0)) - float(parent_features.get(name, 0.0))
            for name in continuous_feature_names()
        }
        relational_differences = {
            name: {"parent": bool(parent_payload.get("relational_signature", {}).get(name, False)), "candidate": bool(value)}
            for name, value in relation_source.items()
            if bool(parent_payload.get("relational_signature", {}).get(name, False)) != bool(value)
        }
        variant = RuneVariant(
            variant_id=variant_id,
            parent_rune_id=parent_rune_id,
            description="Variant derived from proto-rune/observation with moderate feature drift.",
            feature_differences=feature_differences,
            relational_differences=relational_differences,
            support_count=support_count,
            status="active_variant",
        )
        dump_yaml(self.base_dir / "variants" / f"{variant_id}.yaml", asdict(variant))
        return variant

    def deprecate_rune(self, rune_id: str) -> None:
        path = self._find_known_rune_path(rune_id)
        if path is None:
            raise FileNotFoundError(f"Rune {rune_id} not found.")
        payload = load_yaml(path)
        payload["status"] = "deprecated"
        payload.setdefault("history", {}).setdefault("promotion_history", []).append("Deprecated.")
        dump_yaml(path, payload)

    def list_dictionary_status(self) -> dict[str, Any]:
        total_runes = len(list((self.base_dir / "runes").glob("*.yaml"))) + len(list(self.known_cards_dir.glob("*.yaml")))
        total_proto = len(list((self.base_dir / "proto_runes").glob("*.yaml")))
        total_variants = len(list((self.base_dir / "variants").glob("*.yaml")))
        with sqlite3.connect(self.sqlite_path) as connection:
            observations = connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        promotion_rate = total_runes / max(total_proto + total_runes, 1)
        return {
            "total_runes": total_runes,
            "total_proto_runes": total_proto,
            "total_variants": total_variants,
            "total_observations": observations,
            "promotion_rate": promotion_rate,
        }

    def export_rune_card(self, rune_id: str, output_path: str | Path | None = None) -> Path:
        source = self._find_known_rune_path(rune_id)
        if source is None:
            raise FileNotFoundError(f"Rune {rune_id} not found.")
        if output_path is None:
            return source
        payload = load_yaml(source)
        output_path = Path(output_path)
        dump_yaml(output_path, payload)
        return output_path

    def compare_features_relations(
        self,
        feature_values: dict[str, float],
        relation_values: dict[str, bool],
    ) -> list[dict[str, float]]:
        comparisons = []
        for payload in self._load_known_payloads():
            feature_distance = self._feature_distance_from_dict(
                feature_values,
                payload.get("canonical_prototype", payload.get("expected_features", {})),
            )
            relation_distance = self._relation_distance_from_dict(
                relation_values,
                payload.get("relational_signature", payload.get("relations_typical", {})),
            )
            comparisons.append(
                {
                    "rune_id": payload["rune_id"],
                    "feature_distance": feature_distance,
                    "relation_distance": relation_distance,
                }
            )
        return sorted(comparisons, key=lambda item: item["feature_distance"] + item["relation_distance"])

    def load_proto_runes(self) -> list[ProtoRuneCandidate]:
        proto_runes = []
        for path in sorted((self.base_dir / "proto_runes").glob("*.yaml")):
            payload = load_yaml(path)
            if payload:
                proto_runes.append(ProtoRuneCandidate(**payload))
        return proto_runes

    def _load_proto(self, proto_rune_id: str) -> ProtoRuneCandidate:
        payload = load_yaml(self.base_dir / "proto_runes" / f"{proto_rune_id}.yaml")
        return ProtoRuneCandidate(**payload)

    def _save_proto(self, proto: ProtoRuneCandidate) -> None:
        dump_yaml(self.base_dir / "proto_runes" / f"{proto.proto_rune_id}.yaml", asdict(proto))

    def _update_proto(self, proto: ProtoRuneCandidate, observation: AudioObservation) -> ProtoRuneCandidate:
        count = proto.support_count
        proto.support_count += 1
        proto.origin_observation_ids.append(observation.metadata.observation_id)
        if observation.metadata.source_name not in proto.recurring_sessions:
            proto.recurring_sessions.append(observation.metadata.source_name)
        proto.mean_structure_score = (
            proto.mean_structure_score * count + (observation.translator.structure_score if observation.translator else 0.0)
        ) / proto.support_count
        proto.mean_novelty_score = (
            proto.mean_novelty_score * count + (observation.translator.novelty_score if observation.translator else 1.0)
        ) / proto.support_count
        feature_values = observation_features(observation)
        for name in continuous_feature_names():
            proto.prototype_features[name] = (
                proto.prototype_features[name] * count + feature_values[name]
            ) / proto.support_count
        for name in relation_feature_names():
            proto.relation_support[name] = proto.relation_support.get(name, 0) + int(getattr(observation.relations, name))
            proto.prototype_relations[name] = proto.relation_support[name] >= math.ceil(proto.support_count / 2)
        proto.recurrence_estimate = len(proto.recurring_sessions) / max(proto.support_count, 1)
        proto.stability_estimate = float(np.mean(np.abs(list(proto.prototype_features.values())))) / max(proto.support_count, 1)
        assessment = self.evaluate_promotion(proto.proto_rune_id, proto_override=proto)
        proto.promotion_candidate = assessment["promote"]
        if proto.promotion_candidate:
            proto.status = "proto_rune_recurrent"
        return proto

    def _load_known_payloads(self) -> list[dict[str, Any]]:
        payloads = []
        for base in [self.known_cards_dir, self.base_dir / "runes"]:
            for path in sorted(base.glob("*.yaml")):
                payload = load_yaml(path)
                if payload:
                    payloads.append(payload)
        return payloads

    def _find_known_rune_path(self, rune_id: str) -> Path | None:
        for base in [self.base_dir / "runes", self.known_cards_dir]:
            candidate = base / f"{rune_id}.yaml"
            if candidate.exists():
                return candidate
        return None

    def _feature_distance(self, observation: AudioObservation, target: dict[str, Any]) -> float:
        return self._feature_distance_from_dict(observation_features(observation), target)

    def _feature_distance_from_dict(self, feature_values: dict[str, float], target: dict[str, Any]) -> float:
        shared = [name for name in continuous_feature_names() if name in target and isinstance(target[name], (int, float))]
        if not shared:
            return 10.0
        observed = np.asarray([feature_values[name] for name in shared], dtype=float)
        reference = np.asarray([float(target[name]) for name in shared], dtype=float)
        return float(np.linalg.norm(observed - reference) / max(len(shared), 1))

    def _relation_distance(self, observation: AudioObservation, target: dict[str, Any]) -> float:
        return self._relation_distance_from_dict(observation_relations(observation), target)

    def _relation_distance_from_dict(self, relation_values: dict[str, bool], target: dict[str, Any]) -> float:
        shared = [name for name in relation_feature_names() if name in target]
        if not shared:
            return 1.0
        mismatches = sum(int(bool(relation_values[name]) != bool(target[name])) for name in shared)
        return float(mismatches / len(shared))

    def _next_identifier(self, prefix: str, directory: Path) -> str:
        existing = sorted(directory.glob(f"{prefix}_*.yaml"))
        next_index = len(existing) + 1
        return f"{prefix}_{next_index:04d}"

    def _next_known_rune_id(self, stem: str) -> str:
        normalized = "".join(ch for ch in stem.upper() if ch.isalnum())[:8] or "NEW"
        return f"R_AUD_{normalized}_V1"


def observation_features(observation: AudioObservation) -> dict[str, float]:
    return {name: float(getattr(observation.continuous, name)) for name in continuous_feature_names()}


def observation_relations(observation: AudioObservation) -> dict[str, bool]:
    return {name: bool(getattr(observation.relations, name)) for name in relation_feature_names()}
