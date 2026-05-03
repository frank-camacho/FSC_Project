from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fsc.utils.serialization import dump_yaml, load_yaml

from .models import KnownFid, ProtoFidCandidate, RuneEvent


class FidDetector:
    def __init__(
        self,
        config: dict,
        project_root: str | Path,
        fid_cards_dir: str | Path = "assets/fids/known",
    ) -> None:
        self.config = config
        self.project_root = Path(project_root)
        self.fid_cards_dir = self.project_root / fid_cards_dir
        self.proto_dir = self.project_root / self.config["dictionary"]["base_dir"] / "proto_fids"
        self.known_dir = self.project_root / self.config["dictionary"]["base_dir"] / "fids"
        self.proto_dir.mkdir(parents=True, exist_ok=True)
        self.known_dir.mkdir(parents=True, exist_ok=True)
        self.patterns = [
            {
                "fid_id": "F_AUD_0001",
                "name": "F_IMP_SUS",
                "fid_type": "sequential",
                "components": ["R_IMP", "R_SUS"],
                "relation": "precedes",
            },
            {
                "fid_id": "F_AUD_0002",
                "name": "F_ASC_OSC",
                "fid_type": "transitional",
                "components": ["R_ASC", "R_OSC"],
                "relation": "transforms_into",
            },
            {
                "fid_id": "F_AUD_0003",
                "name": "F_SUS_OSC",
                "fid_type": "simultaneous",
                "components": ["R_SUS", "R_OSC"],
                "relation": "overlaps",
            },
            {
                "fid_id": "F_AUD_0004",
                "name": "F_DBL_DBL",
                "fid_type": "sequential",
                "components": ["R_DBL", "R_DBL"],
                "relation": "precedes",
            },
        ]

    def process_events(self, rune_events: list[RuneEvent]) -> dict[str, Any]:
        candidates = self.detect_candidates(rune_events)
        recognized = self.recognize_known(candidates)
        for candidate in candidates:
            self._create_or_update_proto(candidate)
        return {"candidates": candidates, "recognized": recognized}

    def detect_candidates(self, rune_events: list[RuneEvent]) -> list[dict[str, Any]]:
        events = sorted(rune_events, key=lambda item: item.timestamp_start)
        sequential_gap = self.config["fids"]["sequential_gap_ms"] / 1000.0
        overlap_tolerance = self.config["fids"]["overlap_tolerance_ms"] / 1000.0
        candidates: list[dict[str, Any]] = []
        for i, first in enumerate(events):
            for second in events[i + 1 :]:
                gap = second.timestamp_start - first.timestamp_end
                overlap = min(first.timestamp_end, second.timestamp_end) - max(first.timestamp_start, second.timestamp_start)
                for pattern in self.patterns:
                    if [first.rune_id, second.rune_id] != pattern["components"]:
                        continue
                    relation_ok = False
                    temporal_score = 0.0
                    if pattern["relation"] in {"precedes", "transforms_into"} and 0 <= gap <= sequential_gap:
                        relation_ok = True
                        temporal_score = max(0.0, 1.0 - gap / max(sequential_gap, 1e-6))
                    elif pattern["relation"] == "overlaps" and overlap >= -overlap_tolerance:
                        relation_ok = True
                        temporal_score = min(1.0, max(overlap, 0.0) / max(overlap_tolerance, 1e-6) + 0.5)
                    if not relation_ok:
                        continue
                    fid_score = self.compute_fid_score(first, second, temporal_score)
                    candidates.append(
                        {
                            "pattern": pattern,
                            "events": [first, second],
                            "fid_score": fid_score,
                            "structural_rule": {
                                "relation": pattern["relation"],
                                "max_gap": sequential_gap,
                                "observed_gap": gap,
                                "overlap": overlap,
                            },
                        }
                    )
        return candidates

    def compute_fid_score(self, first: RuneEvent, second: RuneEvent, temporal_score: float) -> float:
        weights = self.config["fids"]["score_weights"]
        relational = 1.0
        statistical = (first.confidence + second.confidence) / 2.0
        recurrence = 0.2
        total = sum(weights.values()) or 1.0
        return (
            weights["temporal"] * temporal_score
            + weights["relational"] * relational
            + weights["statistical"] * statistical
            + weights["recurrence"] * recurrence
        ) / total

    def recognize_known(self, candidates: list[dict[str, Any]]) -> list[KnownFid]:
        known_payloads = []
        for base in [self.fid_cards_dir, self.known_dir]:
            for path in sorted(base.glob("*.yaml")):
                payload = load_yaml(path)
                if payload:
                    known_payloads.append(payload)
        recognized: list[KnownFid] = []
        for candidate in candidates:
            pattern = candidate["pattern"]
            for payload in known_payloads:
                if (
                    payload.get("fid_id") == pattern["fid_id"]
                    and payload.get("components") == pattern["components"]
                    and candidate["fid_score"] >= self.config["fids"]["recognition_threshold"]
                ):
                    recognized.append(KnownFid(**payload))
        return recognized

    def _create_or_update_proto(self, candidate: dict[str, Any]) -> ProtoFidCandidate:
        pattern = candidate["pattern"]
        existing = self._find_proto(pattern["components"], pattern["relation"])
        if existing is None:
            proto = ProtoFidCandidate(
                proto_fid_id=self._next_proto_id(),
                fid_type=pattern["fid_type"],
                component_runes=pattern["components"],
                structural_rule=candidate["structural_rule"],
                support_count=1,
                sessions_count=1,
                fid_score_mean=candidate["fid_score"],
                recurrence_estimate=0.0,
                status="proto_fid_candidate",
            )
        else:
            proto = existing
            count = proto.support_count
            proto.support_count += 1
            proto.fid_score_mean = (proto.fid_score_mean * count + candidate["fid_score"]) / proto.support_count
            proto.recurrence_estimate = min(1.0, proto.support_count / 10.0)
            if proto.fid_score_mean >= self.config["fids"]["recognition_threshold"]:
                proto.status = "proto_fid_recurrent"
        dump_yaml(self.proto_dir / f"{proto.proto_fid_id}.yaml", asdict(proto))
        return proto

    def _find_proto(self, components: list[str], relation: str) -> ProtoFidCandidate | None:
        for path in sorted(self.proto_dir.glob("*.yaml")):
            payload = load_yaml(path)
            if not payload:
                continue
            if payload.get("component_runes") == components and payload.get("structural_rule", {}).get("relation") == relation:
                return ProtoFidCandidate(**payload)
        return None

    def _next_proto_id(self) -> str:
        existing = list(self.proto_dir.glob("PF_AUD_*.yaml"))
        return f"PF_AUD_{len(existing) + 1:04d}"
