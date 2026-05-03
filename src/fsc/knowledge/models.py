from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fsc.acoustic.models import AudioObservation


@dataclass(slots=True)
class ObservationRecord:
    observation_id: str
    timestamp: str
    source_type: str
    source_name: str
    raw_reference: str | None
    relational_table: dict[str, Any]
    structure_score: float
    novelty_score: float
    predicted_class: str
    confidence: float
    final_decision: str

    @classmethod
    def from_observation(cls, observation: AudioObservation) -> "ObservationRecord":
        if observation.translator is None:
            raise ValueError("Observation must include translator output before persistence.")
        return cls(
            observation_id=observation.metadata.observation_id,
            timestamp=observation.metadata.timestamp,
            source_type=observation.metadata.source_type,
            source_name=observation.metadata.source_name,
            raw_reference=observation.raw_reference,
            relational_table=observation.to_flat_dict(),
            structure_score=observation.translator.structure_score,
            novelty_score=observation.translator.novelty_score,
            predicted_class=observation.translator.predicted_class,
            confidence=observation.translator.confidence,
            final_decision=observation.translator.final_decision,
        )


@dataclass(slots=True)
class ProtoRuneCandidate:
    proto_rune_id: str
    creation_timestamp: str
    status: str
    modality: str
    origin_observation_ids: list[str]
    support_count: int
    recurring_sessions: list[str]
    prototype_features: dict[str, float]
    prototype_relations: dict[str, bool]
    relation_support: dict[str, int]
    mean_structure_score: float
    mean_novelty_score: float
    stability_estimate: float
    recurrence_estimate: float
    promotion_candidate: bool
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class KnownRune:
    rune_id: str
    name: str
    version: str
    status: str
    modality: str
    origin_type: str
    rune_family: str
    short_description: str
    formal_definition: str
    canonical_prototype: dict[str, Any]
    feature_ranges: dict[str, Any]
    relational_signature: dict[str, Any]
    decision_rules: dict[str, Any]
    history: dict[str, Any]
    variant_ids: list[str]
    parent_proto_rune_ids: list[str]
    usage_stats: dict[str, Any]
    functional_role: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RuneVariant:
    variant_id: str
    parent_rune_id: str
    description: str
    feature_differences: dict[str, float]
    relational_differences: dict[str, Any]
    support_count: int
    status: str


@dataclass(slots=True)
class RuneEvent:
    rune_id: str
    timestamp_start: float
    timestamp_end: float
    confidence: float
    source_context: dict[str, Any]


@dataclass(slots=True)
class ProtoFidCandidate:
    proto_fid_id: str
    fid_type: str
    component_runes: list[str]
    structural_rule: dict[str, Any]
    support_count: int
    sessions_count: int
    fid_score_mean: float
    recurrence_estimate: float
    status: str


@dataclass(slots=True)
class KnownFid:
    fid_id: str
    name: str
    version: str
    status: str
    modality: str
    origin_type: str
    fid_type: str
    components: list[str]
    structural_rule: dict[str, Any]
    compound_signature: dict[str, Any]
    decision_rules: dict[str, Any]
    history: dict[str, Any]
    semantic_roles: list[str] = field(default_factory=list)


@dataclass(slots=True)
class FidVariant:
    variant_id: str
    parent_fid_id: str
    description: str
    signature_differences: dict[str, Any]
    support_count: int
    status: str


@dataclass(slots=True)
class GrammarRule:
    rule_id: str
    name: str
    version: str
    status: str
    rule_type: str
    hard_constraint: bool
    weight: float
    lhs: list[str]
    rhs: list[str]
    constraints: dict[str, Any]
    effect: str
    notes: str = ""


@dataclass(slots=True)
class GrammarExpression:
    expression_id: str
    items: list[str]
    matched_rules: list[str]
    grammar_score: float
    status: str
    closure_state: str
    ambiguity_score: float
    hypotheses: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class SemanticCard:
    entity_id: str
    name: str
    entity_type: str
    roles_functional: list[str]
    operative_semantics: str
    visual_signature: str
    temporal_signature: str
    relevant_parameters: dict[str, Any]
    primary_effects: list[str]
    secondary_effects: list[str]
    canonical_visualization: str
    notes: str = ""
