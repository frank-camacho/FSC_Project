from __future__ import annotations

from pathlib import Path
from typing import Any

from fsc.utils.serialization import load_yaml

from .models import GrammarExpression, GrammarRule, KnownFid, RuneEvent


RUNE_FUNCTIONAL_TYPES = {
    "R_IMP": ["INIT", "SIGNAL"],
    "R_SUS": ["STAB", "HOLD"],
    "R_DBL": ["MARK", "INIT2"],
    "R_ASC": ["TRANS", "BUILD"],
    "R_OSC": ["MOD", "DYN"],
}


class GrammarEngine:
    def __init__(self, config: dict, project_root: str | Path, rules_dir: str | Path = "assets/grammar/rules") -> None:
        self.config = config
        self.project_root = Path(project_root)
        self.rules_dir = self.project_root / rules_dir
        self.rules = self._load_rules()

    def _load_rules(self) -> list[GrammarRule]:
        rules = []
        for path in sorted(self.rules_dir.glob("*.yaml")):
            payload = load_yaml(path)
            if payload:
                rules.append(GrammarRule(**payload))
        return rules

    def validate(
        self,
        rune_events: list[RuneEvent],
        recognized_fids: list[KnownFid] | None = None,
    ) -> GrammarExpression:
        recognized_fids = recognized_fids or []
        if not rune_events and not recognized_fids:
            return GrammarExpression(
                expression_id="EXPR_EMPTY",
                items=[],
                matched_rules=[],
                grammar_score=0.0,
                status="illegible",
                closure_state="open",
                ambiguity_score=0.0,
                hypotheses=[],
            )

        ordered = sorted(rune_events, key=lambda item: item.timestamp_start)
        items = [event.rune_id for event in ordered]
        hypotheses = self._build_hypotheses(ordered)
        best = max(hypotheses, key=lambda hyp: hyp["grammar_score"])
        ambiguity_score = self._ambiguity_score(hypotheses)
        status = best["status"]
        if ambiguity_score <= self.config["grammar"]["ambiguous_margin"] and len(hypotheses) > 1:
            status = "ambiguous"
        return GrammarExpression(
            expression_id=f"EXPR_{len(items):04d}",
            items=items,
            matched_rules=best["matched_rules"],
            grammar_score=best["grammar_score"],
            status=status,
            closure_state=best["closure_state"],
            ambiguity_score=ambiguity_score,
            hypotheses=hypotheses,
        )

    def _build_hypotheses(self, events: list[RuneEvent]) -> list[dict[str, Any]]:
        default = self._evaluate_hypothesis(events, mode="best_effort")
        hypotheses = [default]
        if any(self._pair_relation(events[i], events[i + 1]) == "overlaps" for i in range(len(events) - 1)):
            hypotheses.append(self._evaluate_hypothesis(events, mode="prefer_simultaneous"))
        return hypotheses

    def _evaluate_hypothesis(self, events: list[RuneEvent], mode: str) -> dict[str, Any]:
        matched_rules: list[str] = []
        sequence_hits = 0.0
        temporal_hits = 0.0
        hard_fail = False
        pair_count = max(len(events) - 1, 1)
        for first, second in zip(events, events[1:]):
            relation = self._pair_relation(first, second)
            pair_rules = self._applicable_rules(first.rune_id, second.rune_id, relation, mode)
            if pair_rules:
                matched_rules.extend(rule.rule_id for rule in pair_rules)
                sequence_hits += sum(rule.weight for rule in pair_rules) / max(len(pair_rules), 1)
                temporal_hits += 1.0
            else:
                temporal_hits += 0.25 if relation == "overlaps" else 0.0
                if relation == "sequence":
                    hard_fail = True
        gs = min(1.0, sequence_hits / pair_count)
        gt = min(1.0, temporal_hits / pair_count)
        closure_state = self._closure_state(events)
        gc = 1.0 if closure_state == "closed" else 0.3
        gh = 1.0 if len(events) >= 2 else 0.6
        weights = self.config["grammar"]["weights"]
        total = sum(weights.values()) or 1.0
        grammar_score = (
            weights["sequence"] * gs
            + weights["temporal"] * gt
            + weights["closure"] * gc
            + weights["hierarchy"] * gh
        ) / total
        if hard_fail and grammar_score < 0.5:
            status = "malformed"
        elif grammar_score >= 0.7:
            status = "well_formed"
        elif grammar_score >= 0.45:
            status = "weakly_formed"
        else:
            status = "malformed"
        return {
            "mode": mode,
            "matched_rules": matched_rules,
            "grammar_score": grammar_score,
            "closure_state": closure_state,
            "status": status,
        }

    def _pair_relation(self, first: RuneEvent, second: RuneEvent) -> str:
        overlap = min(first.timestamp_end, second.timestamp_end) - max(first.timestamp_start, second.timestamp_start)
        if overlap > 0:
            return "overlaps"
        if second.timestamp_start >= first.timestamp_end:
            return "sequence"
        return "ambiguous"

    def _applicable_rules(self, lhs_rune: str, rhs_rune: str, relation: str, mode: str) -> list[GrammarRule]:
        lhs_types = RUNE_FUNCTIONAL_TYPES.get(lhs_rune, [])
        rhs_types = RUNE_FUNCTIONAL_TYPES.get(rhs_rune, [])
        candidates = []
        for rule in self.rules:
            if rule.rule_type == "sequence" and relation != "sequence":
                continue
            if rule.rule_type == "simultaneity" and relation != "overlaps":
                continue
            if rule.rule_type == "transformation" and lhs_rune == "R_ASC" and rhs_rune == "R_OSC":
                candidates.append(rule)
                continue
            if any(item in lhs_types for item in rule.lhs) and any(item in rhs_types for item in rule.rhs):
                candidates.append(rule)
        if mode == "prefer_simultaneous":
            return [rule for rule in candidates if rule.rule_type in {"simultaneity", "grouping"}] or candidates
        return candidates

    def _closure_state(self, events: list[RuneEvent]) -> str:
        if not events:
            return "open"
        final_types = RUNE_FUNCTIONAL_TYPES.get(events[-1].rune_id, [])
        if "STAB" in final_types or "HOLD" in final_types:
            return "closed"
        if len(events) >= 2 and (events[-2].rune_id, events[-1].rune_id) == ("R_IMP", "R_SUS"):
            return "closed"
        return "open"

    def _ambiguity_score(self, hypotheses: list[dict[str, Any]]) -> float:
        if len(hypotheses) <= 1:
            return 1.0
        scores = sorted((hyp["grammar_score"] for hyp in hypotheses), reverse=True)
        return max(0.0, scores[0] - scores[1])
