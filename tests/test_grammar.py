from __future__ import annotations

from fsc.config import load_config
from fsc.knowledge.grammar import GrammarEngine
from fsc.knowledge.models import RuneEvent


def test_init_to_stab_closes_expression() -> None:
    config = load_config("C:/FSC_Project/config.yaml")
    grammar = GrammarEngine(config, "C:/FSC_Project")
    events = [
        RuneEvent("R_IMP", 0.0, 0.1, 0.9, {}),
        RuneEvent("R_SUS", 0.2, 0.8, 0.85, {}),
    ]
    expression = grammar.validate(events)
    assert expression.closure_state == "closed"
    assert expression.status in {"well_formed", "weakly_formed"}
    assert expression.grammar_score > 0.45
