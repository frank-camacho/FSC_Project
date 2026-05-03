from __future__ import annotations

from pathlib import Path

from fsc.dashboard.state import DashboardState
from fsc.integration.kaios import parse_intent
from fsc.integration.phantasm import PhantasmService


PROJECT_ROOT = Path("C:/FSC_Project")


def test_kaios_parser_detects_calculation() -> None:
    intent = parse_intent("calcula 2+3")
    assert intent.name == "calculate"
    assert intent.payload["expression"] == "2+3"


def test_phantasm_service_runs_phi_text() -> None:
    service = PhantasmService(PROJECT_ROOT)
    result = service.run_phi_text(
        "\n".join(
            [
                "MOV r0, 2",
                "MOV r1, 3",
                "ADD r2, r0, r1",
                "ASSERT_EQ r2, 5",
                "HALT",
            ]
        ),
        steps=20,
    )
    assert result["ok"] is True
    assert result["registers"]["r2"] == 5.0


def test_dashboard_state_accepts_assistant_status_query() -> None:
    state = DashboardState(PROJECT_ROOT)
    result = state.assistant_query("estado")
    assert result["ok"] is True
    assert result["reply"]["intent"] == "status"
