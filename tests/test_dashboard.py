from __future__ import annotations

import time
from pathlib import Path

from fsc.arithmetic.calculator import build_result_dictionary
from fsc.arithmetic.service import run_flux_computation_trace
from fsc.dashboard.state import DashboardState


PROJECT_ROOT = Path("C:/FSC_Project")


def test_flux_computation_trace_supports_four_operations() -> None:
    dictionary_path = "outputs/test_dashboard_result_dictionary_suite.json"
    calibration_summary_path = "outputs/test_dashboard_calibration_summary_suite.json"
    build_result_dictionary(
        PROJECT_ROOT,
        repeats=1,
        dictionary_path=dictionary_path,
        calibration_summary_path=calibration_summary_path,
        save_visuals=False,
    )
    for expression, expected in [("2+3", 5), ("4-1", 3), ("3*2", 6), ("6/3", 2)]:
        trace = run_flux_computation_trace(
            PROJECT_ROOT,
            expression,
            dictionary_path=dictionary_path,
            auto_calibrate=False,
            save_visuals=False,
        )
        assert trace["final_result"]["predicted_value"] == expected
        assert trace["final_result"]["matches"] is True


def test_dashboard_state_runs_background_calculation() -> None:
    dictionary_path = "outputs/test_dashboard_result_dictionary_suite.json"
    state = DashboardState(PROJECT_ROOT, dictionary_path=dictionary_path)
    response = state.start_calculation("3*2")
    assert response["ok"] is True

    deadline = time.time() + 30.0
    snapshot = state.snapshot()
    while time.time() < deadline and snapshot["calculation"]["status"] not in {"completed", "error"}:
        time.sleep(0.2)
        snapshot = state.snapshot()

    assert snapshot["calculation"]["status"] == "completed"
    assert snapshot["calculation"]["final_summary"]["final_result"]["matches"] is True
