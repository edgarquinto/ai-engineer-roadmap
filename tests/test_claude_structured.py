from pathlib import Path

import pandas as pd

import claude_structured
from claude_structured import PreRunDecision, save_model_json, screen_candidate_runs_df


def test_screen_candidate_runs_df_passes_flagged_summary(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def fake_evaluate_pre_run(setup_description: str) -> PreRunDecision:
        captured["setup"] = setup_description
        return PreRunDecision(
            ready_to_run=False,
            checks_to_verify=[
                "Verify BCs on SIM-017 and refine coarse mesh on SIM-016"
            ],
            suggested_adjustments=["Tighten local mesh around fillet before batch run"],
            rationale="Flagged candidate runs need setup checks before solver submission.",
        )

    monkeypatch.setattr(claude_structured, "evaluate_pre_run", fake_evaluate_pre_run)

    df = pd.DataFrame(
        {
            "run_id": ["SIM-015", "SIM-016", "SIM-017"],
            "mesh_size_mm": [1.5, 4.0, 2.0],
            "load_kn": [30.0, 60.0, 40.0],
            "material": ["Al6061-T6", "4140-Steel", "Al6061-T6"],
            "has_bc_verified": [True, True, False],
        }
    )

    decision = screen_candidate_runs_df(
        df,
        coarse_mesh_threshold_mm=3.0,
        high_load_threshold_kn=50.0,
        extra_notes="Check mounting fixture constraints.",
    )

    assert decision.ready_to_run is False
    assert "SIM-016" in captured["setup"]
    assert "SIM-017" in captured["setup"]
    assert "SIM-015" not in captured["setup"]
    assert "Check mounting fixture constraints." in captured["setup"]


def test_save_model_json_writes_valid_json(tmp_path: Path) -> None:
    model = PreRunDecision(
        ready_to_run=True,
        checks_to_verify=["Confirm fixed support constraints on mounting holes"],
        suggested_adjustments=["Run a local mesh refinement check near the fillet"],
        rationale="Setup parameters and boundary conditions are clear.",
    )
    target_file = tmp_path / "nested" / "sim_010_pre_run.json"

    saved_path = save_model_json(model, target_file)

    assert saved_path == target_file
    assert saved_path.exists()

    reloaded = PreRunDecision.model_validate_json(
        saved_path.read_text(encoding="utf-8")
    )
    assert reloaded == model
