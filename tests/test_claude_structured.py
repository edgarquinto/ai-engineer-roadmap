from pathlib import Path

from claude_structured import PreRunDecision, save_model_json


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
