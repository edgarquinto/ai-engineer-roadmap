from pathlib import Path

import pandas as pd
import pytest

from sim_screening import load_candidate_runs, screen_candidate_runs


def test_load_candidate_runs_valid(tmp_path: Path) -> None:
    csv_file = tmp_path / "candidates.csv"
    csv_file.write_text(
        "run_id,mesh_size_mm,load_kn,material\n"
        "SIM-015,1.5,35.0,Al6061-T6\n"
        "SIM-016,2.0,45.0,4140-Steel\n",
        encoding="utf-8",
    )

    df = load_candidate_runs(csv_file)

    assert len(df) == 2
    assert list(df["run_id"]) == ["SIM-015", "SIM-016"]
    assert df.loc[0, "mesh_size_mm"] == pytest.approx(1.5)
    assert df.loc[1, "load_kn"] == pytest.approx(45.0)


def test_load_candidate_runs_missing_columns_raises(tmp_path: Path) -> None:
    csv_file = tmp_path / "missing_cols.csv"
    csv_file.write_text(
        "run_id,mesh_size_mm,load_kn\nSIM-015,1.5,35.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing required candidate columns"):
        load_candidate_runs(csv_file)


def test_load_candidate_runs_non_positive_values_raises(tmp_path: Path) -> None:
    csv_file = tmp_path / "bad_load.csv"
    csv_file.write_text(
        "run_id,mesh_size_mm,load_kn,material\nSIM-015,1.5,0.0,Al6061-T6\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="load_kn must be positive"):
        load_candidate_runs(csv_file)


def test_screen_candidate_runs_flags_expected_candidates() -> None:
    df = pd.DataFrame(
        {
            "run_id": ["SIM-015", "SIM-016", "SIM-017"],
            "mesh_size_mm": [1.5, 4.0, 2.0],
            "load_kn": [30.0, 60.0, 40.0],
            "material": ["Al6061-T6", "4140-Steel", "Al6061-T6"],
            "has_bc_verified": [True, True, False],
            "notes": ["OK", "Check fillet", "Pending fixture sign-off"],
        }
    )

    summary = screen_candidate_runs(
        df, coarse_mesh_threshold_mm=3.0, high_load_threshold_kn=50.0
    )

    assert "flagged 2 of 3 candidate runs" in summary
    assert "SIM-015" not in summary
    assert "SIM-016" in summary
    assert "coarse mesh (4.0 mm)" in summary
    assert "high load (60.0 kN)" in summary
    assert "Check fillet" in summary
    assert "SIM-017" in summary
    assert "BCs not verified" in summary


def test_screen_candidate_runs_all_pass_and_empty() -> None:
    passing_df = pd.DataFrame(
        {
            "run_id": ["SIM-015"],
            "mesh_size_mm": [1.5],
            "load_kn": [30.0],
            "material": ["Al6061-T6"],
            "has_bc_verified": [True],
        }
    )
    empty_df = pd.DataFrame(columns=["run_id", "mesh_size_mm", "load_kn", "material"])

    assert (
        screen_candidate_runs(passing_df)
        == "All 1 candidate runs passed basic pre-run screening thresholds."
    )
    assert (
        screen_candidate_runs(empty_df)
        == "No candidate runs provided for pre-run screening."
    )
