from pathlib import Path

import pandas as pd
import pytest

from sim_results import load_stress_results, summarize_flagged_runs


def test_load_stress_results_computes_safety_factor(tmp_path: Path) -> None:
    csv_file = tmp_path / "stress_results.csv"
    csv_file.write_text(
        "run_id,mesh_size_mm,max_stress_mpa,yield_strength_mpa\n"
        "SIM-010,2.5,225.0,250.0\n"
        "SIM-011,1.0,125.0,250.0\n",
        encoding="utf-8",
    )

    df = load_stress_results(csv_file)

    assert list(df["run_id"]) == ["SIM-010", "SIM-011"]
    assert df.loc[0, "safety_factor"] == pytest.approx(250.0 / 225.0)
    assert df.loc[1, "safety_factor"] == pytest.approx(2.0)


def test_load_stress_results_missing_columns_raises(tmp_path: Path) -> None:
    csv_file = tmp_path / "bad_results.csv"
    csv_file.write_text(
        "run_id,mesh_size_mm,max_stress_mpa\nSIM-010,2.5,225.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        load_stress_results(csv_file)


def test_load_stress_results_non_positive_stress_raises(tmp_path: Path) -> None:
    csv_file = tmp_path / "zero_stress.csv"
    csv_file.write_text(
        "run_id,mesh_size_mm,max_stress_mpa,yield_strength_mpa\n"
        "SIM-010,2.5,0.0,250.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="max_stress_mpa must be positive"):
        load_stress_results(csv_file)


def test_summarize_flagged_runs_filters_and_formats() -> None:
    df = pd.DataFrame(
        {
            "run_id": ["SIM-010", "SIM-011"],
            "mesh_size_mm": [2.5, 1.0],
            "max_stress_mpa": [225.0, 125.0],
            "yield_strength_mpa": [250.0, 250.0],
            "safety_factor": [1.11, 2.0],
        }
    )

    summary = summarize_flagged_runs(df, min_safety_factor=1.5)

    assert "Flagged 1 of 2 runs" in summary
    assert "SIM-010" in summary
    assert "SIM-011" not in summary


def test_summarize_flagged_runs_all_passing() -> None:
    df = pd.DataFrame(
        {
            "run_id": ["SIM-011"],
            "mesh_size_mm": [1.0],
            "max_stress_mpa": [125.0],
            "yield_strength_mpa": [250.0],
            "safety_factor": [2.0],
        }
    )

    summary = summarize_flagged_runs(df, min_safety_factor=1.5)

    assert summary == "All 1 runs meet safety_factor >= 1.50."
