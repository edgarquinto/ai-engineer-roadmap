from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "run_id",
    "mesh_size_mm",
    "max_stress_mpa",
    "yield_strength_mpa",
}


def load_stress_results(csv_path: str | Path) -> pd.DataFrame:
    """Load stress results from CSV, validate required columns, and compute safety_factor."""
    path = Path(csv_path)
    df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    for col in ("mesh_size_mm", "max_stress_mpa", "yield_strength_mpa"):
        df[col] = pd.to_numeric(df[col], errors="raise")

    if (df["max_stress_mpa"] <= 0).any():
        raise ValueError("max_stress_mpa must be positive for all rows")

    df["safety_factor"] = df["yield_strength_mpa"] / df["max_stress_mpa"]
    return df


def summarize_flagged_runs(df: pd.DataFrame, min_safety_factor: float = 1.5) -> str:
    """Summarize runs whose safety_factor falls below min_safety_factor."""
    if "safety_factor" not in df.columns:
        raise ValueError("DataFrame must include a 'safety_factor' column")

    flagged = df[df["safety_factor"] < min_safety_factor]
    if flagged.empty:
        return f"All {len(df)} runs meet safety_factor >= {min_safety_factor:.2f}."

    lines = [
        f"Flagged {len(flagged)} of {len(df)} runs with safety_factor < {min_safety_factor:.2f}:"
    ]
    for row in flagged.itertuples(index=False):
        lines.append(
            f"- {row.run_id}: mesh={row.mesh_size_mm} mm, "
            f"max_stress={row.max_stress_mpa:.1f} MPa, "
            f"yield={row.yield_strength_mpa:.1f} MPa, "
            f"SF={row.safety_factor:.2f}"
        )
    return "\n".join(lines)
