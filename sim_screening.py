from pathlib import Path

import pandas as pd

CANDIDATE_REQUIRED_COLUMNS = {
    "run_id",
    "mesh_size_mm",
    "load_kn",
    "material",
}


def load_candidate_runs(csv_path: str | Path) -> pd.DataFrame:
    """Load candidate CAE runs from CSV, validate columns/values, and return a DataFrame."""
    path = Path(csv_path)
    df = pd.read_csv(path)

    missing = CANDIDATE_REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required candidate columns: {sorted(missing)}")

    df = df.copy()
    for col in ("mesh_size_mm", "load_kn"):
        df[col] = pd.to_numeric(df[col], errors="raise")

    if (df["mesh_size_mm"] <= 0).any():
        raise ValueError("mesh_size_mm must be positive for all candidate runs")
    if (df["load_kn"] <= 0).any():
        raise ValueError("load_kn must be positive for all candidate runs")

    return df


def screen_candidate_runs(
    df: pd.DataFrame,
    coarse_mesh_threshold_mm: float = 3.0,
    high_load_threshold_kn: float = 50.0,
) -> str:
    """Summarize candidate runs that exceed coarse mesh/load thresholds or lack verified BCs."""
    if df.empty:
        return "No candidate runs provided for pre-run screening."

    flagged_rows: list[str] = []
    for row in df.itertuples(index=False):
        reasons: list[str] = []
        if row.mesh_size_mm >= coarse_mesh_threshold_mm:
            reasons.append(f"coarse mesh ({row.mesh_size_mm} mm)")
        if row.load_kn >= high_load_threshold_kn:
            reasons.append(f"high load ({row.load_kn:.1f} kN)")
        if hasattr(row, "has_bc_verified") and not bool(row.has_bc_verified):
            reasons.append("BCs not verified")

        if reasons:
            note_part = ""
            if hasattr(row, "notes") and pd.notna(row.notes) and str(row.notes).strip():
                note_part = f" | note: {str(row.notes).strip()}"
            flagged_rows.append(
                f"- {row.run_id} ({row.material}): {', '.join(reasons)}{note_part}"
            )

    if not flagged_rows:
        return (
            f"All {len(df)} candidate runs passed basic pre-run screening thresholds."
        )

    header = (
        f"Pre-run screening flagged {len(flagged_rows)} of {len(df)} candidate runs:"
    )
    return "\n".join([header, *flagged_rows])
