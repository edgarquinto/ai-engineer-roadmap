import os
from pathlib import Path

import pandas as pd
from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from sim_results import load_stress_results, summarize_flagged_runs
from sim_screening import screen_candidate_runs


def save_model_json(model_instance: BaseModel, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model_instance.model_dump_json(indent=2), encoding="utf-8")
    return path


class PreRunDecision(BaseModel):
    ready_to_run: bool = Field(
        description="Whether the proposed setup is clear and ready to execute"
    )
    checks_to_verify: list[str] = Field(
        description="Specific pre-run items an engineer should confirm first"
    )
    suggested_adjustments: list[str] = Field(
        description="Optional setup or parameter adjustments to consider before running"
    )
    rationale: str = Field(
        description="Concise explanation of the pre-run readiness decision"
    )


class PostRunReview(BaseModel):
    summary: str = Field(
        description="Concise summary of completed simulation results or solver logs"
    )
    observed_issues: list[str] = Field(
        description="Notable findings, warnings, or stress/convergence observations from the run"
    )
    next_steps: list[str] = Field(
        description="Recommended follow-up actions after reviewing the completed run"
    )


def screen_candidate_runs_df(
    df: pd.DataFrame,
    coarse_mesh_threshold_mm: float = 3.0,
    high_load_threshold_kn: float = 50.0,
    extra_notes: str = "",
) -> PreRunDecision:
    """Screen candidate runs with pandas and pass the summary to evaluate_pre_run."""
    screening_summary = screen_candidate_runs(
        df,
        coarse_mesh_threshold_mm=coarse_mesh_threshold_mm,
        high_load_threshold_kn=high_load_threshold_kn,
    )
    sections = [screening_summary]
    if extra_notes.strip():
        sections.append(f"Setup / engineer notes:\n{extra_notes.strip()}")
    setup_description = "\n\n".join(sections)
    return evaluate_pre_run(setup_description)


def review_stress_results_df(
    df: pd.DataFrame,
    min_safety_factor: float = 1.5,
    extra_notes: str = "",
) -> PostRunReview:
    """Summarize flagged stress runs with pandas and pass them to review_post_run."""
    flagged_summary = summarize_flagged_runs(df, min_safety_factor=min_safety_factor)
    sections = [flagged_summary]
    if extra_notes.strip():
        sections.append(f"Solver / engineer notes:\n{extra_notes.strip()}")
    report = "\n\n".join(sections)
    return review_post_run(report)


def _get_client() -> Anthropic:
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY not found. Add it to your .env file before running."
        )
    return Anthropic(api_key=api_key)


def evaluate_pre_run(
    setup_context: str, model: str = "claude-opus-5-5"
) -> PreRunDecision:
    client = _get_client()
    response = client.messages.parse(
        model=model,
        max_tokens=2048,
        output_format=PreRunDecision,
        messages=[
            {
                "role": "user",
                "content": (
                    "Evaluate this proposed CAE simulation setup BEFORE execution and "
                    "return a structured readiness decision:\n\n"
                    f"{setup_context}"
                ),
            }
        ],
    )
    if response.parsed_output is None:
        raise RuntimeError(
            f"No pre-run decision returned (stop_reason={response.stop_reason})."
        )
    return response.parsed_output


def review_post_run(
    results_context: str, model: str = "claude-opus-5-5"
) -> PostRunReview:
    client = _get_client()
    response = client.messages.parse(
        model=model,
        max_tokens=2048,
        output_format=PostRunReview,
        messages=[
            {
                "role": "user",
                "content": (
                    "Review these COMPLETED CAE simulation results or solver logs and "
                    "return a structured post-run summary:\n\n"
                    f"{results_context}"
                ),
            }
        ],
    )
    if response.parsed_output is None:
        raise RuntimeError(
            f"No post-run review returned (stop_reason={response.stop_reason})."
        )
    return response.parsed_output


if __name__ == "__main__":
    pre_run_note = (
        "Candidate run SIM-010: aluminum bracket, mesh_size_mm=2.5, load_kn=45.0, "
        "yield_strength_mpa=250.0. Boundary conditions and fixed support on mounting "
        "holes are defined in the deck."
    )
    decision = evaluate_pre_run(pre_run_note)
    pre_run_file = save_model_json(decision, "outputs/sim_010_pre_run_decision.json")
    print(f"Saved pre-run decision to {pre_run_file}")
    print(decision.model_dump_json(indent=2))

    post_run_report = (
        "Completed SIM-010: max_stress_mpa=225.0, safety_factor=1.11. Solver logged "
        "elevated stress gradient near the inner fillet and 2 bisection steps during contact."
    )
    review = review_post_run(post_run_report)
    post_run_file = save_model_json(review, "outputs/sim_010_post_run_review.json")
    print(f"\nSaved post-run review to {post_run_file}")
    print(review.model_dump_json(indent=2))

    from sim_results import load_stress_results

    # Example: create or point to a CSV of stress results
    sample_csv = Path("outputs/sample_stress_results.csv")
    sample_csv.parent.mkdir(parents=True, exist_ok=True)
    sample_csv.write_text(
        "run_id,mesh_size_mm,max_stress_mpa,yield_strength_mpa\n"
        "SIM-010,2.5,225.0,250.0\n"
        "SIM-011,1.0,125.0,250.0\n",
        encoding="utf-8",
    )

    stress_df = load_stress_results(sample_csv)
    post_review = review_stress_results_df(
        stress_df,
        min_safety_factor=1.5,
        extra_notes="2 contact bisection steps logged on SIM-010 near inner fillet.",
    )
    review_path = save_model_json(post_review, "outputs/stress_batch_review.json")
    print(f"\nSaved batch post-run review to {review_path}")
    print(post_review.model_dump_json(indent=2))
