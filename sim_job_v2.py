from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, PositiveFloat, model_validator


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class SimulationParameters(BaseModel):
    mesh_size_mm: PositiveFloat = Field(
        default=2.5, description="Target element size in millimeters"
    )
    load_kn: PositiveFloat = Field(
        default=45.0, description="Applied load in kilonewtons"
    )
    yield_strength_mpa: PositiveFloat = Field(
        default=250.0, description="Material yield strength in MPa"
    )


class SimulationSummary(BaseModel):
    max_stress_mpa: float = Field(ge=0.0)
    safety_factor: float = Field(ge=0.0)


class SimulationJobModel(BaseModel):
    job_id: str = Field(min_length=1, description="Unique job identifier")
    solver: str = Field(min_length=1, description="CAE solver name")
    parameters: SimulationParameters
    status: JobStatus = JobStatus.QUEUED
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    summary: SimulationSummary | None = None

    @model_validator(mode="after")
    def check_ready_state(self) -> "SimulationJobModel":
        if self.status == JobStatus.COMPLETED and self.summary is None:
            raise ValueError("Completed job must include a summary.")
        return self

    def run(self) -> None:
        self.status = JobStatus.RUNNING
        estimated_max_stress_mpa = round(
            (self.parameters.load_kn * 12.5) / max(self.parameters.mesh_size_mm, 0.1),
            2,
        )
        safety_factor = round(
            self.parameters.yield_strength_mpa / max(estimated_max_stress_mpa, 0.01),
            2,
        )
        self.summary = SimulationSummary(
            max_stress_mpa=estimated_max_stress_mpa,
            safety_factor=safety_factor,
        )
        self.status = JobStatus.COMPLETED

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)


if __name__ == "__main__":
    job = SimulationJobModel(
        job_id="SIM-002",
        solver="Ansys-Mechanical",
        parameters={"mesh_size_mm": 2.5, "load_kn": 45.0},
    )
    job.run()
    print(job.to_json())