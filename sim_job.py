import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SimulationJob:
    job_id: str
    solver: str
    parameters: dict[str, float]
    status: JobStatus = JobStatus.QUEUED
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    summary: dict[str, float] = field(default_factory=dict)

    def validate_parameters(self) -> None:
        if not self.parameters:
            raise ValueError(f"Job '{self.job_id}' has no simulation parameters.")
        for key, value in self.parameters.items():
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(
                    f"Parameter '{key}' must be a positive number, got {value!r}."
                )

    def run(self) -> None:
        self.validate_parameters()
        self.status = JobStatus.RUNNING

        # Placeholder calculation simulating post-processed output metrics
        mesh_size = self.parameters.get("mesh_size_mm", 1.0)
        load_kn = self.parameters.get("load_kn", 10.0)
        estimated_max_stress_mpa = round((load_kn * 12.5) / max(mesh_size, 0.1), 2)

        self.summary = {
            "max_stress_mpa": estimated_max_stress_mpa,
            "safety_factor": round(250.0 / max(estimated_max_stress_mpa, 0.01), 2),
        }
        self.status = JobStatus.COMPLETED

    def to_json(self) -> str:
        return json.dumps(
            {
                "job_id": self.job_id,
                "solver": self.solver,
                "status": self.status.value,
                "created_at": self.created_at,
                "parameters": self.parameters,
                "summary": self.summary,
            },
            indent=2,
        )


if __name__ == "__main__":
    job = SimulationJob(
        job_id="SIM-001",
        solver="Ansys-Mechanical",
        parameters={"mesh_size_mm": 2.5, "load_kn": 45.0},
    )
    job.run()
    print(job.to_json())
