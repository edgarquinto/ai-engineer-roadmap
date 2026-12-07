import json

import pytest
from pydantic import ValidationError

from sim_job_v2 import JobStatus, SimulationJobModel


def test_pydantic_simulation_job_runs() -> None:
    job = SimulationJobModel(
        job_id="SIM-002",
        solver="Ansys-Mechanical",
        parameters={"mesh_size_mm": 2.5, "load_kn": 45.0},
    )
    job.run()

    assert job.status == JobStatus.COMPLETED
    assert job.summary is not None
    assert job.summary.max_stress_mpa == 225.0
    assert job.summary.safety_factor == 1.11

    parsed = json.loads(job.to_json())
    assert parsed["job_id"] == "SIM-002"
    assert parsed["status"] == "completed"


@pytest.mark.parametrize(
    "bad_params",
    [
        {"mesh_size_mm": 0.0, "load_kn": 45.0},
        {"mesh_size_mm": 2.0, "load_kn": -10.0},
        {"mesh_size_mm": "not-a-number", "load_kn": 45.0},
    ],
)
def test_pydantic_rejects_invalid_parameters(bad_params: dict) -> None:
    with pytest.raises(ValidationError):
        SimulationJobModel(
            job_id="SIM-BAD",
            solver="Ansys-Mechanical",
            parameters=bad_params,
        )
