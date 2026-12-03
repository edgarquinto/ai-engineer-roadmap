import json
import pytest
from sim_job import JobStatus, SimulationJob


def test_simulation_job_runs_and_computes_metrics() -> None:
    job = SimulationJob(
        job_id="SIM-001",
        solver="Ansys-Mechanical",
        parameters={"mesh_size_mm": 2.5, "load_kn": 45.0},
    )

    job.run()

    assert job.status == JobStatus.COMPLETED
    assert job.summary["max_stress_mpa"] == 225.0
    assert job.summary["safety_factor"] == 1.11

    payload = json.loads(job.to_json())
    assert payload["job_id"] == "SIM-001"
    assert payload["status"] == "completed"


@pytest.mark.parametrize(
    "bad_params",
    [
        {},
        {"mesh_size_mm": 0.0, "load_kn": 45.0},
        {"mesh_size_mm": 2.0, "load_kn": -10.0},
    ],
)
def test_simulation_job_rejects_invalid_parameters(
    bad_params: dict[str, float],
) -> None:
    job = SimulationJob(
        job_id="SIM-ERR",
        solver="Ansys-Mechanical",
        parameters=bad_params,
    )

    with pytest.raises(ValueError):
        job.run()
