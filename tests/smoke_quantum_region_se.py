"""Formal Quantum Region SE uses the default decoder like the other algorithms."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Problem.Problem import Problem
from experiments.builder import build_algorithm
from experiments.problem_setup import configure_fitness_service
import State.SensorEncoding  # noqa: F401
import State.PriorityEncoding  # noqa: F401


def main():
    np.random.seed(11)
    problem = configure_fitness_service(
        Problem(B=50, S=30, T=9, F=100, FILE=None), "v2"
    )
    sensor_module = sys.modules["State.SensorEncoding"]
    priority_module = sys.modules["State.PriorityEncoding"]
    old_sensor = sensor_module.DEFAULT_SENSOR_ENCODING
    old_priority = priority_module.DEFAULT_PRIORITY_ENCODING
    try:
        for name, expected_type in (
            ("quantum_region_se", "SensorEncoding"),
            ("quantum_region_se_pri", "PriorityEncoding"),
        ):
            for sensor_version, priority_version in (("v3", "v1"), ("v4", "v2")):
                sensor_module.DEFAULT_SENSOR_ENCODING = sensor_version
                priority_module.DEFAULT_PRIORITY_ENCODING = priority_version
                algorithm = build_algorithm(name, problem, SimpleNamespace(), seed=7)
                result = algorithm.run(problem, budget=72)
                assert type(algorithm.final_coding).__name__ == expected_type
                assert algorithm.evatime == 72
                assert algorithm.iterations_completed == 1
                assert len(result.history) == 72
                assert np.all(np.diff(result.history) >= -1e-12)
                np.testing.assert_allclose(
                    (algorithm.q_amplitudes ** 2).sum(axis=2), 1.0
                )
                assert np.all((algorithm.selected_regions >= 0) & (algorithm.selected_regions < 4))
                version = sensor_version if name == "quantum_region_se" else priority_version
                coding = algorithm.final_coding
                np.testing.assert_array_equal(
                    coding.decode(problem).levels,
                    coding._decode_version(problem, version=version).levels,
                )
    finally:
        sensor_module.DEFAULT_SENSOR_ENCODING = old_sensor
        priority_module.DEFAULT_PRIORITY_ENCODING = old_priority
    print("smoke_quantum_region_se_ok")


if __name__ == "__main__":
    main()
