"""GWO migration checks for leader motion, domains, and runner accounting."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Algorithm.core.Algorithm import Algorithm
from Algorithm.gwo.GWO import GWO
from Problem.Problem import Problem
from State.SensorEncoding import SensorEncoding
from experiments.builder import build_algorithm


class HeterogeneousProblem:
    SENSOR_NUMBER = 3
    radius_option_counts = np.array([2, 1, 4])

    def prepare_coding_cache(self):
        pass


class FixedRandom:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = 0

    def random(self):
        self.calls += 1
        return next(self.values)


class TestGWO(unittest.TestCase):
    def test_inheritance_domains_and_boundary_conversion(self):
        algorithm = GWO(HeterogeneousProblem(), seed=7)
        self.assertIsInstance(algorithm, Algorithm)
        np.testing.assert_array_equal(algorithm.domains, [2, 10, 1, 10, 4, 10])
        np.testing.assert_array_equal(
            algorithm._candidates(np.ones((1, 6)))[0].code, [1, 9, 0, 9, 3, 9]
        )
        np.testing.assert_array_equal(
            algorithm._candidates(np.zeros((1, 6)))[0].code, np.zeros(6)
        )

    def test_one_scalar_pair_per_leader(self):
        algorithm = GWO(HeterogeneousProblem(), seed=7)
        algorithm.random = FixedRandom([1, 0.5, 0.5, 1, 0, 0])
        leaders = [
            (3, np.array([0.2, 0.8])),
            (2, np.array([0.4, 0.6])),
            (1, np.array([0.6, 0.4])),
        ]
        moved = algorithm._move(np.array([[0.1, 0.9]]), leaders, a=2)
        # Alpha: A=2,C=1; beta: A=0,C=2; delta: A=-2,C=0.
        np.testing.assert_allclose(moved, [[0.4, 17 / 15]])
        self.assertEqual(algorithm.random.calls, 6)

    def test_budget_seed_and_decoded_result(self):
        for budget in (1, 2, 3, 4, 9, 13):
            runs = []
            for _ in range(2):
                np.random.seed(13)
                problem = Problem(B=50, S=12, T=4, F=100, FILE=None)
                algorithm = build_algorithm(
                    "gwo", problem, SimpleNamespace(), seed=7
                )
                algorithm.N = 4
                result = algorithm.run(problem, budget=budget)
                self.assertEqual(result.evaluations, budget)
                self.assertEqual(len(result.history), budget)
                self.assertTrue(np.all(np.isfinite(result.history)))
                self.assertTrue(np.all(np.diff(result.history) >= 0))
                self.assertTrue(
                    np.all(
                        (algorithm.best_candidate.code >= 0)
                        & (algorithm.best_candidate.code < algorithm.domains)
                    )
                )
                np.testing.assert_allclose(
                    problem.evaluate_state(result.best_state),
                    result.best_fitness,
                )
                runs.append(
                    (algorithm.best_candidate.code.copy(), result.history.copy())
                )
            for left, right in zip(*runs):
                np.testing.assert_array_equal(left, right)

    def test_initial_sensor_encoding(self):
        np.random.seed(13)
        problem = Problem(B=50, S=12, T=4, F=100, FILE=None)
        seed_code = np.zeros(problem.SENSOR_NUMBER * 2, dtype=int)
        algorithm = GWO(problem, n=4, seed=7)
        result = algorithm.run(
            problem, budget=1, state=SensorEncoding(seed_code)
        )
        np.testing.assert_array_equal(algorithm.best_candidate.code, seed_code)
        self.assertEqual(result.evaluations, 1)


if __name__ == "__main__":
    unittest.main()
