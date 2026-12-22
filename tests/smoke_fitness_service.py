import random
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from Problem.Problem import Problem
from Problem.services.fitness_service import FitnessService
from Problem.services.fitness_servicev2 import (
    FitnessServiceV2,
    quality_components,
    total_components,
)
from State.SensorEncoding import SensorEncoding
from State.State import State


def expected_original_fitness(problem, state):
    cost = problem.calculate_total_cost(state)
    remaining = problem.energy - cost
    target_remaining = problem.calculate_target_remaining_energy(remaining)

    total_initial = np.sum(
        problem.initial_energy * problem.target_sensor_mask
    )
    energy_score = 0 if total_initial == 0 else np.sum(target_remaining) / total_initial

    min_initial = problem.initial_energy * np.min(
        np.sum(problem.target_sensor_mask, axis=1)
    )
    min_score = 0
    if len(target_remaining) and np.min(target_remaining) >= 0 and min_initial != 0:
        min_score = np.min(target_remaining) / min_initial

    if np.any(remaining < 0):
        return np.asarray([-1.0, -5.0, -1.0])

    coverage = (
        problem.TARGET_NUMBER
        - len(problem.find_uncovered_targets(state.levels))
    ) / problem.TARGET_NUMBER
    return np.asarray(
        [
            problem.fitness_service.w1 * energy_score,
            problem.fitness_service.w2 * min_score,
            problem.fitness_service.w3 * coverage,
        ]
    )


def expected_v2_fitness(problem, service, state):
    energy = np.asarray(problem.energy, dtype=float)
    cost = np.asarray(problem.calculate_total_cost(state), dtype=float)
    global_depletion = np.sum(cost) / np.sum(energy)
    mask = problem.target_sensor_mask
    worst_depletion = np.max((mask @ cost) / (mask @ energy))
    energy_component = service.w1 * (1.0 - min(global_depletion, 1.0))
    target_component = service.w2 * (1.0 - min(worst_depletion, 1.0))
    quality = energy_component + target_component

    uncovered = len(problem.find_uncovered_targets(state))
    infeasible = (
        uncovered or len(problem.find_disconnected(state)) or np.any(energy < cost)
    )
    fitness = quality
    if infeasible:
        fitness = 0.5 * quality - 0.5 - uncovered / problem.TARGET_NUMBER
    return np.asarray(
        [energy_component, target_component, fitness - quality]
    )


def numpy_quality_components(cost, total_energy, target_energy, target_mask, w1, w2, epsilon):
    """2026-12-22 改用 numba 之前的寫法，用來確認逐位元相同。"""
    positive_cost = np.maximum(cost, 0.0)
    global_depletion = 1.0
    if total_energy > epsilon:
        global_depletion = min(max(float(np.add.reduce(positive_cost)) / total_energy, 0.0), 1.0)
    depletion = np.ones(len(target_energy))
    np.divide(target_mask @ positive_cost, target_energy, out=depletion, where=target_energy > epsilon)
    worst = min(max(float(depletion.max()), 0.0), 1.0)
    return w1 * (1.0 - global_depletion), w2 * (1.0 - worst)


def check_numba_formula():
    """各種 sensor 數、電量快用完、target 周圍沒電，都要逐位元相同。"""
    rng = np.random.default_rng(0)
    for case in range(4000):
        sensors, targets = (int(rng.integers(1, high)) for high in (400, 60))
        cost = rng.random(sensors) * 10.0 ** rng.uniform(-6, 0, sensors)
        cost[rng.random(sensors) < 0.3] = 0.0
        mask = (rng.random((targets, sensors)) < 0.2).astype(float)
        energy = rng.random(sensors) * (0.0 if case % 50 == 0 else 10.0 ** rng.uniform(-4, 1))
        arguments = (cost, float(np.sum(energy)), mask @ energy, mask, 0.3, 0.7, 1e-15)
        expected = np.asarray(numpy_quality_components(*arguments))
        actual = np.asarray(quality_components(*arguments), dtype=float)
        assert expected.tobytes() == actual.tobytes(), (case, sensors, expected, actual)


def main():
    np.random.seed(3)
    random.seed(3)
    problem = Problem(B=50, S=30, T=9, F=100, FILE=None)

    # Problem keeps the original evaluator until an experiment selects one.
    assert type(problem.fitness_service) is FitnessService
    assert problem.fitness_service.objective_names == [
        "total_remaining_energy",
        "min_remaining_energy",
        "coverage",
    ]
    np.testing.assert_allclose(
        [
            problem.fitness_service.w1,
            problem.fitness_service.w2,
            problem.fitness_service.w3,
        ],
        [0.15, 0.25, 0.60],
    )

    all_off = State.empty(problem)
    original_all_off = np.asarray(
        problem.evaluate_state(all_off),
        dtype=float,
    )
    np.testing.assert_allclose(original_all_off, [0.15, 0.25, 0.0])

    coding = SensorEncoding.random(
        problem.SENSOR_NUMBER,
        problem.radius_option_counts,
    )
    state = coding.decode(problem)
    original = np.asarray(problem.evaluate_state(state), dtype=float)
    np.testing.assert_allclose(
        original,
        expected_original_fitness(problem, state),
    )

    # v2 scores depletion against current energy: feasible states are in
    # [0, 1], infeasible ones are at most zero.
    v2 = FitnessServiceV2(problem)
    assert v2.objective_names == [
        "energy_efficiency",
        "target_region_balance",
        "constraint_score",
    ]
    np.testing.assert_allclose([v2.w1, v2.w2], [0.3, 0.7])
    # 全關：品質 1、全部沒蓋到，fitness = 0.5 - 0.5 - 1 = -1。
    np.testing.assert_allclose(v2.evaluate_state(all_off), [0.3, 0.7, -2.0])
    np.testing.assert_allclose(
        v2.evaluate_state(state),
        expected_v2_fitness(problem, v2, state),
        atol=1e-12,
    )

    # 可行的最差解（品質 0）仍不輸給只差 1 個 target、品質 1 的解。
    assert sum(total_components(0.0, 0.0, False, 0.0, 0.5)) == 0.0
    assert sum(total_components(0.3, 0.7, True, 0.01, 0.5)) < 0.0

    check_numba_formula()
    print("smoke_fitness_service_ok")


if __name__ == "__main__":
    main()
