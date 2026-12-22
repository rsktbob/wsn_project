"""fitness v1（學長的 fitness）：總剩餘電量、最小剩餘電量、覆蓋三個加權分量。

重要函式：

* ``initial_target_energy``：正規化用的初始電量（總和、最少的 target）
* ``original_components``：三個分量的公式（``FitnessService`` 與快速評估
  ``Algorithm/core/fast_evaluation.py`` 共用）
* ``FitnessService.evaluate_state``：回傳三個 fitness 分量，總和就是 fitness
"""

import numpy as np


def initial_target_energy(problem):
    """回傳 (所有 target 周圍初始電量的總和, 周圍初始電量最少的 target 的電量)。"""
    mask = problem.target_sensor_mask
    return (
        np.sum(problem.initial_energy * mask),
        problem.initial_energy * np.min(np.sum(mask, axis=1)),
    )


def original_components(
    remaining_energy, target_remaining_energy, initial_energy_sums,
    uncovered_count, target_count, w1, w2, w3,
):
    """三個分量，相加就是 fitness；有 sensor 電量變負時固定回傳 (-1, -5, -1)。"""
    if np.any(remaining_energy < 0):
        return -1, -5, -1

    total_initial, min_initial = initial_energy_sums
    energy_balance_score = 0
    if total_initial != 0:
        energy_balance_score = np.sum(target_remaining_energy) / total_initial

    min_target_remaining = (
        np.min(target_remaining_energy) if len(target_remaining_energy) > 0 else 0
    )
    min_energy_score = 0
    if min_target_remaining >= 0 and min_initial != 0:
        min_energy_score = min_target_remaining / min_initial

    coverage_score = 0
    if target_count != 0:
        coverage_score = (target_count - uncovered_count) / target_count
    return w1 * energy_balance_score, w2 * min_energy_score, w3 * coverage_score


class FitnessService:
    """Original three-objective fitness calculation for coded WSN states."""

    OBJECTIVE_NAMES = (
        "total_remaining_energy",
        "min_remaining_energy",
        "coverage",
    )

    def __init__(
        self,
        problem,
        w1=0.15,
        w2=0.25,
        w3=0.60,
    ):
        self.problem = problem
        self.w1 = float(w1)
        self.w2 = float(w2)
        self.w3 = float(w3)
        self.objective_names = list(self.OBJECTIVE_NAMES)

    def evaluate_state(self, state, debug=False):
        """Evaluate a decoded state and return the original three objectives."""
        problem = self.problem
        cost = problem.calculate_total_cost(state)
        remaining_energy = problem.energy - cost
        target_remaining_energy = problem.calculate_target_remaining_energy(
            remaining_energy
        )
        problem.target_red = target_remaining_energy

        if debug:
            for sensor_id in np.where(remaining_energy < 0)[0]:
                print(
                    "energy failed sensor",
                    sensor_id,
                    state.levels[sensor_id],
                    state.next_hops[sensor_id],
                    remaining_energy[sensor_id],
                )
        return original_components(
            remaining_energy,
            target_remaining_energy,
            initial_target_energy(problem),
            len(problem.find_uncovered_targets(state.levels)),
            len(problem.target),
            self.w1,
            self.w2,
            self.w3,
        )


__all__ = ["FitnessService", "initial_target_energy", "original_components"]
