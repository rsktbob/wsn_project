"""Two-case fitness: feasible states graded by quality, every other state
scored on one shared penalty scale.

2026-12-22 從 v4 改名為 v2（公式不變）；之前結果裡寫的 v4 就是這一版，寫的 v2 是
``legacy/fitness/fitness_servicev2.py``。v3、v5 也在 ``legacy/fitness/``。

重要函式：

* ``quality_components``：品質公式（``FitnessServiceV2`` 與快速評估 ``Algorithm/core/fast_evaluation.py`` 共用）
* ``total_components``：依可行／不可行把品質換成三個 fitness 分量（同上，共用）
* ``FitnessServiceV2._quality_components``：品質＝0.3 ×（1 − 全網耗電比）＋ 0.7 ×（1 − 最差 target 耗電比）
* ``FitnessServiceV2.evaluate_state``：只分兩種：可行＝品質；不可行＝0.5 × 品質 − 0.5 − 未覆蓋比例
"""

from __future__ import annotations

import numpy as np

from Problem.services.evaluation_kernels import worst_depletion_kernel


def quality_components(cost, total_energy, target_energy, target_mask, w1, w2, epsilon):
    """品質的兩個分量：w1 ×（1 − 全網耗電比）、w2 ×（1 − 最差 target 耗電比）。

    ``total_energy`` 是全網電量總和、``target_energy`` 是每個 target 周圍 sensor 的
    電量總和；兩者在一段搜尋內不變，由呼叫端準備。
    """
    positive_cost = np.maximum(cost, 0.0)
    # 加總與矩陣乘法留在 numpy：numba 的加總順序不同，最後一位會差。
    global_depletion = 1.0
    if total_energy > epsilon:
        total_cost = float(np.add.reduce(positive_cost))
        global_depletion = min(max(total_cost / total_energy, 0.0), 1.0)
    worst_target_depletion = min(
        worst_depletion_kernel(target_mask @ positive_cost, target_energy, epsilon), 1.0
    )
    return w1 * (1.0 - global_depletion), w2 * (1.0 - worst_target_depletion)


def total_components(
    energy_component, target_component, infeasible, uncovered_percent, infeasible_weight
):
    """三個分量，相加就是 fitness：可行＝品質；不可行＝0.5 × 品質 − 0.5 − 未覆蓋比例。"""
    quality = energy_component + target_component
    fitness = quality
    if infeasible:
        fitness = infeasible_weight * quality - infeasible_weight - uncovered_percent
    return (
        energy_component,
        target_component,
        fitness - energy_component - target_component,
    )


class FitnessServiceV2:
    """Score states as feasible or infeasible only.

    ``quality`` is the same as v3::

        quality = 0.3 * (1 - global_depletion) + 0.7 * (1 - worst_target_depletion)

    The total fitness is::

        feasible (fully covered, connected, energy-feasible):
            fitness = quality                                            # in [0, 1]

        infeasible (an uncovered target, a disconnected active sensor, or a
        sensor with negative remaining energy):
            fitness = 0.5 * quality - 0.5 - uncovered_percent          # in [-1.5, 0]

    v3 split the infeasible case in two: incomplete coverage used the
    formula above, and disconnected / energy-negative states were floored
    at -2 and also charged ``energy_deficit_ratio``.  Merging them puts
    SensorEncoding (which can switch a sensor off and leave a target
    uncovered) and PriorityEncoding (whose decoder opens every sensor that
    adds coverage, so a dying sensor ends up disconnected) on one scale.
    The energy-deficit and disconnected-ratio terms are dropped: a
    disconnected or energy-negative state is still infeasible, but only
    coverage and quality grade it.  With SensorEncoding v4 / PriorityEncoding
    v2 the decoder switches routing failures off, so their targets show up
    in ``uncovered_percent`` instead.
    """

    OBJECTIVE_NAMES = (
        "energy_efficiency",
        "target_region_balance",
        "constraint_score",
    )
    DEFAULT_WEIGHTS = (0.3, 0.7)
    EPSILON = 1e-15
    INFEASIBLE_QUALITY_WEIGHT = 0.5

    def __init__(self, problem, w1=0.3, w2=0.7):
        self.problem = problem
        weights = np.asarray([w1, w2], dtype=float)
        if np.any(weights < 0.0) or float(np.sum(weights)) <= self.EPSILON:
            raise ValueError("fitness weights must be non-negative")
        weights /= float(np.sum(weights))
        self.w1, self.w2 = (float(value) for value in weights)
        # Existing result writers expect the final weight to be available.
        self.w3 = self.w2
        self.objective_names = list(self.OBJECTIVE_NAMES)

    def _quality_components(self, energy, cost):
        """Return the two energy-quality components for one schedule."""
        target_mask = self.problem.target_sensor_mask
        return quality_components(
            cost,
            total_energy=float(np.sum(np.maximum(energy, 0.0))),
            target_energy=np.asarray(target_mask @ energy, dtype=float),
            target_mask=target_mask,
            w1=self.w1,
            w2=self.w2,
            epsilon=self.EPSILON,
        )

    def evaluate_state(self, state, debug=False):
        """Return three components whose sum is the fitness."""
        problem = self.problem
        energy = np.asarray(problem.energy, dtype=float)
        sensing_radii = problem.state_radius(state)
        cost = np.asarray(
            problem.calculate_total_cost(
                state,
                sensing_radii=sensing_radii,
            ),
            dtype=float,
        )
        remaining_energy = energy - cost
        problem.target_red = problem.calculate_target_remaining_energy(
            remaining_energy
        )

        energy_component, target_component = self._quality_components(
            energy, cost
        )

        uncovered_count = len(problem.find_uncovered_targets(state))
        target_count = int(problem.TARGET_NUMBER)
        uncovered_percent = (
            0.0 if target_count == 0 else uncovered_count / target_count
        )
        disconnected_ids = problem.find_disconnected(
            state,
            sensing_radii=sensing_radii,
        )
        disconnected_count = len(disconnected_ids)
        energy_failed = np.flatnonzero(
            (~np.isfinite(remaining_energy)) | (remaining_energy < 0.0)
        )

        infeasible = bool(
            uncovered_count or disconnected_count or len(energy_failed)
        )
        if infeasible and debug:
            print("energy failed sensors", energy_failed)
            print("disconnected sensors", disconnected_ids)
        return tuple(
            float(value)
            for value in total_components(
                energy_component,
                target_component,
                infeasible,
                uncovered_percent,
                self.INFEASIBLE_QUALITY_WEIGHT,
            )
        )


__all__ = ["FitnessServiceV2", "quality_components", "total_components"]
