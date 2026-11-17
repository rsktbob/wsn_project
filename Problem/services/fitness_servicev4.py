"""Two-case fitness: feasible states graded by quality, every other state
scored on one shared penalty scale.

重要函式：

* ``FitnessServiceV4._quality_components``：品質＝0.3 ×（1 − 全網耗電比）＋ 0.7 ×（1 − 最差 target 耗電比）
* ``FitnessServiceV4.evaluate_state``：只分兩種：可行＝品質；不可行＝0.5 × 品質 − 0.5 − 未覆蓋比例
"""

from __future__ import annotations

import numpy as np


class FitnessServiceV4:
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
        positive_cost = np.maximum(cost, 0.0)
        total_energy = float(np.sum(np.maximum(energy, 0.0)))
        if total_energy <= self.EPSILON:
            global_depletion = 1.0
        else:
            global_depletion = float(
                np.clip(np.sum(positive_cost) / total_energy, 0.0, 1.0)
            )

        target_energy = np.asarray(
            self.problem.target_sensor_mask @ energy,
            dtype=float,
        )
        target_cost = np.asarray(
            self.problem.target_sensor_mask @ positive_cost,
            dtype=float,
        )
        if len(target_energy) == 0:
            worst_target_depletion = 0.0
        else:
            target_depletion = np.ones_like(target_energy, dtype=float)
            np.divide(
                target_cost,
                target_energy,
                out=target_depletion,
                where=target_energy > self.EPSILON,
            )
            worst_target_depletion = float(
                np.clip(np.max(target_depletion), 0.0, 1.0)
            )

        energy_component = self.w1 * (1.0 - global_depletion)
        target_component = self.w2 * (1.0 - worst_target_depletion)
        return energy_component, target_component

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
        quality = energy_component + target_component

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

        if uncovered_count or disconnected_count or len(energy_failed):
            desired_fitness = (
                self.INFEASIBLE_QUALITY_WEIGHT * quality
                - self.INFEASIBLE_QUALITY_WEIGHT
                - uncovered_percent
            )
            if debug:
                print("energy failed sensors", energy_failed)
                print("disconnected sensors", disconnected_ids)
        else:
            desired_fitness = quality

        constraint_component = (
            desired_fitness - energy_component - target_component
        )
        return (
            float(energy_component),
            float(target_component),
            float(constraint_component),
        )


__all__ = ["FitnessServiceV4"]
