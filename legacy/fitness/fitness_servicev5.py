"""v2（2026-12-22 前叫 v4）fitness whose target neighbourhood depends on the current energy.

重要函式：

* ``FitnessServiceV5._affordable_target_mask``：sensor i 算 target t 的周圍，
  只在 i 有某個 level 蓋得到 t、且該 level 的感測成本 ≤ i 目前電量
* ``FitnessServiceV5._quality_components``：與 v2 相同，只把最差 target
  耗電比的 ``target_sensor_mask`` 換成上面的電量版 mask
"""

from __future__ import annotations

import numpy as np

from Problem.services.fitness_servicev2 import FitnessServiceV2


class FitnessServiceV5(FitnessServiceV2):
    """Same as v2 except for which sensors count around each target.

    v2 uses ``target_sensor_mask``: sensor i belongs to target t when any
    level of i covers t, regardless of energy.  v5 keeps i only when one of
    those covering levels has sensing cost ``<= energy[i]`` at the start of
    the segment.  Routing cost is not included, since it depends on the
    schedule.  A target with no affordable sensor keeps v2's rule and gets
    depletion 1.
    """

    def __init__(self, problem, w1=0.3, w2=0.7):
        super().__init__(problem, w1=w1, w2=w2)
        self._mask_energy = None
        self._mask = None

    def _affordable_target_mask(self, energy):
        """Return the (T, S) mask of sensors that can afford to cover t."""
        if self._mask_energy is not None and np.array_equal(
            self._mask_energy, energy
        ):
            return self._mask
        problem = self.problem
        coverage = np.asarray(problem.coverage_table) > 0  # (T, S, L)
        affordable = (
            np.asarray(problem.sensing_costs, dtype=float)
            <= energy[:, None] + self.EPSILON
        )  # (S, L)
        mask = np.any(coverage & affordable[None, :, :], axis=2).astype(float)
        self._mask_energy = energy.copy()
        self._mask = mask
        return mask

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

        mask = self._affordable_target_mask(energy)
        target_energy = mask @ energy
        target_cost = mask @ positive_cost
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


__all__ = ["FitnessServiceV5"]
