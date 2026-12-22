"""Grey Wolf Optimizer over normalized sensor chromosome positions."""

from __future__ import annotations

import numpy as np

from Algorithm.core.Algorithm import Algorithm
from State.SensorEncoding import SensorEncoding
from State.initialization import random_sensor_coding

# 位置 1.0 要落在最後一個選項，不能超出範圍。
BELOW_ONE = np.nextafter(1.0, 0.0)


class GWO(Algorithm):
    """Search with three leaders and the 2023 GWO position update.

    A wolf searches in [0, 1] for each gene. Only evaluation discretizes its
    position; the continuous position stays available for the next update.
    """

    ENCODING = SensorEncoding

    def __init__(self, DP, n=60, seed=None):
        super().__init__(seed=seed)
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        self.N = n
        self.domains = np.full(
            DP.SENSOR_NUMBER * 2, SensorEncoding.RANK_PRECISION, dtype=int
        )
        self.domains[0::2] = DP.radius_option_counts
        if np.any(self.domains <= 0):
            raise ValueError("all sensor gene domains must be positive")
        DP.prepare_coding_cache()

    def _initial_position(self, problem):
        coding = random_sensor_coding(problem, self.rng, self.random)
        return coding.code / self.domains

    def _candidates(self, positions):
        """整群位置一次換成基因值，回傳每個位置的染色體。"""
        codes = (np.clip(positions, 0.0, BELOW_ONE) * self.domains).astype(int)
        return [self.ENCODING(code) for code in codes]

    def _move(self, positions, leaders, a):
        """Move all wolves at once; one A/C scalar pair per leader and wolf."""
        random = self.random.random
        # 抽的順序：一隻狼把每隻領頭狼的 A、C 抽完，才換下一隻。
        draws = np.array([[(random(), random()) for _ in leaders] for _ in positions])
        total = 0.0
        for index, (_, leader_position) in enumerate(leaders):
            coefficient_a = a * (2.0 * draws[:, index, :1] - 1.0)
            coefficient_c = 2.0 * draws[:, index, 1:]
            total = total + (
                leader_position
                - coefficient_a * np.abs(coefficient_c * leader_position - positions)
            )
        return total / len(leaders)

    def search(self, problem, budget, state=None):
        if not isinstance(budget, int) or budget < 1:
            raise ValueError("budget must be a positive integer")
        self.evatime = 0
        self.history = np.empty(budget, dtype=float)

        initial_code = None
        if state is not None:
            if not isinstance(state, SensorEncoding):
                raise TypeError("initial state must be a SensorEncoding")
            initial_code = np.asarray(state.code, dtype=int)
            if (
                initial_code.shape != self.domains.shape
                or np.any(initial_code < 0)
                or np.any(initial_code >= self.domains)
            ):
                raise ValueError("initial SensorEncoding has invalid gene values")

        # The 2023 implementation independently creates and evaluates three
        # leaders before evaluating its wolves. These evaluations count here.
        leader_positions = np.array([
            initial_code / self.domains
            if index == 0 and initial_code is not None
            else self._initial_position(problem)
            for index in range(min(3, budget))
        ])
        leaders = []
        for position, candidate in zip(leader_positions, self._candidates(leader_positions)):
            score = self.score(problem, candidate)
            leaders.append((score, position.copy()))
            self.history[self.evatime - 1] = self.fitness
        leaders.sort(key=lambda leader: leader[0], reverse=True)

        if self.evatime == budget:
            return self.best_state.copy()

        positions = np.array([
            self._initial_position(problem)
            for _ in range(min(self.N, budget - self.evatime))
        ])
        generation = 0
        while self.evatime < budget:
            positions = np.clip(positions, 0.0, 1.0)
            evaluated = positions[:budget - self.evatime]
            scores = self.evaluate_many(problem, self._candidates(evaluated), record_history=True)
            for position, score in zip(evaluated, scores):
                if score > leaders[0][0]:
                    leaders = [(score, position.copy()), leaders[0], leaders[1]]
                elif score < leaders[0][0] and score > leaders[1][0]:
                    leaders = [leaders[0], (score, position.copy()), leaders[1]]
                elif score < leaders[1][0] and score > leaders[2][0]:
                    leaders[2] = (score, position.copy())

            self.on_iteration_finish(
                problem=problem,
                state=self.best_state,
                iteration=generation,
                run=0,
                best_value=self.best_objectives.copy(),
                fitness=self.fitness,
            )
            generation += 1
            if self.evatime >= budget:
                break

            a = 2.0 * (1.0 - self.evatime / budget)
            positions = self._move(positions, leaders, a)

        return self.best_state.copy()


__all__ = ["GWO"]
