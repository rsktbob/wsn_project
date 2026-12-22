"""快速評估：染色體直接算到 fitness，不建 State。結果和 decode → evaluate_state 逐位元相同。

等級、下一跳、負載在 numba 裡算完就丟；刷新最佳解時才用原流程建 State，並核對分數。
排序、加總、矩陣乘法仍用 numpy，因為順序一變，結果就可能不同。

* ``create_segment``：支援的組合（SensorEncoding v1、PriorityEncoding v2、fitness v1／v2）才回傳
  ``SegmentData``；相關函式被子類別或 monkeypatch 換掉時回傳 ``None``，呼叫端改走原流程
* ``SegmentData.evaluate_many``：整群一起評估，回傳每條的三個 fitness 分量
* ``SegmentData.evaluate``：只評估一條，就是只有 1 條的一群
* ``SegmentData.build_state``：用原流程建完整 State，並核對分數
"""

from __future__ import annotations

import sys

import numpy as np

import Problem.services.evaluation_kernels as kernels
from Problem.Cal import pj
from Problem.Problem import Problem
from Problem.services import (
    CoverageService,
    EnergyService,
    FitnessService,
    FitnessServiceV2,
    RoutingService,
)
from Problem.services.fitness_service import initial_target_energy, original_components
from Problem.services.fitness_servicev2 import quality_components, total_components
from State.PriorityEncoding import PriorityEncoding
from State.SensorEncoding import SensorEncoding


# ---- 是不是支援的組合 -----------------------------------------------------------
def is_original(item, owner, name):
    """``item.name`` 是不是 ``owner`` 檔案裡原本的函式（沒被子類別或 monkeypatch 換掉）。"""
    code = getattr(getattr(item, name), "__code__", None)
    return (
        code is not None
        and code.co_qualname == f"{owner.__name__}.{name}"
        and code.co_filename == sys.modules[owner.__module__].__file__
    )


def _is_supported_setup(problem):
    """快速評估取代的函式與核心都要是原本的；少一個都不行。"""
    if isinstance(problem.fitness_service, FitnessServiceV2):
        fitness_methods = (FitnessServiceV2, "evaluate_state _quality_components")
    elif isinstance(problem.fitness_service, FitnessService):
        fitness_methods = (FitnessService, "evaluate_state")
    else:
        return False
    methods = (
        (SensorEncoding, SensorEncoding, "decode _decode_version _disable_sensor"),
        (PriorityEncoding, PriorityEncoding,
         "decode _decode_version _order _activation_base _routing_base _bs_farness"),
        (problem, Problem,
         "evaluate_state calculate_total_cost calculate_routing_cost calculate_scheduling_cost "
         "find_uncovered_targets find_disconnected resolve_state_radius resolve_radius state_radius"),
        (problem.fitness_service, *fitness_methods),
        (problem.routing_service, RoutingService, "build_routes find_disconnected"),
        (problem.energy_service, EnergyService,
         "calculate_total_cost calculate_routing_cost calculate_scheduling_cost"),
        (problem.coverage_service, CoverageService, "find_uncovered_targets"),
    )
    kernel_users = (
        (SensorEncoding, "decode_sensor_schedule_kernel"),
        (PriorityEncoding, "decode_priority_schedule_kernel"),
        (RoutingService, "build_routes_kernel find_disconnected_kernel"),
        (EnergyService, "calculate_routing_cost_kernel"),
        (CoverageService, "find_uncovered_targets_kernel"),
    )
    sensor_module = sys.modules[SensorEncoding.__module__]
    priority_module = sys.modules[PriorityEncoding.__module__]
    return (
        kernels.NUMBA_AVAILABLE
        and sensor_module.NUMBA_AVAILABLE
        and priority_module.NUMBA_AVAILABLE
        and sensor_module.DEFAULT_SENSOR_ENCODING == "v1"
        and priority_module.DEFAULT_PRIORITY_ENCODING == "v2"
        and all(is_original(item, owner, name)
                for item, owner, names in methods for name in names.split())
        and all(getattr(sys.modules[owner.__module__], name) is getattr(kernels, name)
                for owner, names in kernel_users for name in names.split())
    )


def create_segment(problem):
    """一段搜尋開始時呼叫一次。"""
    return SegmentData(problem) if _is_supported_setup(problem) else None


# ---- 快速評估 -----------------------------------------------------------------
class SegmentData:
    """一段搜尋內不變的資料。電量一變（換段）就要重建。"""

    def __init__(self, problem):
        self.problem = problem
        self._energy, self._energy_score = problem.energy, problem.energy_score

        def floats(values):
            return np.ascontiguousarray(values, dtype=np.float64)

        # reachable[s, t]：sensor s 用任一等級蓋得到 target t。
        reachable = (np.asarray(problem.coverage_table) > 0).any(axis=2).T
        near_counts = reachable.sum(axis=1).astype(np.int64)
        near_targets = np.zeros((len(reachable), max(1, near_counts.max())), dtype=np.int64)
        for sensor_id, row in enumerate(reachable):
            near_targets[sensor_id, :near_counts[sensor_id]] = np.flatnonzero(row)

        self.tables = kernels.SegmentTables(
            coverage_table=np.ascontiguousarray(problem.coverage_table),
            option_counts=np.asarray(problem.radius_option_counts, dtype=np.int64),
            link_capacity=floats(problem.link_capacity),
            generated_load=np.ascontiguousarray(problem.generated_load, dtype=np.int64),
            radius_table=floats(problem.radius_table),
            sensing_costs=floats(
                np.maximum(problem.radius_table, 0.0) ** 2 * problem.sensing_factor
            ),
            distances=floats(problem.distances),
            energy=floats(problem.energy),
            first_amp_factor=float(problem.amp_factors[0]),
            second_amp_factor=float(problem.amp_factors[1]),
            circuit_cost=float(problem.circuit_cost),
            packet_energy=float(pj),
            switch_distance=float(problem.d0),
            base_station_id=int(problem.BSID),
            near_targets=near_targets,
            near_counts=near_counts,
        )
        # fitness 公式用；整段不變，不必每個解重算。
        if isinstance(problem.fitness_service, FitnessServiceV2):
            self._score = self._score_v2
            self.total_energy = float(np.sum(np.maximum(problem.energy, 0.0)))
            self.target_energy = np.asarray(
                problem.target_sensor_mask @ problem.energy, dtype=float
            )
            self.target_mask = floats(problem.target_sensor_mask)
        else:
            self._score = self._score_v1
            self.initial_energy_sums = initial_target_energy(problem)
        # 解碼排序用：priority = base × 基因的係數。
        self.sensor_base = problem.energy_score + problem.proximity_score
        self.activation_base = problem.energy_score
        self.routing_base = problem.energy_score + PriorityEncoding._bs_farness(problem)

    def supports(self, problem, candidate):
        """編碼支援，而且 problem 的電量從建立後沒有換過。"""
        return (
            type(candidate) in (SensorEncoding, PriorityEncoding)
            and problem is self.problem
            and problem.energy is self._energy
            and problem.energy_score is self._energy_score
        )

    def evaluate(self, candidate):
        """評估一條染色體，回傳三個 fitness 分量。"""
        return self.evaluate_many([candidate])[0]

    def evaluate_many(self, candidates):
        """整群一起算，回傳每條的三個 fitness 分量；和逐條算逐位元相同。

        和 decode 一樣，SensorEncoding 容量失敗的等級會改成 0。
        """
        if not candidates:
            return []
        kinds = {type(candidate) for candidate in candidates}
        distinct = {id(candidate) for candidate in candidates}
        if len(kinds) > 1 or len(distinct) < len(candidates):
            # 編碼混用，或同一個物件出現兩次（前一次可能改到它的等級）：逐條算。
            return [self.evaluate(candidate) for candidate in candidates]

        sensor_count = self.problem.SENSOR_NUMBER
        codes = np.array([candidate.code for candidate in candidates], dtype=int)
        if codes.shape != (len(candidates), sensor_count * 2):
            raise ValueError(f"code has the wrong shape: {codes.shape[1:]}")

        is_sensor = kinds == {SensorEncoding}
        schedules, orders = self._sensor_inputs(codes) if is_sensor else self._priority_inputs(codes)
        costs = np.empty((len(candidates), sensor_count))
        outcomes = np.empty((len(candidates), 3), dtype=np.int64)
        capacity_failed = np.zeros((len(candidates), sensor_count), dtype=np.uint8)
        kernels.fused_kernel(
            is_sensor, np.ascontiguousarray(schedules), np.ascontiguousarray(orders),
            self.tables, costs, outcomes, capacity_failed,
        )
        invalid = outcomes[:, 0]
        if invalid.max() >= 0:
            raise ValueError(f"sensor {invalid[invalid >= 0][0]} has an invalid sensing option")
        if is_sensor:
            for row in np.flatnonzero(capacity_failed.any(axis=1)):
                candidates[row].code[np.flatnonzero(capacity_failed[row]) * 2] = 0

        return [
            np.array(self._score(cost, uncovered, infeasible), dtype=float)
            for cost, (_, uncovered, infeasible) in zip(costs, outcomes.tolist())
        ]

    def _score_v2(self, cost, uncovered, infeasible):
        fitness = self.problem.fitness_service
        quality = quality_components(
            cost, self.total_energy, self.target_energy, self.target_mask,
            fitness.w1, fitness.w2, fitness.EPSILON,
        )
        uncovered_percent = uncovered / self.problem.TARGET_NUMBER if uncovered else 0.0
        return total_components(
            *quality, infeasible, uncovered_percent, fitness.INFEASIBLE_QUALITY_WEIGHT
        )

    def _score_v1(self, cost, uncovered, _infeasible):
        """v1 不看斷線，電量變負由公式自己判斷，所以用不到 ``_infeasible``。"""
        problem, fitness = self.problem, self.problem.fitness_service
        remaining_energy = problem.energy - cost
        return original_components(
            remaining_energy,
            problem.calculate_target_remaining_energy(remaining_energy),
            self.initial_energy_sums, uncovered, len(problem.target),
            fitness.w1, fitness.w2, fitness.w3,
        )

    def _sensor_inputs(self, codes):
        """SensorEncoding v1：level 取餘數；priority = base × gene / 9。"""
        levels = np.mod(codes[:, 0::2], self.tables.option_counts)
        priority = self.sensor_base * (codes[:, 1::2] / (SensorEncoding.RANK_PRECISION - 1))
        return levels, priority.argsort(axis=1)[:, ::-1]

    def _priority_inputs(self, codes):
        """PriorityEncoding v2：開啟與路由各自排序；priority = base × (0.5 + gene / 9)。"""
        scale = 0.5 + codes.astype(float) / (PriorityEncoding.RANK_PRECISION - 1)
        return (
            (self.activation_base * scale[:, 0::2]).argsort(axis=1)[:, ::-1],
            (self.routing_base * scale[:, 1::2]).argsort(axis=1)[:, ::-1],
        )

    def build_state(self, candidate, objectives):
        """用原流程建 State，並核對分數。``candidate`` 要是評估前的複本（解碼會改染色體）。"""
        state = candidate.decode(self.problem)
        expected = np.asarray(self.problem.evaluate_state(state), dtype=float)
        if not np.array_equal(expected, objectives):
            raise AssertionError(f"fast evaluation {objectives} != original {expected}")
        state.objectives = objectives.copy()
        return state


__all__ = ["SegmentData", "create_segment", "is_original"]
