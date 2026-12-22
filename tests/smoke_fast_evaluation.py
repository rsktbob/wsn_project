"""快速評估與原流程（decode → evaluate_state）必須逐位元相同；非預設組合必須走原流程。

改了編碼、路由、能量或 fitness 的規則卻漏改快速評估時，這支測試會失敗。
"""

from __future__ import annotations

import contextlib
import io
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import Problem.services.evaluation_kernels as kernels
import Algorithm.core.Algorithm as algorithm_module
from Algorithm.core.fast_evaluation import create_segment
from Algorithm.ga.GA import GA
from Algorithm.ga.GApri import GApri
from Algorithm.gwo.GWO import GWO
from Algorithm.pso.PSO import PSO
from Algorithm.se.pooled_evaluator import use_processes
from Algorithm.se.quantum_region_se.QuantumRegionSE import QuantumRegionSE
from Algorithm.se.quantum_region_se.QuantumRegionSEPri import QuantumRegionSEPri
from Algorithm.se.sets.SA_SETS import SA_SETS
from Problem.Problem import Problem
from Problem.services import FitnessService, FitnessServiceV2
from State.initialization import random_priority_coding, random_sensor_coding
from State.PriorityEncoding import PriorityEncoding

SENSORS = TARGETS = 40


def make_problem(energy_scale=1.0, stale_capacity=False, fitness_type=FitnessServiceV2):
    np.random.seed(5)
    random.seed(5)
    problem = Problem(B=60, S=SENSORS, T=TARGETS, F=10, FILE=None)
    problem.fitness_service = fitness_type(problem)
    rng = np.random.default_rng(5)
    if energy_scale < 1.0:
        problem.energy = problem.energy * energy_scale * rng.uniform(0.1, 1.0, SENSORS)
        problem.energy[problem.target_sensor_mask[0] > 0] *= 0.0 if stale_capacity else 1.0
        if not stale_capacity:
            problem.build_capacities()
        problem.prepare_coding_cache()
    return problem


def check_candidates(fitness_type):
    """滿電到快沒電；容量表過期時會出現電量變負與周圍全沒電的 target。"""
    seen = {"capacity_failed": 0, "uncovered": 0, "energy_negative": 0, "feasible": 0}
    rng, py_random = np.random.default_rng(1), random.Random(1)
    for scale, stale in ((1.0, False), (0.05, False), (0.004, False), (0.001, True)):
        problem = make_problem(scale, stale, fitness_type)
        segment = create_segment(problem)
        assert segment is not None
        groups = {}  # 每種編碼的 (評估前的染色體, 解碼後的 code, 分數)，最後整群再算一次
        for index in range(150):
            for candidate in (
                random_sensor_coding(problem, rng, py_random),
                random_priority_coding(problem, rng),
            ):
                if index % 3 == 0:
                    candidate.code[1::2] = rng.integers(0, 2, SENSORS)  # 大量同分
                other = candidate.copy()
                fresh = candidate.copy()
                state = candidate.decode(problem)
                expected = np.asarray(problem.evaluate_state(state), dtype=float)
                before = other.code.copy()
                objectives = segment.evaluate(other)
                assert expected.tobytes() == objectives.tobytes(), (expected, objectives)
                np.testing.assert_array_equal(candidate.code, other.code)
                groups.setdefault(type(candidate), []).append((fresh, candidate.code, expected))

                uncovered = len(problem.find_uncovered_targets(state)) > 0
                negative = bool(np.any(problem.energy < problem.calculate_total_cost(state)))
                seen["capacity_failed"] += not np.array_equal(before, other.code)
                seen["uncovered"] += uncovered
                seen["energy_negative"] += negative
                seen["feasible"] += not uncovered and not negative
        for group in groups.values():
            candidates = [fresh for fresh, _, _ in group]
            for (fresh, code, expected), values in zip(group, segment.evaluate_many(candidates)):
                assert expected.tobytes() == values.tobytes(), (expected, values)
                np.testing.assert_array_equal(fresh.code, code)
        check_unusual_groups(segment, groups)
    assert all(seen.values()), f"some case was never exercised: {seen}"


def check_unusual_groups(segment, groups):
    """空的、編碼混用、同一個物件出現兩次，都要和逐條算相同。"""
    assert segment.evaluate_many([]) == []
    (first, *_), (second, *_) = ([fresh.copy() for fresh, _, _ in g[:3]] for g in groups.values())
    for candidates in ([first, second], [first, first, first], [second, second]):
        copies = [candidate.copy() for candidate in candidates]
        shared = {id(c): copy for c, copy in zip(candidates, copies)}
        expected = [segment.evaluate(shared[id(c)]) for c in candidates]
        actual = segment.evaluate_many(candidates)
        assert [x.tobytes() for x in expected] == [x.tobytes() for x in actual]


def run_once(algorithm_type, fitness_type, budget=400):
    problem = make_problem(fitness_type=fitness_type)
    with contextlib.redirect_stdout(io.StringIO()):
        result = algorithm_type(problem, seed=3).run(problem, budget=budget)
    state = result.best_state
    return (
        result.history.tobytes(), result.best_fitness.tobytes(), result.evaluations,
        state.levels.tobytes(), state.next_hops.tobytes(), state.tx_load.tobytes(),
        state.remaining_capacity.tobytes(), state.paths,
    )


def check_searches(fitness_type):
    """整段搜尋：原流程、快速評估（開／不開子程序）結果相同。"""
    for algorithm_type in (GA, GApri, PSO, GWO, SA_SETS, QuantumRegionSE, QuantumRegionSEPri):
        algorithm_module.create_segment = lambda problem: None
        try:
            expected = run_once(algorithm_type, fitness_type)
        finally:
            algorithm_module.create_segment = create_segment
        for forced in ("0", "1"):
            os.environ["WSN_SE_PROCESSES"] = forced
            assert run_once(algorithm_type, fitness_type) == expected, (
                algorithm_type.__name__, fitness_type.__name__, forced
            )
    del os.environ["WSN_SE_PROCESSES"]


def check_fallback():
    """計算規則被換掉時，一律不走快速評估。"""
    problem = make_problem()
    assert create_segment(problem) is not None

    for fitness_type in (FitnessService, FitnessServiceV2):
        class OtherFitness(fitness_type):
            def evaluate_state(self, state, debug=False):
                return super().evaluate_state(state, debug)

        problem.fitness_service = OtherFitness(problem)
        assert create_segment(problem) is None
        problem.fitness_service = fitness_type(problem)
        assert create_segment(problem) is not None

    problem.evaluate_state = lambda state: (0.0, 0.0, 0.0)
    assert create_segment(problem) is None
    del problem.evaluate_state

    original = PriorityEncoding._routing_base
    PriorityEncoding._routing_base = lambda self, problem: problem.energy_score
    try:
        assert create_segment(problem) is None
    finally:
        PriorityEncoding._routing_base = original

    module = sys.modules["State.SensorEncoding"]
    module.DEFAULT_SENSOR_ENCODING = "v4"
    try:
        assert create_segment(problem) is None
    finally:
        module.DEFAULT_SENSOR_ENCODING = "v1"
    assert create_segment(problem) is not None

    # 覆寫 update_best 的變體要看得到每一次評估，不能只有刷新最佳時才呼叫。
    calls = []

    class TracedGA(GA):
        def update_best(self, *args, **kwargs):
            calls.append(1)
            return super().update_best(*args, **kwargs)

    with contextlib.redirect_stdout(io.StringIO()):
        TracedGA(problem, seed=1).run(problem, budget=100)
    assert len(calls) == 100

    # 覆寫 evaluate 的變體也一樣，不能被整群評估繞過（子類別與直接換掉實例的函式）。
    for algorithm_type in (GA, PSO, GWO):
        calls.clear()

        class TracedEvaluate(algorithm_type):
            def evaluate(self, *args, **kwargs):
                calls.append(1)
                return super().evaluate(*args, **kwargs)

        patched = algorithm_type(problem, seed=1)
        original_evaluate = patched.evaluate
        patched.evaluate = lambda *a, **k: (calls.append(1), original_evaluate(*a, **k))[1]
        with contextlib.redirect_stdout(io.StringIO()):
            TracedEvaluate(problem, seed=1).run(problem, budget=100)
            assert len(calls) == 100, algorithm_type.__name__
            patched.run(problem, budget=100)
        assert len(calls) == 200, algorithm_type.__name__


def check_process_choice():
    """單獨跑時開子程序；自己是別人的子程序時不開。"""
    assert use_processes()
    with ProcessPoolExecutor(1) as pool:
        assert not pool.submit(use_processes).result()


def main():
    if not kernels.NUMBA_AVAILABLE:
        print("smoke_fast_evaluation_skipped: numba is not available")
        return
    for fitness_type in (FitnessService, FitnessServiceV2):
        check_candidates(fitness_type)
        check_searches(fitness_type)
    check_fallback()
    check_process_choice()
    print("smoke_fast_evaluation_ok")


if __name__ == "__main__":
    main()
