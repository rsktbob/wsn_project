"""Final Q-Region-SE: Q-dit regions and SA-SETS selection after investment.

Ported from the 2026-11-10 ``QRegionE_Swap2_SASelect_A`` experiment.
Every searcher observes each region once and evaluates both complementary
crossover children. The region's historical best and current worst child drive
a Givens rotation; a two-region SA-SETS tournament then chooses which child
the searcher may accept. Regions are probability distributions over the full
chromosome, not identity-sensor partitions.
"""

from __future__ import annotations

import numpy as np
from scipy.special import betainc

from Algorithm.se.BaseSE import BaseSE
from Algorithm.se.pooled_evaluator import PooledEvaluator
from State.PriorityEncoding import PriorityEncoding
from State.SensorEncoding import SensorEncoding
from State.initialization import random_priority_coding, random_sensor_coding


class _FinalSensorEncoding(SensorEncoding):
    """Keep the v4 decoder used by the recorded final experiment."""

    def decode(self, problem):
        return self.decodev4(problem)


class _FinalPriorityEncoding(PriorityEncoding):
    """Keep the v2 decoder used by the recorded final experiment."""

    def decode(self, problem):
        return self.decodev2(problem)


class QuantumRegionSE(BaseSE):
    """SensorEncoding version of the final Quantum Region SE algorithm."""

    IMPROVEMENT_TOLERANCE = 1e-12
    ADAPTIVE_STEP = 0.001
    TOURNAMENT_SIZE = 2

    def __init__(self, problem, n=8, h=4, w=4, rotation=0.20 * np.pi,
                 probability_floor=0.01, seed=None):
        # ``w`` remains in the experimental preset/name. This variant always
        # observes each region once and evaluates two children per observation.
        super().__init__(problem, n=n, h=h, w=w, mu=0.0,
                         code_length=problem.SENSOR_NUMBER * 2, seed=seed)
        self.rotation = float(rotation)
        self.probability_floor = float(probability_floor)
        self.evaluator = PooledEvaluator()

    def create_candidate(self, problem, region=None):
        candidate = random_sensor_coding(problem, self.rng, self.random)
        return _FinalSensorEncoding(candidate.code)

    def crossover_points(self):
        difference = 2
        midpoint = self.code_length // 2
        if midpoint <= difference or self.code_length - difference <= midpoint:
            return None
        left = self.random.randint(difference, midpoint - difference)
        right = self.random.randint(
            midpoint - difference, self.code_length - difference,
        )
        return left, right

    def initialize_market(self, problem, initial_state=None):
        super().initialize_market(problem, initial_state)
        domains = np.empty(2 * problem.SENSOR_NUMBER, dtype=int)
        domains[0::2] = problem.radius_option_counts
        domains[1::2] = SensorEncoding.RANK_PRECISION
        self._initialize_regions(domains)

    def _initialize_regions(self, domains):
        self.domains = domains
        self.valid = np.arange(domains.max()) < domains[:, None]
        self.amplitude_floor = np.sqrt(np.minimum(self.probability_floor, 1 / domains))
        prior = np.where(self.valid, 1 / np.sqrt(domains)[:, None], 0.0)
        self.q_amplitudes = np.repeat(prior[None], self.h, axis=0)
        self.region_best_codes = [None] * self.h
        self.region_best_fitness = np.full(self.h, -np.inf)
        self.ta = np.ones(self.h)
        self.tb = np.ones(self.h)

    def arrange_resources(self, problem):
        self.evaluator.start(problem, self.h, self.next_seed)

    def close_market(self):
        self.evaluator.close()

    def evaluate_investments(self, problem, investments):
        return self.evaluator.evaluate(self, problem, investments)

    def observe(self, region):
        cumulative = np.cumsum(self.q_amplitudes[region] ** 2, axis=1)
        draw = self.rng.random((len(self.domains), 1)) * cumulative[:, -1:]
        return (cumulative < draw).sum(axis=1)

    def rotate(self, region, rows, target, observed):
        a = self.q_amplitudes[region]
        a_t, a_o = a[rows, target], a[rows, observed]
        radius = np.hypot(a_t, a_o)
        limit = np.arctan2(a_o, a_t) - np.arcsin(
            np.minimum(1.0, self.amplitude_floor[rows] / radius))
        angle = np.clip(limit, 0.0, self.rotation)
        cos, sin = np.cos(angle), np.sin(angle)
        a[rows, target] = a_t * cos + a_o * sin
        a[rows, observed] = a_o * cos - a_t * sin

    def vision_search(self, problem):
        searcher_fitness_before = self.searcher_fitness.copy()

        candidates = []
        for searcher_id in range(self.n):
            row = []
            for region in range(self.h):
                observed = self.observe(region)
                points = self.crossover_points()
                left, right = points if points else (0, self.code_length)
                child = self.searchers[searcher_id].copy()
                child.code[left:right] = observed[left:right]
                child2 = self.searchers[searcher_id].copy()
                child2.code[:] = observed
                child2.code[left:right] = self.searchers[searcher_id].code[left:right]
                row += [child, child2]
            candidates.append(row)
        fitness = self.evaluate_investments(problem, candidates).reshape(self.n, self.h, 2)

        for region in range(self.h):
            codes = [candidates[s][2 * region + k].code for s in range(self.n) for k in range(2)]
            scores = fitness[:, region, :].ravel()
            best = int(np.argmax(scores))
            if scores[best] > self.region_best_fitness[region] + self.IMPROVEMENT_TOLERANCE:
                self.region_best_fitness[region] = float(scores[best])
                self.region_best_codes[region] = codes[best].copy()
            worst = int(np.argmin(scores))
            if not self.region_best_fitness[region] > scores[worst]:
                continue
            target = np.asarray(self.region_best_codes[region], dtype=int)
            worst_code = np.asarray(codes[worst], dtype=int)
            genes = np.flatnonzero(target != worst_code)
            if len(genes):
                self.rotate(region, genes, target[genes], worst_code[genes])

        best = np.clip(np.nan_to_num(self.region_best_fitness, neginf=0.0), 0.0, 1.0)
        investment = np.clip(fitness.mean(axis=2).T, 0.0, 1.0)  # (h, n)
        region_mean = investment.mean(axis=1)
        total = float(region_mean.sum())
        share = (np.full(self.h, 1.0 / self.h) if total <= np.finfo(float).eps
                 else region_mean / total)
        expected = np.clip(best[:, None] * investment * share[:, None], 0.0, 1.0)
        probabilities = betainc(self.ta[:, None], self.tb[:, None], expected)
        selected = np.empty(self.n, dtype=int)
        for searcher_id in range(self.n):
            players = self.random.sample(range(self.h), self.TOURNAMENT_SIZE)
            selected[searcher_id] = max(players, key=lambda r: probabilities[r, searcher_id])
        self.selected_regions = selected

        progress = min(1.0, self.evatime / max(1, self.evaluation_limit))
        step = self.ADAPTIVE_STEP * (1.0 - progress)
        for region in selected:
            self.ta[int(region)] += step
            self.tb[np.arange(self.h) != int(region)] += step

        for searcher_id, region in enumerate(selected):
            k = int(np.argmax(fitness[searcher_id, region]))
            if fitness[searcher_id, region, k] > searcher_fitness_before[searcher_id]:
                self.searchers[searcher_id] = candidates[searcher_id][2 * region + k].copy()
                self.searcher_fitness[searcher_id] = fitness[searcher_id, region, k]


class QuantumRegionSEPri(QuantumRegionSE):
    """The same search with PriorityEncoding chromosomes."""

    def create_candidate(self, problem, region=None):
        candidate = random_priority_coding(problem, self.rng)
        return _FinalPriorityEncoding(candidate.code)

    def initialize_market(self, problem, initial_state=None):
        super().initialize_market(problem, initial_state)
        domains = np.full(2 * problem.SENSOR_NUMBER, PriorityEncoding.RANK_PRECISION, dtype=int)
        self._initialize_regions(domains)


__all__ = ["QuantumRegionSE", "QuantumRegionSEPri"]
