"""Space Net Optimization for box-constrained minimization.

Follows Tsai, Yang, Tang, Hsu, "Space Net Optimization for Single Objective
Bound Constrained Problems," IEEE TEVC 30(5), 2026 (Algorithm 1, Eqs. 2-12).
The optimizer only sees a real vector and a scalar objective, so any problem
can use it by supplying ``f(x)`` and the box ``[lower, upper]``.

Details the paper leaves open, and the choice made here:

- Region layout: ``n_p`` must be a perfect square; the k x k grid gives
  (k-1)^2 regions of four neighbouring elastic points (paper's h_b).  The
  paper's extra h_a regions for non-square n_p are not specified enough to
  build, so non-square n_p is rejected.
- Tournament T(r) inside a region: two random corners, keep the better one.
- top-rho: rho = lambda(phi)^{rho_max}_{0.1} is a fraction of n_p; the pool is
  the ceil(rho * n_p) best elastic points.
- The phi < delta^cs (RS) and phi < delta^cx (PS) choice is drawn once per new
  solution, not once per dimension.
- r1 != r2 != the solution being updated whenever the population is large
  enough; smaller populations fall back to any members.
- Values outside the box are redrawn uniformly inside it (official C++ code).
- Population targets of Eq. 11 are rounded to the nearest integer.
- Adaptation of alpha_i / beta_i: the paper (ablation "Adaption") only says
  each region keeps a historical memory of good settings.  With
  ``adapt=True`` each region keeps one SHADE-style memory: alpha ~ N(M_a, 0.1)
  clipped to [0, 1], beta ~ Cauchy(M_b, 0.1) redrawn while <= 0 and clipped
  at 1; settings that improved on their parent update the memory with
  improvement-weighted mean (alpha) and Lehmer mean (beta) at the end of each
  iteration.  RS uses the selected region's memory; PS uses one extra shared
  memory slot; SNA reuses the alpha/beta of the solution that triggered it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class _BudgetExhausted(Exception):
    pass


@dataclass
class SNOResult:
    x: np.ndarray
    f: float
    evaluations: int
    iterations: int
    history: np.ndarray = field(repr=False)


def _lam(phi, a, b):
    """lambda(phi)^b_a = a + phi * (b - a) (paper Table I)."""
    return a + phi * (b - a)


def _normalize(values):
    values = np.asarray(values, dtype=float)
    low, high = values.min(), values.max()
    if high - low <= 0:
        return np.zeros_like(values)
    return (values - low) / (high - low)


class SpaceNetOptimizer:
    """Minimize ``f`` over ``[lower, upper]`` with SNO."""

    def __init__(
        self,
        n_s=190,
        n_s_end=19,
        n_x=19,
        n_x_end=38,
        n_p=81,
        rho_max=0.7,
        alpha=0.5,
        beta=0.1,
        cs=2.0,
        cx=2.5,
        na_max=5,
        adapt=True,
        rng=None,
    ):
        k = int(round(math.sqrt(n_p)))
        if k * k != n_p or k < 2:
            raise ValueError("n_p must be a perfect square of at least 4")
        for name, value in (("n_s", n_s), ("n_s_end", n_s_end),
                            ("n_x", n_x), ("n_x_end", n_x_end)):
            if int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.1 <= rho_max <= 1:
            raise ValueError("rho_max must lie in [0.1, 1]")
        if int(na_max) != na_max or na_max < 1:
            raise ValueError("na_max must be a positive integer")
        self.n_s_init, self.n_s_end = int(n_s), int(n_s_end)
        self.n_x_init, self.n_x_end = int(n_x), int(n_x_end)
        self.n_p = int(n_p)
        self.rho_max = float(rho_max)
        self.alpha_init = float(alpha)
        self.beta_init = float(beta)
        self.cs = float(cs)
        self.cx = float(cx)
        self.na_max = int(na_max)
        self.adapt = bool(adapt)
        self.rng = np.random.default_rng(rng)

        self.regions = np.array(
            [
                [a * k + b, a * k + b + 1, (a + 1) * k + b, (a + 1) * k + b + 1]
                for a in range(k - 1)
                for b in range(k - 1)
            ],
            dtype=int,
        )
        self.h = len(self.regions)

    # ------------------------------------------------------------------
    # evaluation and bookkeeping
    # ------------------------------------------------------------------
    def _eval(self, x):
        if self.evals >= self.max_evals:
            raise _BudgetExhausted
        value = float(self.f(x))
        self.evals += 1
        if value < self.best_f:
            self.best_f = value
            self.best_x = x.copy()
        self.history.append(self.best_f)
        return value

    @property
    def delta(self):
        return min(1.0, self.evals / self.max_evals)

    def _repair(self, x):
        bad = (x < self.lower) | (x > self.upper)
        if np.any(bad):
            x = x.copy()
            x[bad] = self.rng.uniform(self.lower[bad], self.upper[bad])
        return x

    def _uniform(self, count):
        return self.rng.uniform(self.lower, self.upper, (count, self.d))

    def _crossover(self, base, mutant, alpha):
        """DE binomial crossover (Eq. 4): keep base where phi_c >= alpha."""
        take = self.rng.random(self.d) < alpha
        take[self.rng.integers(self.d)] = True
        return np.where(take, mutant, base)

    def _pick_two(self, size, exclude=None):
        """Two distinct indices in [0, size), both != exclude when possible."""
        if exclude is not None and size >= 3:
            r1, r2 = self.rng.choice(size - 1, 2, replace=False)
            return int(r1 + (r1 >= exclude)), int(r2 + (r2 >= exclude))
        if size >= 2:
            r1, r2 = self.rng.choice(size, 2, replace=False)
            return int(r1), int(r2)
        return 0, 0

    # ------------------------------------------------------------------
    # alpha / beta memories (slot h is the PS slot)
    # ------------------------------------------------------------------
    def _sample_params(self, slot):
        if not self.adapt:
            return self.alpha_init, self.beta_init
        alpha = float(np.clip(self.rng.normal(self.mem_alpha[slot], 0.1), 0, 1))
        beta = 0.0
        while beta <= 0:
            beta = self.mem_beta[slot] + 0.1 * math.tan(
                math.pi * (self.rng.random() - 0.5)
            )
        return alpha, min(beta, 1.0)

    def _record_success(self, slot, alpha, beta, gain):
        if self.adapt and gain > 0:
            self.success[slot].append((alpha, beta, gain))

    def _update_memories(self):
        if not self.adapt:
            return
        for slot, records in enumerate(self.success):
            if not records:
                continue
            a, b, w = (np.array(v, dtype=float) for v in zip(*records))
            w = w / w.sum()
            self.mem_alpha[slot] = float(np.sum(w * a))
            self.mem_beta[slot] = float(np.sum(w * b * b) / np.sum(w * b))
            records.clear()

    # ------------------------------------------------------------------
    # operators
    # ------------------------------------------------------------------
    def _top_rho_point(self):
        rho = _lam(self.rng.random(), 0.1, self.rho_max)
        count = max(1, math.ceil(rho * self.n_p))
        order = np.argsort(self.fp)[:count]
        return self.p[self.rng.choice(order)]

    def _expected_value(self):
        """Eq. 2."""
        delta = self.delta
        ratio = _normalize(self.Ib / self.Ia)
        gain = self.fp_prev - self.fp
        improvement = _normalize(gain[self.regions].sum(axis=1))
        best = _normalize(self.fp[self.regions].min(axis=1))
        self.fp_prev = self.fp.copy()
        return ratio + improvement + _lam(delta, 2.0, 1.0) * (1.0 - best)

    def _select_region(self, e):
        keep = max(1, int(round(_lam(self.delta, 1.0, 0.1) * self.h)))
        top = np.argsort(-e)[:keep]
        weights = e[top]
        if weights.sum() <= 0:
            return int(self.rng.choice(top))
        return int(self.rng.choice(top, p=weights / weights.sum()))

    def _reference_point(self, region):
        """Eq. 3."""
        corners = self.regions[region]
        if self.rng.random() < _lam(self.delta, 1.0, 0.1):
            a, b = self.rng.choice(corners, 2, replace=False)
            return self.p[a if self.fp[a] <= self.fp[b] else b]
        return self.p[corners[np.argmin(self.fp[corners])]]

    def _region_search(self, e):
        """Eqs. 3-5: one new candidate per explorer, from the old s."""
        trials = []
        visited = np.zeros(self.h, dtype=bool)
        n_s = len(self.s)
        for i in range(n_s):
            region = self._select_region(e)
            visited[region] = True
            ref = self._reference_point(region)
            alpha, beta = self._sample_params(region)
            r1, r2 = self._pick_two(n_s, exclude=i)
            if self.rng.random() < self.delta ** self.cs:
                mutant = ref + beta * (self.s[r1] - self.s[r2])
            else:
                mutant = self.s[i] + beta * (ref - self.s[r1])
            u = self._repair(self._crossover(self.s[i], mutant, alpha))
            fu = self._eval(u)
            trials.append((i, u, fu, region, alpha, beta))

        self.Ia = np.where(visited, self.Ia + 1, 1)
        self.Ib = np.where(visited, 1, self.Ib + 1)

        new_s, new_fs = self.s.copy(), self.fs.copy()
        for i, u, fu, region, alpha, beta in trials:
            if fu < self.fs[i]:
                self._record_success(region, alpha, beta, self.fs[i] - fu)
                new_s[i], new_fs[i] = u, fu
        return new_s, new_fs, trials

    def _space_net_adjustment(self, nu, f_nu, alpha, beta):
        """Eqs. 7-10."""
        n_a = max(1, math.ceil(self.na_max * self.delta))
        dist = np.linalg.norm(self.p - nu, axis=1)
        nearest = np.argsort(dist)[:n_a]
        pool = np.vstack([self.s, self.x])
        for rank, j in enumerate(nearest):
            if rank == 0:
                q, fq = nu, f_nu
            else:
                r1, r2 = self._pick_two(len(pool))
                diff = pool[r1] - pool[r2]
                pa = nu + beta * diff
                pb = self.p[j] + beta * (nu - self.p[j]) + beta * diff
                qa = self._repair(self._crossover(self.p[j], pa, alpha))
                qb = self._repair(self._crossover(self.p[j], pb, alpha))
                target = nu if self.rng.random() < self.delta else self.p[j]
                closer_a = np.linalg.norm(qa - target) < np.linalg.norm(qb - target)
                q = qa if closer_a else qb
                fq = self._eval(q)
            if fq < self.fp[j]:
                self.p[j] = q
                self.fp[j] = fq

    def _point_search_one(self, v, fv):
        """Eq. 6: one new miner, written to v only if it beats the old x."""
        n_x = len(self.x)
        k = int(self.rng.integers(n_x))
        alpha, beta = self._sample_params(self.h)
        r1, r2 = self._pick_two(n_x, exclude=k)
        if self.rng.random() < self.delta ** self.cx:
            mutant = self._top_rho_point() + beta * (self.x[r1] - self.x[r2])
        else:
            mutant = self.x[k] + beta * (self.x[r1] - self.x[r2])
        cand = self._repair(self._crossover(self.x[k], mutant, alpha))
        fc = self._eval(cand)
        if fc < self.fx[k]:
            self._record_success(self.h, alpha, beta, self.fx[k] - fc)
            if fc < fv[k]:
                v[k], fv[k] = cand, fc
        return cand, fc, alpha, beta

    def _population_adjustment(self, s, fs, x, fx):
        """Eqs. 11-12."""
        delta = self.delta
        ratio = delta ** (1 - math.sqrt(delta))
        target_s = max(1, int(round(_lam(ratio, self.n_s_init, self.n_s_end))))
        target_x = max(1, int(round(_lam(ratio, self.n_x_init, self.n_x_end))))
        if len(s) > target_s:
            keep = np.argsort(fs)[:target_s]
            s, fs = s[keep], fs[keep]
        add_x, add_f = [], []
        while len(x) + len(add_x) < target_x:
            top = self._top_rho_point()
            noise = self.rng.uniform(self.lower, self.upper)
            mix = delta**2 * top + (1 - delta**2) * noise
            vp = np.where(self.rng.random(self.d) < 0.5, mix, top)
            add_x.append(vp)
            add_f.append(self._eval(vp))
        if add_x:
            x = np.vstack([x, add_x])
            fx = np.concatenate([fx, add_f])
        return s, fs, x, fx

    # ------------------------------------------------------------------
    # main loop (Algorithm 1)
    # ------------------------------------------------------------------
    def minimize(self, f, lower, upper, max_evals, x0=None, on_iteration=None):
        lower = np.asarray(lower, dtype=float).reshape(-1)
        upper = np.asarray(upper, dtype=float).reshape(-1)
        if lower.shape != upper.shape or np.any(upper <= lower):
            raise ValueError("lower and upper must describe a non-empty box")
        if int(max_evals) < 1:
            raise ValueError("max_evals must be positive")
        self.f = f
        self.lower, self.upper, self.d = lower, upper, len(lower)
        self.max_evals = int(max_evals)
        self.evals = 0
        self.iterations = 0
        self.history = []
        self.best_f, self.best_x = math.inf, None

        self.mem_alpha = np.full(self.h + 1, self.alpha_init)
        self.mem_beta = np.full(self.h + 1, self.beta_init)
        self.success = [[] for _ in range(self.h + 1)]
        self.Ia = np.ones(self.h)
        self.Ib = np.ones(self.h)

        self.s = np.empty((0, self.d))
        self.x = np.empty((0, self.d))
        try:
            # Initialization: space net, explorers, miners.
            self.p = self._uniform(self.n_p)
            self.fp = np.full(self.n_p, math.inf)
            for j in range(self.n_p):
                self.fp[j] = self._eval(self.p[j])
            self.fp_prev = self.fp.copy()
            self.s = self._uniform(self.n_s_init)
            if x0 is not None:
                self.s[0] = np.clip(np.asarray(x0, dtype=float), lower, upper)
            self.fs = np.array([self._eval(v) for v in self.s])
            self.x = self._uniform(self.n_x_init)
            self.fx = np.array([self._eval(v) for v in self.x])

            while True:
                e = self._expected_value()
                u, fu, trials = self._region_search(e)
                for _, trial, f_trial, _, alpha, beta in trials:
                    self._space_net_adjustment(trial, f_trial, alpha, beta)
                v, fv = self.x.copy(), self.fx.copy()
                for _ in range(len(self.x)):
                    cand, fc, alpha, beta = self._point_search_one(v, fv)
                    self._space_net_adjustment(cand, fc, alpha, beta)
                u, fu, v, fv = self._population_adjustment(u, fu, v, fv)
                self.s, self.fs, self.x, self.fx = u, fu, v, fv
                self._update_memories()
                self.iterations += 1
                if on_iteration is not None:
                    on_iteration(self)
        except _BudgetExhausted:
            pass

        return SNOResult(
            x=self.best_x.copy(),
            f=self.best_f,
            evaluations=self.evals,
            iterations=self.iterations,
            history=np.asarray(self.history, dtype=float),
        )


__all__ = ["SpaceNetOptimizer", "SNOResult"]
