"""Space Net Optimization on the shared sensor chromosome."""

import numpy as np

from Algorithm.core.Algorithm import Algorithm
from Algorithm.sno.space_net import SpaceNetOptimizer
from State.SensorEncoding import SensorEncoding


class SNO(Algorithm):
    """Run :class:`SpaceNetOptimizer` on SensorEncoding.

    SNO searches positions in [0, 1]^(2N). As in PSO, each coordinate is
    mapped to its gene's integer domain (sensing option or routing rank)
    before decode and evaluation; SNO minimizes the negated fitness.
    Defaults were tuned for this WSN problem (Optuna TPE, 100 trials,
    budget 10000, fitness v3, 96 validation snapshots outside MAP01-06;
    tmp/sno_tune). The paper's TPE settings were n_s 190 -> 19,
    n_x 19 -> 38, n_p 9^2, rho_max 0.7, alpha 0.5, beta 0.1, cs 2.0,
    cx 2.5, n_a,max 5; SpaceNetOptimizer keeps those as its defaults.
    """

    def __init__(
        self,
        DP,
        n_s=40,
        n_s_end=4,
        n_x=6,
        n_x_end=4,
        n_p=25,
        rho_max=0.2,
        alpha=0.5,
        beta=0.19228474299219128,
        cs=0.75,
        cx=0.5,
        na_max=1,
        adapt=True,
        seed=None,
    ):
        super().__init__(seed=seed)
        self.params = dict(
            n_s=n_s, n_s_end=n_s_end, n_x=n_x, n_x_end=n_x_end, n_p=n_p,
            rho_max=rho_max, alpha=alpha, beta=beta, cs=cs, cx=cx,
            na_max=na_max, adapt=adapt,
        )
        # Validate once at construction time.
        SpaceNetOptimizer(**self.params)
        self.domains = np.full(
            DP.SENSOR_NUMBER * 2, SensorEncoding.RANK_PRECISION, dtype=int
        )
        self.domains[0::2] = DP.radius_option_counts
        if np.any(self.domains <= 0):
            raise ValueError("all sensor gene domains must be positive")
        DP.prepare_coding_cache()

    def _candidate(self, position):
        bounded = np.clip(position, 0.0, np.nextafter(1.0, 0.0))
        return SensorEncoding(np.floor(bounded * self.domains).astype(int))

    def search(self, P, budget, state=None):
        if budget < 1:
            raise ValueError("budget must be positive")
        self.evatime = 0
        self.history = np.empty(budget, dtype=float)

        x0 = None
        if isinstance(state, SensorEncoding):
            code = np.asarray(state.code, dtype=int)
            if code.shape != self.domains.shape or np.any(code < 0) or np.any(
                code >= self.domains
            ):
                raise ValueError("initial SensorEncoding has invalid gene values")
            x0 = (code + 0.5) / self.domains

        def objective(position):
            value = self.score(P, self._candidate(position))
            self.history[self.evatime - 1] = self.fitness
            return -value

        def report(optimizer):
            self.on_iteration_finish(
                problem=P, state=self.best_state,
                iteration=optimizer.iterations - 1, run=0,
                best_value=self.best_objectives.copy(), fitness=self.fitness,
            )

        optimizer = SpaceNetOptimizer(rng=self.next_seed(), **self.params)
        dim = len(self.domains)
        optimizer.minimize(
            objective, np.zeros(dim), np.ones(dim), budget,
            x0=x0, on_iteration=report,
        )
        self.iterations_completed = optimizer.iterations
        self.history = self.history[: self.evatime]
        return self.best_state.copy()
