"""Named hyper-parameter sets for the thesis algorithms.

Run with ``--param-set paper2023`` (default) or ``--param-set tpe``.
Algorithms listed here take their parameters from the chosen set; every other
algorithm keeps its ``experiments.presets`` parameters.

paper2023
    2023 thesis section 4.1: GA 30 / 0.8 / 0.1; PSO 60 particles,
    w 0.7968, c1 = c2 = 1.4962 (vmax 0.2 from the 2023 thesis code, as in
    tmp/final_paper_1109); GWO 60 wolves; SE family n 8, h 4, w 2.
    Quantum Region SE is not in the 2023 thesis: n 8, h 4 follow the SE
    setting, rotation 0.20*pi and floor 0.01 are the current defaults
    (w is kept for the preset name but does not control evaluations).
    The priority versions use the same values as their sensing versions
    (sa_setspri: SA-SETS market on PriorityEncoding, no partition).

tpe
    Optuna TPE tuning on the RLTRAIN maps (never MAP01-06), objective is
    the WSN lifetime; see tmp/tpe_1206/.  Tuned 2026-12-06/07: 30 trials on
    RLTRAIN01-10 (GWO 15, one parameter); the set holds the best TPE trial
    on those maps, never the paper2023 trial and with no re-check on other
    maps (exact values as run, rotation in radians;
    tmp/tpe_1206/<algo>/final.json).
    Before 2026-12-08 ga, pso, sa_sets and quantum_region_se held the
    winner of a re-check on RLTRAIN11-30 instead (ga n50 cu0.95 mu0.846,
    pso n80 w0.2 c1 2.7 c2 1.2 vmax 0.962, sa_sets n26, quantum_region_se
    n22 h2 rotation 0.471*pi floor 0.0091).
"""

import numpy as np

DEFAULT_PARAM_SET = "paper2023"

_GA = {"n": 30, "cu": 0.8, "mu": 0.1}
_PSO = {"n": 60, "w": 0.7968, "c1": 1.4962, "c2": 1.4962, "vmax": 0.2}
_GWO = {"n": 60}
_QRSE = {"n": 8, "h": 4, "w": 4, "rotation": 0.20 * np.pi, "probability_floor": 0.01}

PARAM_SETS = {
    "paper2023": {
        "ga": dict(_GA),
        "pso": dict(_PSO),
        "gwo": dict(_GWO),
        "sa_sets": {"n": 8, "h": 4, "w": 2, "mu": 0.4},
        "quantum_region_se": dict(_QRSE),
        "ga_pri": dict(_GA),
        "pso_pri": dict(_PSO),
        "gwo_pri": dict(_GWO),
        "sa_setspri": {"n": 8, "h": 4, "w": 2, "mu": 0.4},
        "quantum_region_se_pri": dict(_QRSE),
    },
    "tpe": {
        "ga": {"n": 55, "cu": 0.9, "mu": 0.9821885315100701},
        "pso": {"n": 70, "w": 0.35000000000000003, "c1": 2.5, "c2": 1.4000000000000001, "vmax": 0.8322777449768902},
        "gwo": {"n": 90},
        "sa_sets": {"n": 28, "h": 2, "w": 3, "mu": 1.0},
        "quantum_region_se": {"n": 10, "h": 3, "w": 4, "rotation": 1.1569034232450237, "probability_floor": 0.0033086642526564906},
        "ga_pri": {"n": 55, "cu": 0.9, "mu": 0.9821885315100701},
        "pso_pri": {"n": 15, "w": 0.2, "c1": 2.5, "c2": 2.4000000000000004, "vmax": 0.6013876966504209},
        "gwo_pri": {"n": 80},
        "sa_setspri": {"n": 18, "h": 4, "w": 2, "mu": 0.9500000000000001},
        "quantum_region_se_pri": {"n": 4, "h": 7, "w": 4, "rotation": 1.1451624999283028, "probability_floor": 0.004482792362634926},
    },
}

PARAM_SET_CHOICES = tuple(PARAM_SETS)


def param_set_params(name, param_set):
    """The set's parameters for ``name``, or None when the set does not list it."""
    try:
        table = PARAM_SETS[param_set]
    except KeyError as error:
        raise ValueError(f"unknown param set: {param_set}") from error
    if name in table:
        return dict(table[name])
    if any(name in other for other in PARAM_SETS.values()):
        raise ValueError(f"param set {param_set!r} has no parameters for {name!r} yet")
    return None
