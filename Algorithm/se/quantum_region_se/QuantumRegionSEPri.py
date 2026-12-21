"""Q-Region-SE-pri：Q-Region-SE 的流程，染色體換成 PriorityEncoding（解碼跟預設版本）。

和 QuantumRegionSE 只差兩處：初始解用均勻隨機的 priority 染色體，每個基因的
Q-dit 都是 10 個選項。2026-11-30 從 QuantumRegionSE.py 拆出成獨立檔案。
"""

from __future__ import annotations

import numpy as np

from Algorithm.se.quantum_region_se.QuantumRegionSE import QuantumRegionSE
from State.PriorityEncoding import PriorityEncoding
from State.initialization import random_priority_coding


class QuantumRegionSEPri(QuantumRegionSE):
    """The same search with PriorityEncoding chromosomes."""

    def create_candidate(self, problem, region=None):
        candidate = random_priority_coding(problem, self.rng)
        return PriorityEncoding(candidate.code)

    def initialize_market(self, problem, initial_state=None):
        super().initialize_market(problem, initial_state)
        domains = np.full(2 * problem.SENSOR_NUMBER, PriorityEncoding.RANK_PRECISION, dtype=int)
        self._initialize_regions(domains)


__all__ = ["QuantumRegionSEPri"]
