"""GA-pri：GA 的流程，染色體換成 PriorityEncoding。

和 GA 只差兩處：基因值域全部是 0–9，初始解用均勻隨機的 priority 染色體。
選擇、交配、突變、評估都沿用 GA。2026-11-30 由 tmp/paper2023_pri_20261122/adapters.py
的 GApri 正式化。
"""

import numpy as np

from Algorithm.ga.GA import GA
from State.PriorityEncoding import PriorityEncoding
from State.initialization import random_priority_coding


class GApri(GA):
    """GA 的流程，搜尋 PriorityEncoding 染色體。"""

    @staticmethod
    def _gene_domains(P):
        return np.full(P.SENSOR_NUMBER * 2, PriorityEncoding.RANK_PRECISION, dtype=int)

    def _create_state(self, P):
        return random_priority_coding(P, self.rng)


__all__ = ["GApri"]
