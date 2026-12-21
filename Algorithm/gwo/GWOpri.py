"""GWO-pri：GWO 的流程，染色體換成 PriorityEncoding。

和 GWO 只差三處：基因值域全部是 0–9，初始位置來自均勻隨機的 priority 染色體，
位置離散化成 PriorityEncoding。三隻領頭狼、a 由 2 降到 0 的流程都沿用 GWO。
2026-11-30 由 tmp/paper2023_pri_20261122/adapters.py 的 GWOpri 正式化。
"""

import numpy as np

from Algorithm.gwo.GWO import GWO
from State.PriorityEncoding import PriorityEncoding
from State.initialization import random_priority_coding


class GWOpri(GWO):
    """GWO 的流程，搜尋 PriorityEncoding 染色體。"""

    def __init__(self, DP, **kwargs):
        super().__init__(DP, **kwargs)
        self.domains = np.full(DP.SENSOR_NUMBER * 2, PriorityEncoding.RANK_PRECISION, dtype=int)

    def _initial_position(self, problem):
        return random_priority_coding(problem, self.rng).code / self.domains

    def _candidate(self, position):
        bounded = np.clip(position, 0.0, np.nextafter(1.0, 0.0))
        return PriorityEncoding(np.floor(bounded * self.domains).astype(int))


__all__ = ["GWOpri"]
