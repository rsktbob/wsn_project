"""PSO-pri：PSO 的流程，染色體換成 PriorityEncoding。

和 PSO 只差兩處：基因值域全部是 0–9，位置離散化成 PriorityEncoding。
速度、位置更新都沿用 PSO。2026-11-30 由 tmp/paper2023_pri_20261122/adapters.py
的 PSOpri 正式化。
"""

import numpy as np

from Algorithm.pso.PSO import PSO
from State.PriorityEncoding import PriorityEncoding


class PSOpri(PSO):
    """PSO 的流程，搜尋 PriorityEncoding 染色體。"""

    def __init__(self, DP, **kwargs):
        super().__init__(DP, **kwargs)
        self.domains = np.full(DP.SENSOR_NUMBER * 2, PriorityEncoding.RANK_PRECISION, dtype=int)

    def _candidate(self, position):
        bounded = np.clip(position, 0.0, np.nextafter(1.0, 0.0))
        return PriorityEncoding(np.floor(bounded * self.domains).astype(int))


__all__ = ["PSOpri"]
