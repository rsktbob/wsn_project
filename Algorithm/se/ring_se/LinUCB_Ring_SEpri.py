"""LinUCB-Ring-SEpri：LinUCB_Ring_SE 的流程，染色體換成 PriorityEncoding。

初始解與突變和 Ring_SEpri 相同（2026-10-13 起用同一個 PriorityEncoding）。

函式一覽（依檔案順序）：

* ``LinUCB_Ring_SEpri``（繼承 LinUCB_Ring_SE）：LinUCB_Ring_SE，搜尋 PriorityEncoding 染色體
  * ``create_candidate``：產生均勻隨機的 priority 染色體
  * ``mutate_candidate``：在範圍內重抽 k 顆 sensor 的開啟基因，以及 3k 顆 sensor 的路由基因（同 Ring_SEpri）
"""

from __future__ import annotations

from Algorithm.se.ring_se.LinUCB_Ring_SE import LinUCB_Ring_SE
from State.PriorityEncoding import PriorityEncoding
from State.initialization import random_priority_coding


class LinUCB_Ring_SEpri(LinUCB_Ring_SE):
    """LinUCB_Ring_SE，搜尋 PriorityEncoding 染色體。"""

    # 路由基因突變顆數 = 開啟基因突變顆數 × 3
    ROUTING_MUTATION_MULTIPLIER = 3

    def create_candidate(self, problem, region=None):
        """產生均勻隨機的 priority 染色體；解碼器本身就會盡量覆蓋所有 target。"""
        return random_priority_coding(problem, self.rng)

    def mutate_candidate(self, problem, candidate, sensor_span):
        """在範圍內重抽 k 顆 sensor 的開啟基因，以及 3k 顆 sensor 的路由基因（同 Ring_SEpri）。

        k 是 1–3（90/5/5），兩種基因一定都會突變，新值都是 0–9。
        開啟基因的 k 顆可重複抽；路由基因的 3k 顆從同一範圍不重複抽
        （範圍比 3k 小就整個範圍都改）。直接修改並回傳 ``candidate``。
        """
        _, left_sensor, right_sensor = sensor_span
        mutation_count = self.random.choice(self.MUTATION_COUNTS)
        for _ in range(mutation_count):
            sensor_id = self.random.randrange(left_sensor, right_sensor)
            candidate.code[sensor_id * 2] = self.random.randrange(
                PriorityEncoding.RANK_PRECISION
            )
        scope = range(left_sensor, right_sensor)
        routing_count = min(self.ROUTING_MUTATION_MULTIPLIER * mutation_count, len(scope))
        for sensor_id in self.random.sample(scope, routing_count):
            candidate.code[sensor_id * 2 + 1] = self.random.randrange(
                PriorityEncoding.RANK_PRECISION
            )
        return candidate


__all__ = ["LinUCB_Ring_SEpri"]
