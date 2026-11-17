"""Ring-SEpri：Ring_SE 的市場，染色體換成 PriorityEncoding。

市場、區段、交配和 :class:`Ring_SE` 完全相同：區段只決定這一筆交易的交配／突變
能動哪一段 sensor，不是把解空間切成不同部分。只有染色體不同：每顆 sensor 兩個
priority 基因（開啟順序看電量 E、路由順序看電量＋離 BS 遠近 E+F），
sensing level 由解碼器貪婪決定（見 :class:`State.PriorityEncoding.PriorityEncoding`）。

和 Ring_SE 不同的只有兩處：
* 初始解：均勻隨機（沒有 level，不做 CCS）。
* 突變：k 顆 sensor 改開啟基因、3k 顆 sensor 改路由基因（k＝1–3）。

其他 priority 版本 2026-10-13 已移到 ``legacy/priority_encoding/``。

函式一覽（依檔案順序）：

* ``Ring_SEpri``（繼承 Ring_SE）：Ring_SE，搜尋 PriorityEncoding 染色體
  * ``create_candidate``：產生均勻隨機的 priority 染色體
  * ``mutate_candidate``：在範圍內重抽 k 顆 sensor 的開啟基因，以及 3k 顆 sensor 的路由基因
"""

from __future__ import annotations

from Algorithm.se.ring_se.Ring_SE import Ring_SE
from State.PriorityEncoding import PriorityEncoding
from State.initialization import random_priority_coding


class Ring_SEpri(Ring_SE):
    """Ring_SE，搜尋 PriorityEncoding 染色體。

    同一顆 sensor 的兩個基因相鄰，所以區段交配（sensor 範圍 × 2）和 Ring_SE 一樣
    是整顆 sensor 一起換。
    """

    # 路由基因突變顆數 = 開啟基因突變顆數 × 3
    ROUTING_MUTATION_MULTIPLIER = 3

    def create_candidate(self, problem, region=None):
        """產生均勻隨機的 priority 染色體；解碼器本身就會盡量覆蓋所有 target。"""
        return random_priority_coding(problem, self.rng)

    def mutate_candidate(self, problem, candidate, sensor_span):
        """在範圍內重抽 k 顆 sensor 的開啟基因，以及 3k 顆 sensor 的路由基因。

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


__all__ = ["Ring_SEpri"]
