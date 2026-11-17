"""SI-SETSpri：SI_SETS 的市場流程（選池、EN 更新），染色體換成 PriorityEncoding、不分區。

PriorityEncoding 每顆 sensor 兩個基因 [開啟 a, 路由 b]，值都在 0–9，level 由
解碼器貪婪決定，所以和 SI_SETS 有三處不同：

* 初始解：均勻隨機。CCS 寫的是 level，這個編碼沒有 level。
* 不分區：identity sensor 不選、``align_region`` 不動解；h 個區域只剩各自的 goods pool。
* 突變：1–3 組，每組改開啟、路由或兩者，新值都是 0–9。

函式一覽（依檔案順序）：

* ``SI_SETSpri``（繼承 SI_SETS）：SI_SETS 的流程，搜尋 PriorityEncoding 染色體，不做區域對齊
  * ``__init__``：SI_SETS 的初始化，但 identity sensor 數設 0（不分區）
  * ``create_candidate``：產生均勻隨機的 priority 染色體
  * ``align_region``：不分區：原樣回傳，不改解
  * ``mutate_candidate``：隨機挑 1–3 顆 sensor（90/5/5），每顆三選一：改開啟＋路由、只改開啟、只改路由
"""

from __future__ import annotations

from Algorithm.se.si_sets.SI_SETS import SI_SETS
from State.PriorityEncoding import PriorityEncoding
from State.initialization import random_priority_coding


class SI_SETSpri(SI_SETS):
    """SI_SETS 的流程，搜尋 PriorityEncoding 染色體，不做區域對齊。"""

    def __init__(self, problem, n=8, h=4, w=8, mu=0.4, seed=None):
        """SI_SETS 的初始化，但 identity sensor 數設 0（不分區）。"""
        super().__init__(problem, n=n, h=h, w=w, mu=mu, seed=seed)
        # 不分區：不選 identity sensor（select_identity_sensors 會回傳空串列）。
        self.identity_bit_count = 0

    def create_candidate(self, problem, region=None):
        """產生均勻隨機的 priority 染色體；``region`` 不使用（不做區域對齊）。"""
        return random_priority_coding(problem, self.rng)

    def align_region(self, problem, candidate, region):
        """不分區：原樣回傳，不改解。"""
        return candidate

    def mutate_candidate(self, problem, candidate):
        """隨機挑 1–3 顆 sensor（90/5/5），每顆三選一：改開啟＋路由、只改開啟、只改路由。

        新值都是 0–9 均勻抽。直接修改並回傳 ``candidate``。
        """
        for _ in range(self.random.choice(self.MUTATION_COUNTS)):
            gene_id = self.random.randrange(self.code_length)
            first_id = gene_id - gene_id % 2  # 該 sensor 的開啟基因位置（偶數格）
            first_range = PriorityEncoding.RANK_PRECISION
            second_range = PriorityEncoding.RANK_PRECISION
            operation = self.random.randint(0, 2)  # 0＝兩個都改、1＝只改開啟、2＝只改路由
            if operation in (0, 1):
                candidate.code[first_id] = self.random.randrange(first_range)
            if operation in (0, 2):
                candidate.code[first_id + 1] = self.random.randrange(second_range)
        return candidate


__all__ = ["SI_SETSpri"]
