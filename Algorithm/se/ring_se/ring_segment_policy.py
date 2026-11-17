"""Ring 家族的逐組區段選擇：每組 searcher-good 交易各自選一個區段。

原本的 Ring_SE 讓每個 searcher 每回合選一個區段，它的 w 個 goods 都在
同一區交配。這裡改成每組交易各自決定：決策前先在每個區段用原本的 80/20
規則抽好一個範圍，再依「這個範圍裡 searcher 和 good 差在哪」選一個區段。
範圍大小、交配、突變、EN 更新都和 Ring_SE 相同（2026-10-13 起；之前 good 是 EE）。

* 有效差異：兩者在這顆 sensor 的基因不同，而且任一方解碼後有開這顆 sensor。
  兩邊都沒開的 sensor，改基因幾乎不會改變解（平坦比例分析）。
* 回饋：0.5 × [child1 比 searcher 好] + 0.5 × [child2 比 good 好]。

選區段的規則由子類別提供：``LinUCB_Ring_SE``（共用一個線性模型，跨 lifetime 段延續），
以及 ``Algorithm/se/rl/experiments`` 裡的 RL 實驗 env。子類別要實作兩個函式：

* ``_choose_segments(context, pairs)``：回傳每組交易選的區段編號（和 ``pairs`` 同順序）。
* ``_observe_round(context, pairs, choices, rewards, done)``：拿到這回合的回饋後更新模型。

D3QN 版（RL_Ring_SETS 系列）、v2 特徵與分級回饋、checkpoint 的 environment_contract
已在 2026-10-13 移到 ``legacy/rl_ring/``（該處保留本檔搬移前的完整版本）。

函式一覽（依檔案順序）：

* ``PairSegmentMarket``（繼承 Ring_SE）：Ring_SE 的一回合，改成每組 searcher-good 交易各自選區段
  * ``initialize_market``：建立市場（同 Ring_SE），另外準備解碼快取、停滯計數與回饋紀錄
  * ``_decoded``：回傳候選解解碼後的資訊，以染色體內容當 key 快取
  * ``_round_context``：整理這回合所有交易共用的資訊（dict）
  * ``_pair_segments``：替一組交易在每個區段各抽一個範圍（80/20 規則），並統計每個範圍會換到什麼
  * ``vision_search``：逐組選區段的一回合
  * ``_build_pairs``：列出全部 n × w 組交易，每組是 (searcher_id, good_id, spans, stats)
  * ``_pair_rewards``：每組交易的回饋：0.5 × [child1 比 searcher 好] + 0.5 × [child2 比 good 好]
  * ``update_search_memory``：沒有區域記憶要更新，只記錄這回合的 history
"""

from __future__ import annotations

import numpy as np

from Algorithm.se.ring_se.Ring_SE import Ring_SE
from State.Encoding import swap_segment

# 判斷「變好」的容忍值：要比原本大超過這個量才算進步，避免浮點誤差。
IMPROVEMENT_EPSILON = 1e-12


class PairSegmentMarket(Ring_SE):
    """Ring_SE 的一回合，改成每組 searcher-good 交易各自選區段。

    子類別要提供 ``_choose_segments(context, pairs)`` 與
    ``_observe_round(context, pairs, choices, rewards, done)``。
    """

    # 只有 D3QN（已移到 legacy/rl_ring）需要瓶頸 sensor 與電量特徵；LinUCB 不必多算成本。
    NEEDS_ENERGY_FEATURES = False
    # 舊 D3QN 停滯特徵的縮放值；目前沒有程式讀取（E07 env 自己寫死 20）。
    STAGNATION_SCALE = 20

    def initialize_market(self, problem, initial_state=None):
        """建立市場（同 Ring_SE），另外準備解碼快取、停滯計數與回饋紀錄。"""
        # 解碼只取決於染色體與目前電量；電量只在段與段之間改變，所以每段清空。
        self._decode_cache = {}
        super().initialize_market(problem, initial_state)
        # searcher_stagnation[s]：searcher s 已經連續幾回合沒有變好（RL env 的輸入特徵）。
        self.searcher_stagnation = np.zeros(self.n, dtype=int)
        # 最長一段的 sensor 數，用來把範圍長度正規化到 0–1。
        self.max_region_length = max(b - a for a, b in self.region_sensor_bounds)
        # 每回合的平均回饋（記錄用）。
        self.round_rewards = []

    # ---- 每回合共用的解碼資訊 ---------------------------------------------
    def _decoded(self, problem, candidate, need_cost=False):
        """回傳候選解解碼後的資訊，以染色體內容當 key 快取。

        ``info["active"]``：每顆 sensor 解碼後有沒有開（bool 陣列）。
        ``need_cost`` 為 True 時另外算 ``info["cost"]``：每顆 sensor 這個解的耗電。
        大部分 searcher／goods 回合之間沒變，所以只有新的染色體才真的解碼；
        結果和重新解碼完全相同。這裡的解碼不計入評估次數。
        """
        key = np.asarray(candidate.code).tobytes()
        info = self._decode_cache.get(key)
        if info is None or (need_cost and "cost" not in info):
            state = candidate.decode(problem)
            info = {"active": np.asarray(state.levels) > 0}
            if need_cost:
                radii = np.asarray(problem.state_radius(state), dtype=float)
                info["cost"] = np.asarray(
                    problem.calculate_total_cost(state, sensing_radii=radii),
                    dtype=float,
                )[: problem.SENSOR_NUMBER]
            self._decode_cache[key] = info
        return info

    def _round_context(self, problem):
        """整理這回合所有交易共用的資訊（dict）。

        * ``progress``：已用評估 ÷ 預算（0–1）。
        * ``searcher_active``／``goods_active``：每個 searcher／good 解碼後哪些 sensor 有開。
        * ``energy_ratio``：每顆 sensor 剩餘電量 ÷ 初始電量。
        * ``searcher_bottleneck``：只在 NEEDS_ENERGY_FEATURES 時有內容——每個 searcher
          的解裡「電量 ÷ 耗電」最小（最先沒電）的 sensor，沒有耗電的 sensor 時為 −1。
        """
        context = {
            "progress": min(1.0, self.evatime / max(1, self.evaluation_limit)),
            "searcher_active": [],
            "goods_active": [
                self._decoded(problem, good)["active"] for good in self.goods
            ],
        }
        energy = np.maximum(np.asarray(problem.energy, dtype=float), 0.0)
        energy_ratio = energy / max(float(problem.initial_energy), 1e-15)
        context["energy_ratio"] = energy_ratio
        bottlenecks = []
        for searcher in self.searchers:
            info = self._decoded(problem, searcher, need_cost=self.NEEDS_ENERGY_FEATURES)
            context["searcher_active"].append(info["active"])
            if not self.NEEDS_ENERGY_FEATURES:
                continue
            cost = info["cost"]
            spending = np.isfinite(cost) & (cost > 1e-15)
            if np.any(spending):
                ids = np.flatnonzero(spending)
                bottlenecks.append(int(ids[np.argmin(energy[ids] / cost[ids])]))
            else:
                bottlenecks.append(-1)
        context["searcher_bottleneck"] = bottlenecks
        return context

    # ---- 每組交易的候選範圍與統計 -----------------------------------------
    def _pair_segments(self, context, searcher_id, good_id):
        """替一組交易在每個區段各抽一個範圍（80/20 規則），並統計每個範圍會換到什麼。

        回傳 ``(spans, stats)``，都是長度 h：``spans[r]`` 是 ``select_sensor_span(r)``
        的結果，``stats[r]`` 是：

        * ``effective``：範圍內「基因不同、且至少一方有開」的 sensor 數（交換後解真的會變）。
        * ``inactive``：範圍內「基因不同、但兩方都沒開」的 sensor 數（交換後解幾乎不變）。
        * ``length``：範圍長度 ÷ 最長一段的長度。
        * ``active_ratio``：範圍內 searcher 有開的 sensor 比例。
        * NEEDS_ENERGY_FEATURES 時另有 ``bottleneck``（瓶頸 sensor 在不在範圍內）
          與 ``energy``（範圍內 searcher 有開的 sensor 平均電量比例）。
        """
        code_s = np.asarray(self.searchers[searcher_id].code)
        code_g = np.asarray(self.goods[good_id].code)
        # 每顆 sensor 的兩個基因只要有一個不同就算不同。
        differ = (code_s[0::2] != code_g[0::2]) | (code_s[1::2] != code_g[1::2])
        active_s = context["searcher_active"][searcher_id]
        either_on = active_s | context["goods_active"][good_id]
        effective = differ & either_on
        inactive = differ & ~either_on
        spans, stats = [], []
        for region in range(self.h):
            span = self.select_sensor_span(region)
            _, left, right = span
            length = right - left
            stat = {
                "effective": int(effective[left:right].sum()),
                "inactive": int(inactive[left:right].sum()),
                "length": length / self.max_region_length,
                "active_ratio": float(active_s[left:right].sum()) / max(length, 1),
            }
            if self.NEEDS_ENERGY_FEATURES:
                bottleneck = context["searcher_bottleneck"][searcher_id]
                on = active_s[left:right]
                stat["bottleneck"] = float(left <= bottleneck < right)
                stat["energy"] = (
                    float(np.mean(context["energy_ratio"][left:right][on]))
                    if np.any(on) else 0.0
                )
            spans.append(span)
            stats.append(stat)
        return spans, stats

    # ---- 一回合 -------------------------------------------------------------
    def vision_search(self, problem):
        """逐組選區段的一回合。

        1. 整理共用資訊（``_round_context``），替每組交易在每段先抽好範圍並統計（``_build_pairs``）。
        2. 子類別替每組交易選一段（``_choose_segments``）。
        3. 用選到的範圍交配，兩個子代各自以機率 mu 在同一範圍突變。
        4. 平行評估全部子代，算每組交易的回饋（``_pair_rewards``）。
        5. 同 Ring_SE 更新 searcher（E）與 goods（N），更新停滯計數。
        6. 把回饋交給子類別學習（``_observe_round``）；``done`` 表示這是最後一回合。
        """
        goods_fitness_before = self.goods_fitness.copy()
        searcher_fitness_before = self.searcher_fitness.copy()
        # 本回合開始時的歷史最佳（目前沒有程式讀取，舊 D3QN 版用）。
        self._best_before = float(self.fitness)
        context = self._round_context(problem)
        pairs = self._build_pairs(context)
        self._last_pairs = pairs
        choices = self._choose_segments(context, pairs)

        # children[s_id] = [g0 的 child1, g0 的 child2, g1 的 child1, ...]（同 Ring_SE）
        children = [[] for _ in range(self.n)]
        for (s_id, g_id, spans, _), region in zip(pairs, choices):
            span = spans[int(region)]
            child1, child2 = swap_segment(
                self.searchers[s_id], self.goods[g_id], span[1] * 2, span[2] * 2
            )
            for child in (child1, child2):
                if self.random.random() < self.mutation_rate:
                    self.mutate_candidate(problem, child, sensor_span=span)
            children[s_id] += [child1, child2]

        child_fitness = self.evaluate_investments(problem, children)
        child1_fitness = child_fitness[:, 0::2]
        child2_fitness = child_fitness[:, 1::2]
        rewards = self._pair_rewards(
            pairs, child1_fitness, child2_fitness,
            searcher_fitness_before, goods_fitness_before,
        )
        self.round_rewards.append(float(np.mean(rewards)))

        self.accept_searcher_children(children, child1_fitness, searcher_fitness_before)
        # 同 Ring_SE：good 換成拜訪者中最好的 child2（E／N 見 GOOD_ELITIST）。
        self.accept_good_children(
            self.goods, self.goods_fitness, goods_fitness_before, children,
            child2_fitness, range(self.n),
        )
        # 有變好的 searcher 停滯計數歸 0，其他加 1。
        improved = self.searcher_fitness > searcher_fitness_before + IMPROVEMENT_EPSILON
        self.searcher_stagnation = np.where(improved, 0, self.searcher_stagnation + 1)

        done = (
            self.evatime >= self.evaluation_limit
            or self.iterations_completed + 1 >= self.max_iterations
        )
        self._observe_round(context, pairs, choices, rewards, done)

    def _build_pairs(self, context):
        """列出全部 n × w 組交易，每組是 ``(searcher_id, good_id, spans, stats)``。

        順序：searcher 0 的 good 0..w−1、searcher 1 的 good 0..w−1、……
        """
        return [
            (s_id, g_id, *self._pair_segments(context, s_id, g_id))
            for s_id in range(self.n)
            for g_id in range(self.w)
        ]

    def _pair_rewards(self, pairs, child1_fitness, child2_fitness,
                      searcher_before, goods_before):
        """每組交易的回饋：0.5 × [child1 比 searcher 好] + 0.5 × [child2 比 good 好]。

        所以回饋只有 0、0.5、1 三種值；和 ``pairs`` 同順序。
        """
        return np.array([
            0.5 * float(child1_fitness[s_id, g_id] > searcher_before[s_id] + IMPROVEMENT_EPSILON)
            + 0.5 * float(child2_fitness[s_id, g_id] > goods_before[g_id] + IMPROVEMENT_EPSILON)
            for s_id, g_id, _, _ in pairs
        ])

    def update_search_memory(self, problem, evaluation_start):
        """沒有區域記憶要更新，只記錄這回合的 history。"""
        history_end = min(int(self.evatime), len(self.history))
        if history_end > evaluation_start:
            self.history[evaluation_start:history_end] = self.fitness


__all__ = ["IMPROVEMENT_EPSILON", "PairSegmentMarket"]
