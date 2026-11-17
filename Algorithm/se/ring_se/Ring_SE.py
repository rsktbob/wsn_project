"""Ring-SE：沒有固定分區，區域只決定交配與突變能動的 sensor 範圍。

SE 三個家族的第三個（另外兩個是 SETS 與 SI_SETS）：

* 分區：sensor 依環狀順序（ring-major）切成 ``h`` 段連續範圍。區域不綁定
  任何解的特徵，只決定這一回合的投資範圍：80% 只動該段，20% 動整段
  再加上相鄰段的一部分。突變使用同一個範圍。
* 投資：所有 searcher 每回合都和同一組共用的 ``w`` 個商品交換。
* 更新：角色分離的 EN 更新。``child1`` 以 searcher 為底，只能取代
  該 searcher，而且必須嚴格變好（E，菁英）；``child2`` 以 good 為底，
  每回合該 good 一律換成拜訪者中最好的 child2，即使變差（N，不菁英）。
  E／N 由 BaseSE 的 ``SEARCHER_ELITIST``／``GOOD_ELITIST`` 決定。
  歷史最佳解由 ``update_best`` 在每次評估時保留，不會遺失。
  （2026-10-12 由 EE 改成 EN：搭配學長突變 GA、fitness v3 的 lifetime
  實驗中，EN 在 1000／3000／10000 都顯著贏同編碼 GA。）
* 區域選擇：每組 searcher-good 交易各自均勻隨機選一段（2026-10-13 起；
  之前是每回合每個 searcher 選一段、它的 w 筆交易共用）。MAP01–06 × seed 7–11
  兩者 lifetime 在雜訊內（1000：+0.7%，3000：+0.4%，10000：+0.1%，都 ns；tmp/pair_random）。
  原本的 Beta CDF 選區在後期主要反映造訪次數而非 fitness，消融也測不出差異，所以拿掉。

每回合用掉 n × w × 2 次評估（預設 8 × 8 × 2 = 128）。
``region`` 沿用 ``self.h`` 等名稱，以配合 SE 共用流程。

函式一覽（依檔案順序）：

* ``Ring_SE``（繼承 BaseSE）：區段只決定交配／突變範圍、所有 searcher 共用一組 goods 的 SE
  * ``__init__``：存參數，把 sensor 切成 h 段（_build_region_sensor_bounds），準備共用 goods 與評估器
  * ``_build_region_sensor_bounds``：把 sensor 編號 0..sensor_count−1 切成 h 段連續、大小盡量相等的範圍
  * ``initialize_market``：建立 n 個 searcher（BaseSE）和一組共用的 w 個 goods（不分段各自存），都評估一次
  * ``create_candidate``：產生一條新解：隨機解加 CCS
  * ``align_region``：Ring 的區域只決定運算範圍，不強制任何 level
  * ``arrange_resources``：開啟 h 個評估子程序
  * ``close_market``：搜尋結束或發生例外時關閉評估子程序
  * ``evaluate_investments``：評估 investments[searcher][child]，回傳同形狀的 fitness（一個 searcher 一列）
  * ``_resolve_region``：把 region 轉成 int 並檢查在 0..h−1 內
  * ``_local_sensor_span``：段內範圍：在該段裡隨機抽一個非空的子範圍 [left, right)（sensor 編號）
  * ``_cross_ring_sensor_span``：跨段範圍：整段，再往左或右多帶相鄰段的一部分（至少一顆）
  * ``select_sensor_span``：為一筆交易選交配／突變範圍：80% 段內、20% 跨段
  * ``make_children``：一筆交易：在 region 選好範圍，交換範圍內的 sensor，得到 child1、child2
  * ``mutate_candidate``：在範圍內隨機挑 1–3 顆 sensor（90/5/5），每顆三選一：改 level＋priority、只改 level、只改 priority
  * ``select_pair_segment``：替一組 searcher-good 交易均勻隨機抽一段
  * ``select_regions``：替每個 searcher 均勻隨機抽一段（回傳長度 n 的陣列）
  * ``vision_search``：Ring_SE 的一回合
  * ``accept_searcher_children``：每個 searcher 取自己最好的 child1（E：嚴格比本回合開始時好才換）
  * ``accept_good_children``：每個 good 取造訪者中最好的 child2（N：一律換）
  * ``update_search_memory``：Ring_SE 沒有區域記憶要更新，只記錄這回合的 history
"""

from __future__ import annotations

import numpy as np

from Algorithm.se.BaseSE import BaseSE
from Algorithm.se.pooled_evaluator import PooledEvaluator
from State.Encoding import swap_segment
from State.SensorEncoding import SensorEncoding
from State.initialization import random_sensor_coding


class Ring_SE(BaseSE):
    """區段只決定交配／突變範圍、所有 searcher 共用一組 goods 的 SE。

    例：h=4、100 顆 sensor（編號已依環狀順序排好）→ 四段是 ``[0:25)``、
    ``[25:50)``、``[50:75)``、``[75:100)``。每筆交易兩個方向的子代都保留：

    * ``child1``＝searcher a，把選到的範圍換成 good b 的基因；只有 a 能接受它。
    * ``child2``＝good b，把選到的範圍換成 searcher a 的基因；只有 b 能接受它。

    searcher 菁英（E）；good 一律換成造訪者中最好的 child2（N）。
    突變只在同一個範圍內。和 SETS 不同，``h`` 不必是 2 的次方。

    參數：n searcher 數、h 區段數、w 共用 good 數、mu 每個子代的突變機率。
    """

    # 範圍只在該段內的機率（其餘 20% 是整段＋相鄰段的一部分）。
    LOCAL_OPERATOR_PROBABILITY = 0.80
    # 每次突變改動的 sensor 數：90% 一顆、5% 兩顆、5% 三顆。
    MUTATION_COUNTS = [1] * 90 + [2] * 5 + [3] * 5

    def __init__(self, problem, n=8, h=4, w=8, mu=0.4, seed=None):
        """存參數，把 sensor 切成 h 段（_build_region_sensor_bounds），準備共用 goods 與評估器。"""
        super().__init__(
            problem,
            n=n,
            h=h,
            w=w,
            mu=mu,
            code_length=problem.SENSOR_NUMBER * 2,
            seed=seed,
        )
        if problem.SENSOR_NUMBER < self.h:
            raise ValueError("Ring_SE requires at least one sensor per region")
        # 所有 searcher 共用的 w 個 goods 與其 fitness，在 initialize_market 建立。
        self.goods = []
        self.goods_fitness = np.empty(self.w, dtype=float)
        # region_sensor_bounds[region] = (start, end)：該段的 sensor 編號範圍 [start, end)。
        self.region_sensor_bounds = self._build_region_sensor_bounds(
            problem.SENSOR_NUMBER
        )
        self.evaluator = PooledEvaluator()

    def _build_region_sensor_bounds(self, sensor_count):
        """把 sensor 編號 0..sensor_count−1 切成 h 段連續、大小盡量相等的範圍。

        除不盡時，前面幾段各多分一顆。例：10 顆、h=4 → (0,3) (3,6) (6,8) (8,10)。
        """
        base_size, remainder = divmod(int(sensor_count), self.h)
        bounds = []
        start = 0
        for region in range(self.h):
            end = start + base_size + (1 if region < remainder else 0)
            bounds.append((start, end))
            start = end
        return tuple(bounds)

    def initialize_market(self, problem, initial_state=None):
        """建立 n 個 searcher（BaseSE）和一組共用的 w 個 goods（不分段各自存），都評估一次。"""
        super().initialize_market(problem, initial_state)
        self.goods = [self.create_candidate(problem) for _ in range(self.w)]
        self.goods_fitness = self.evaluate_many(problem, self.goods)

    def create_candidate(self, problem, region=None):
        """產生一條新解：隨機解加 CCS；Ring 的區域不限制解，所以 ``region`` 不使用。"""
        return random_sensor_coding(problem, self.rng, self.random)

    def align_region(self, problem, candidate, region):
        """Ring 的區域只決定運算範圍，不強制任何 level；原樣回傳。"""
        return candidate

    def arrange_resources(self, problem):
        """開啟 h 個評估子程序。"""
        self.evaluator.start(problem, self.h, self.next_seed)

    def close_market(self):
        """搜尋結束或發生例外時關閉評估子程序。"""
        self.evaluator.close()

    def evaluate_investments(self, problem, investments):
        """評估 ``investments[searcher][child]``，回傳同形狀的 fitness（一個 searcher 一列）。"""
        return self.evaluator.evaluate(self, problem, investments)

    # ---- 範圍選擇 -----------------------------------------------------------
    def _resolve_region(self, region):
        """把 ``region`` 轉成 int 並檢查在 0..h−1 內。"""
        region = int(region)
        if not 0 <= region < self.h:
            raise ValueError("region index is outside the configured market")
        return region

    def _local_sensor_span(self, region):
        """段內範圍：在該段裡隨機抽一個非空的子範圍 [left, right)（sensor 編號）。"""
        start, end = self.region_sensor_bounds[region]
        left = self.random.randrange(start, end)
        right = self.random.randrange(left + 1, end + 1)
        return left, right

    def _cross_ring_sensor_span(self, region):
        """跨段範圍：整段，再往左或右多帶相鄰段的一部分（至少一顆）。

        頭尾兩段只有一個鄰居（不繞圈）。往左鄰時多帶左鄰的尾巴，往右鄰時多帶右鄰的開頭。
        """
        start, end = self.region_sensor_bounds[region]
        neighbours = []
        if region > 0:
            neighbours.append(region - 1)
        if region + 1 < self.h:
            neighbours.append(region + 1)
        neighbour = self.random.choice(neighbours)
        neighbour_start, neighbour_end = self.region_sensor_bounds[neighbour]
        if neighbour < region:
            return self.random.randrange(neighbour_start, start), end
        return start, self.random.randrange(end + 1, neighbour_end + 1)

    def select_sensor_span(self, region):
        """為一筆交易選交配／突變範圍：80% 段內、20% 跨段。

        回傳 ``(種類, left, right)``，種類是 "local" 或 "cross_ring"，
        [left, right) 是 sensor 編號範圍。
        """
        region = self._resolve_region(region)
        if self.random.random() < self.LOCAL_OPERATOR_PROBABILITY:
            left, right = self._local_sensor_span(region)
            return "local", left, right
        left, right = self._cross_ring_sensor_span(region)
        return "cross_ring", left, right

    # ---- 投資：交配＋突變 ----------------------------------------------------
    def make_children(self, problem, searcher, good, region=None):
        """一筆交易：在 ``region`` 選好範圍，交換範圍內的 sensor，得到 child1、child2。

        sensor 範圍 × 2 就是基因範圍，所以一定整顆 sensor（level＋priority）一起換。
        兩個子代各自以機率 mu 突變，突變也限在同一個範圍。
        """
        region = self._resolve_region(region)
        sensor_span = self.select_sensor_span(region)
        _, left_sensor, right_sensor = sensor_span
        child1, child2 = swap_segment(
            searcher,
            good,
            left_sensor * 2,
            right_sensor * 2,
        )

        # 兩個子代各自以機率 mu 突變，但都用這筆交易選到的同一個範圍。
        for child in (child1, child2):
            if self.random.random() < self.mutation_rate:
                self.mutate_candidate(problem, child, sensor_span=sensor_span)
        return child1, child2

    def mutate_candidate(self, problem, candidate, sensor_span):
        """在範圍內隨機挑 1–3 顆 sensor（90/5/5），每顆三選一：改 level＋priority、只改 level、只改 priority。

        新值都均勻抽（level 在該 sensor 的選項數內、priority 在 0–9）。直接修改並回傳 ``candidate``。
        """
        _, left_sensor, right_sensor = sensor_span
        mutation_count = self.random.choice(self.MUTATION_COUNTS)
        for _ in range(mutation_count):
            sensor_id = self.random.randrange(left_sensor, right_sensor)
            sensing_id = sensor_id * 2
            priority_id = sensing_id + 1
            operation = self.random.randint(0, 2)  # 0＝兩個都改、1＝只改 level、2＝只改 priority
            if operation in (0, 1):
                sensing_bound = problem.sensing_option_count(sensor_id)
                candidate.code[sensing_id] = self.random.randrange(sensing_bound)
            if operation in (0, 2):
                candidate.code[priority_id] = self.random.randrange(
                    SensorEncoding.RANK_PRECISION
                )
        return candidate

    # ---- 選區 ---------------------------------------------------------------
    def select_pair_segment(self):
        """替一組 searcher-good 交易均勻隨機抽一段。"""
        return self.random.randrange(self.h)

    def select_regions(self, probabilities=None):
        """替每個 searcher 均勻隨機抽一段（回傳長度 n 的陣列）。

        Ring_SE 本身是每組交易各抽一段（``select_pair_segment``），沒有呼叫這個；
        留給 legacy 的 QRing_SE（Q-bit goods 仍是每個 searcher 每回合一段）。
        """
        return np.array(
            [self.random.randrange(self.h) for _ in range(self.n)],
            dtype=int,
        )

    # ---- 一回合：投資、更新 -------------------------------------------------
    def vision_search(self, problem):
        """Ring_SE 的一回合。

        1. 每個 searcher 和每個共用 good 各交易一次；每組交易自己隨機抽一段，
           產生 child1、child2。
        2. 平行評估全部 n × w × 2 個子代。
        3. searcher 取自己最好的 child1（E）。
        4. 每個 good 取所有 searcher 給它的 child2 中最好的（N）。
        """
        goods_fitness_before = self.goods_fitness.copy()
        searcher_fitness_before = self.searcher_fitness.copy()
        # children[searcher_id] = [g0 的 child1, g0 的 child2, g1 的 child1, ...]
        children = []

        for searcher_id in range(self.n):
            row = []
            for good_id in range(self.w):
                child1, child2 = self.make_children(
                    problem,
                    self.searchers[searcher_id],
                    self.goods[good_id],
                    region=self.select_pair_segment(),
                )
                row.append(child1)
                row.append(child2)
            children.append(row)

        # child_fitness 是 n × 2w；偶數欄是 child1、奇數欄是 child2，都變成 n × w。
        child_fitness = self.evaluate_investments(problem, children)
        child1_fitness = child_fitness[:, 0::2]
        child2_fitness = child_fitness[:, 1::2]

        # searcher 只看自己的 child1，最好的那個要比本回合開始時好才換。
        self.accept_searcher_children(
            children, child1_fitness, searcher_fitness_before
        )

        # goods 是共用的：這回合每個 searcher 都拜訪過每個 good（不管用哪一段），
        # 所以全部 searcher 都是候選；good 換成其中最好的 child2，變差也換（N；見 GOOD_ELITIST）。
        self.accept_good_children(
            self.goods,
            self.goods_fitness,
            goods_fitness_before,
            children,
            child2_fitness,
            range(self.n),
        )

    def accept_searcher_children(self, children, child1_fitness,
                                 searcher_fitness_before):
        """每個 searcher 取自己最好的 child1（E：嚴格比本回合開始時好才換）。

        ``children[s]`` 依 good 交錯排列 ``[child1, child2, ...]``，所以第 g 個 good
        的 child1 在 ``g * 2``。
        """
        for searcher_id in range(self.n):
            good_id = int(np.argmax(child1_fitness[searcher_id]))
            score = float(child1_fitness[searcher_id, good_id])
            if self.SEARCHER_ELITIST and score <= searcher_fitness_before[searcher_id]:
                continue
            self.searchers[searcher_id] = children[searcher_id][good_id * 2].copy()
            self.searcher_fitness[searcher_id] = score

    def accept_good_children(self, goods, goods_fitness, goods_fitness_before,
                             children, child2_fitness, visitors):
        """每個 good 取造訪者中最好的 child2（N：一律換）；同分取第一個造訪者。

        ``goods``／``goods_fitness`` 直接原地修改；``visitors`` 是可當候選的
        searcher 編號（Ring_SE 是全部 searcher）。第 g 個 good 的 child2 在
        ``children[s][g * 2 + 1]``。
        """
        if not len(visitors):
            return
        for good_id in range(len(goods)):
            winner = int(
                max(visitors, key=lambda index: child2_fitness[int(index), good_id])
            )
            winner_score = float(child2_fitness[winner, good_id])
            if self.GOOD_ELITIST and winner_score <= goods_fitness_before[good_id]:
                continue
            goods[good_id] = children[winner][good_id * 2 + 1].copy()
            goods_fitness[good_id] = winner_score

    def update_search_memory(self, problem, evaluation_start):
        """Ring_SE 沒有區域記憶要更新，只記錄這回合的 history。"""
        history_end = min(int(self.evatime), len(self.history))
        if history_end > evaluation_start:
            self.history[evaluation_start:history_end] = self.fitness


__all__ = ["Ring_SE"]
