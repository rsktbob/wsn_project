"""SETS：以 identity sensor 分區、跟所有區域商品投資的原始 Search Economics。

SE 三個家族的第一個（另外兩個是 SI_SETS 與 Ring_SE）。

染色體（SensorEncoding）：每顆 sensor 兩個基因，``code[2i]`` 是 sensor i 的
sensing level（0＝關），``code[2i+1]`` 是路由 priority（0–9），長度＝sensor 數 × 2。

* 分區：取 log2(h) 顆 identity sensor，其開關組合對應 h 個區域，
  所有候選解都會對齊到自己區域的開關組合。
* 投資：每個 searcher 每回合都和所有區域的所有商品投資（h × n × w），
  交給 ``PooledEvaluator`` 平行評估。投資完，每個 good 換成投資它的最好
  結果（N；``GOOD_ELITIST`` 時要變好才換）。
* 區域選擇：Beta 記憶加上市場期望值，以錦標賽選出區域；searcher 換成
  該區最好的 good（E：變好才換；``SEARCHER_ELITIST`` 為 False 時一律換）。
* 初始解：``random_sensor_coding``（全部隨機再加 CCS），再對齊到所屬區域。

每回合用掉 h × n × w 次評估（預設 4 × 5 × 2 = 40）。
SA_SETS 繼承本類別，只改 identity sensor 的選法。

函式一覽（依檔案順序）：

* ``SETS``（繼承 BaseSE）：identity sensor 分區、每回合跟所有區域投資的 SE
  * ``__init__``：存參數，設定 Beta 記憶 (ta, tb)、identity sensor 數 log2(h)，準備評估器
  * ``select_identity_sensors``：取編號最小的 log2(h) 顆活著（電量 ≥ liveJ）的 sensor 當 identity sensor
  * ``initialize_market``：建立市場：選 identity sensor、重設 Beta 記憶、產生 searcher，再產生每區 w 個 goods
  * ``create_candidate``：產生一條新解：隨機解加 CCS，再對齊到 region（有給時）
  * ``align_region``：把解改成屬於 region：區域編號的第 k 個 bit 決定第 k 顆 identity sensor 開或關
  * ``arrange_resources``：開啟 h 個評估子程序
  * ``close_market``：搜尋結束或發生例外時關閉評估子程序
  * ``crossover_points``：抽兩刀交配點 (left, right)：left 在中點左邊、right 在中點右邊，離中點與兩端至少 2 格
  * ``crossover``：兩點交配：交換 code[left:right]，回傳兩個子代
  * ``invest``：一筆投資：searcher 和 good 兩點交配，兩個子代 50/50 留一個，再以機率 mu 突變
  * ``mutate_candidate``：隨機挑 1–3 顆 sensor（90/5/5），每顆三選一：改 level＋priority、只改 level、只改 priority
  * ``vision_search``：SETS 的一回合
  * ``update_goods``：每個 good 換成這回合投資它的 n 筆結果中最好的一筆
  * ``select_regions``：錦標賽選區：每個 searcher 隨機抽 TOURNAMENT_SIZE 個區域，選機率最高的
  * ``region_probabilities``：算每個 (區域, searcher) 的吸引力，回傳 h × n 矩陣
  * ``update_search_memory``：更新 Beta 記憶並記錄 history
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import betainc

from Algorithm.se.BaseSE import BaseSE
from Algorithm.se.pooled_evaluator import PooledEvaluator
from State.Encoding import swap_segment
from State.SensorEncoding import SensorEncoding
from State.initialization import random_sensor_coding


class SETS(BaseSE):
    """identity sensor 分區、每回合跟所有區域投資的 SE。

    參數：n searcher 數、h 區域數（必須是 2 的次方）、w 每區 good 數、mu 突變機率。
    """

    # 每次突變改動的基因組數：90% 一組、5% 兩組、5% 三組。
    MUTATION_COUNTS = [1] * 90 + [2] * 5 + [3] * 5
    # Beta 記憶的初始步長，隨搜尋進度線性遞減到 0。
    ADAPTIVE_STEP = 0.001
    # 選區錦標賽每次隨機抽幾個區域比較。
    TOURNAMENT_SIZE = 2

    def __init__(self, problem, n=5, h=4, w=2, mu=0.2, seed=None):
        """存參數，設定 Beta 記憶 (ta, tb)、identity sensor 數 log2(h)，準備評估器。"""
        super().__init__(
            problem,
            n=n,
            h=h,
            w=w,
            mu=mu,
            code_length=problem.SENSOR_NUMBER * 2,
            seed=seed,
        )
        # Beta 記憶：每區一組 (ta, tb)，每次搜尋開始時重設為 1。
        self.ta = np.ones(self.h, dtype=float)
        self.tb = np.ones(self.h, dtype=float)
        self.current_adaptive_step = self.ADAPTIVE_STEP
        # h 個區域要 log2(h) 顆 identity sensor（每顆一個 bit）。
        self.identity_bit_count = int(math.log2(self.h))
        if 2**self.identity_bit_count != self.h:
            raise ValueError("SETS requires h to be a power of two")
        if not 1 <= self.TOURNAMENT_SIZE <= self.h:
            raise ValueError("tournament size must be between 1 and h")
        self.identity_sensors = []
        # goods[region][good_id] 與同形狀的 goods_fitness 在 initialize_market 建立。
        self.goods = []
        self.goods_fitness = np.empty((self.h, self.w), dtype=float)
        self.evaluator = PooledEvaluator()

    # ---- 初始化 -------------------------------------------------------------
    def select_identity_sensors(self, problem):
        """取編號最小的 log2(h) 顆活著（電量 ≥ liveJ）的 sensor 當 identity sensor。"""
        return [
            sensor_id
            for sensor_id in range(problem.SENSOR_NUMBER)
            if problem.energy[sensor_id] >= problem.liveJ
        ][: self.identity_bit_count]

    def initialize_market(self, problem, initial_state=None):
        """建立市場：選 identity sensor、重設 Beta 記憶、產生 searcher，再產生每區 w 個 goods。

        searcher 與 goods 都各評估一次（算在預算裡）。
        """
        self.identity_sensors = self.select_identity_sensors(problem)
        if len(self.identity_sensors) != self.identity_bit_count:
            raise RuntimeError("not enough live sensors for SETS regions")
        self.ta = np.ones(self.h, dtype=float)
        self.tb = np.ones(self.h, dtype=float)
        super().initialize_market(problem, initial_state)

        self.goods = [
            [self.create_candidate(problem, region=region) for _ in range(self.w)]
            for region in range(self.h)
        ]
        flat_goods = [good for region_goods in self.goods for good in region_goods]
        self.goods_fitness = self.evaluate_many(problem, flat_goods).reshape(
            self.h,
            self.w,
        )

    def create_candidate(self, problem, region=None):
        """產生一條新解：隨機解加 CCS，再對齊到 ``region``（有給時）。"""
        candidate = random_sensor_coding(problem, self.rng, self.random)
        if region is not None:
            self.align_region(problem, candidate, region)
        return candidate

    def align_region(self, problem, candidate, region):
        """把解改成屬於 ``region``：區域編號的第 k 個 bit 決定第 k 顆 identity sensor 開或關。

        例：h=4、identity sensor 為 A、B → 區域 0＝A 關 B 關、1＝A 開 B 關、
        2＝A 關 B 開、3＝A 開 B 開。
        要開而目前是關的，隨機給一個非 0 的 level；本來就開的保留原 level。
        要關的 level 直接設 0。只改 level 基因，路由 priority 不動。直接修改並回傳 ``candidate``。
        """
        bits = int(region)
        for bit_id, sensor_id in enumerate(self.identity_sensors):
            must_open = (bits >> bit_id) & 1
            gene_id = int(sensor_id) * 2
            option_count = problem.sensing_option_count(sensor_id)
            if must_open:
                # 解碼時 level 會先對 option_count 取餘數，所以餘數 0 才算「關」。
                if int(candidate.code[gene_id]) % option_count == 0:
                    candidate.code[gene_id] = self.random.randrange(
                        1, option_count
                    )
            else:
                candidate.code[gene_id] = 0
        return candidate

    # ---- 平行評估 -----------------------------------------------------------
    def arrange_resources(self, problem):
        """開啟 h 個評估子程序。"""
        self.evaluator.start(problem, self.h, self.next_seed)

    def close_market(self):
        """搜尋結束或發生例外時關閉評估子程序。"""
        self.evaluator.close()

    # ---- 投資：交配＋突變 ----------------------------------------------------
    def crossover_points(self):
        """抽兩刀交配點 (left, right)：left 在中點左邊、right 在中點右邊，離中點與兩端至少 2 格。

        chromosome 太短切不出來時回傳 ``None``。
        """
        difference = 2
        midpoint = self.code_length // 2
        if midpoint <= difference or self.code_length - difference <= midpoint:
            return None
        left = self.random.randint(difference, midpoint - difference)
        right = self.random.randint(
            midpoint - difference,
            self.code_length - difference,
        )
        return left, right

    def crossover(self, searcher, good):
        """兩點交配：交換 ``code[left:right]``，回傳兩個子代。

        SETS 自己的 ``invest`` 沒有呼叫它（直接用 ``crossover_points``），
        留給子類別 SA_SETS_Target 用。
        """
        points = self.crossover_points()
        if points is None:
            return searcher.copy(), good.copy()
        return swap_segment(searcher, good, *points)

    def invest(self, problem, searcher, good):
        """一筆投資：searcher 和 good 兩點交配，兩個子代 50/50 留一個，再以機率 mu 突變。"""
        points = self.crossover_points()
        if points is None:
            investment = searcher.copy()
        else:
            # 只組會用到的那個子代：outer 的兩端＋inner 的中段。
            left, right = points
            outer, inner = (
                (searcher, good) if self.random.random() < 0.5 else (good, searcher)
            )
            investment = outer.copy()
            investment.code[left:right] = inner.code[left:right]
        if self.random.random() < self.mutation_rate:
            self.mutate_candidate(problem, investment)
        return investment

    def mutate_candidate(self, problem, candidate):
        """隨機挑 1–3 顆 sensor（90/5/5），每顆三選一：改 level＋priority、只改 level、只改 priority。

        新值都均勻抽（level 在該 sensor 的選項數內、priority 在 0–9）。直接修改並回傳 ``candidate``。
        """
        mutation_count = self.random.choice(self.MUTATION_COUNTS)
        for _ in range(mutation_count):
            gene_id = self.random.randrange(self.code_length)
            # 抽到哪個基因都換成它所屬 sensor 的那一對 (level, priority)。
            sensing_id = gene_id if gene_id % 2 == 0 else gene_id - 1
            priority_id = sensing_id + 1
            operation = self.random.randint(0, 2)  # 0＝兩個都改、1＝只改 level、2＝只改 priority
            if operation in (0, 1):
                sensing_bound = problem.sensing_option_count(
                    sensing_id // 2
                )
                candidate.code[sensing_id] = self.random.randrange(
                    sensing_bound
                )
            if operation in (0, 2):
                candidate.code[priority_id] = self.random.randrange(
                    SensorEncoding.RANK_PRECISION
                )
        return candidate

    # ---- 一回合：投資、選區、更新 -------------------------------------------
    def vision_search(self, problem):
        """SETS 的一回合。

        1. 更新 Beta 步長（隨進度從 ADAPTIVE_STEP 線性降到 0）。
        2. 每個 searcher 和每區每個 good 各投資一次，子代對齊到該 good 的區域。
        3. 平行評估全部 h × n × w 筆投資。
        4. 更新 goods（``update_goods``）。
        5. 用投資前的 goods 和這回合的投資結果算各區機率，錦標賽替每個 searcher 選區。
        6. searcher 換成所選區域（投資前）最好的 good；E 時要嚴格變好才換。
        """
        progress = min(1.0, self.evatime / max(1, self.evaluation_limit))
        self.current_adaptive_step = self.ADAPTIVE_STEP * (1.0 - progress)

        # 每個 searcher 和每區每個 good 投資一次並對齊到該區；一區一列送去評估。
        # investments[region][searcher_id * w + good_id]
        investments = [
            [
                self.align_region(
                    problem,
                    self.invest(problem, searcher, self.goods[region][good_id]),
                    region,
                )
                for searcher in self.searchers
                for good_id in range(self.w)
            ]
            for region in range(self.h)
        ]
        # investment_fitness[region, searcher_id, good_id]
        investment_fitness = self.evaluator.evaluate(
            self, problem, investments
        ).reshape(self.h, self.n, self.w)

        # 選區和 searcher 更新都看投資前的 goods，所以先留一份再更新 goods。
        goods = [list(region_goods) for region_goods in self.goods]
        goods_fitness = self.goods_fitness.copy()
        self.update_goods(investments, investment_fitness)

        probabilities = self.region_probabilities(
            goods_fitness,
            investment_fitness,
        )
        selected = self.select_regions(probabilities)
        for searcher_id, region in enumerate(selected):
            good_id = int(np.argmax(goods_fitness[region]))
            if (
                self.SEARCHER_ELITIST
                and goods_fitness[region, good_id]
                <= self.searcher_fitness[searcher_id]
            ):
                continue
            self.searchers[searcher_id] = goods[region][good_id].copy()
            self.searcher_fitness[searcher_id] = goods_fitness[
                region, good_id
            ]
        self.selected_regions = selected

    def update_goods(self, investments, investment_fitness):
        """每個 good 換成這回合投資它的 n 筆結果中最好的一筆。

        預設 N：就算比原本差也換；GOOD_ELITIST 為 True 時要嚴格變好才換。
        """
        for region in range(self.h):
            for good_id in range(self.w):
                searcher_id = int(np.argmax(investment_fitness[region, :, good_id]))
                fitness = investment_fitness[region, searcher_id, good_id]
                if (
                    self.GOOD_ELITIST
                    and fitness <= self.goods_fitness[region, good_id]
                ):
                    continue
                self.goods[region][good_id] = investments[region][
                    searcher_id * self.w + good_id
                ].copy()
                self.goods_fitness[region, good_id] = fitness

    def select_regions(self, probabilities):
        """錦標賽選區：每個 searcher 隨機抽 TOURNAMENT_SIZE 個區域，選機率最高的。

        ``probabilities[region, searcher_id]`` 來自 ``region_probabilities``；回傳長度 n 的區域編號。
        """
        selected = np.empty(self.n, dtype=int)
        for searcher_id in range(self.n):
            players = self.random.sample(range(self.h), self.TOURNAMENT_SIZE)
            selected[searcher_id] = max(
                players,
                key=lambda region: probabilities[region, searcher_id],
            )
        return selected

    def region_probabilities(self, goods_fitness, investment_fitness):
        """算每個 (區域, searcher) 的吸引力，回傳 h × n 矩陣。

        期望值 = 該區最好的 good × 該 searcher 在該區 w 筆投資的平均 × 該區市占，
        市占 = 該區 goods 平均 ÷ 全部區域 goods 平均的總和（總和為 0 時各區均分）。
        最後代入該區 Beta(ta, tb) 的 CDF：被選越多次的區域 ta 越大，CDF 越小，
        吸引力就越低，讓 searcher 也會去少被選的區域。
        """
        investment_quality = np.mean(investment_fitness, axis=2)
        average_goods = np.mean(goods_fitness, axis=1)
        best_goods = np.max(goods_fitness, axis=1)
        total = float(np.sum(average_goods))
        if abs(total) <= np.finfo(float).eps:
            region_share = np.full(self.h, 1.0 / self.h)
        else:
            region_share = average_goods / total

        expected_value = (
            best_goods[:, None]
            * investment_quality
            * region_share[:, None]
        )
        probability = np.empty((self.h, self.n), dtype=float)
        for region in range(self.h):
            for searcher_id in range(self.n):
                # betainc(a, b, x) 就是 Beta(a, b) 分布在 x 的 CDF。
                probability[region, searcher_id] = float(betainc(
                    float(self.ta[region]),
                    float(self.tb[region]),
                    float(expected_value[region, searcher_id]),
                ))
        return probability

    # ---- 更新記憶 -----------------------------------------------------------
    def update_search_memory(self, problem, evaluation_start):
        """更新 Beta 記憶並記錄 history。

        每個 searcher 選到的區域 ta 加一次步長，其餘區域 tb 各加一次步長
        （同一區被 k 個 searcher 選到就加 k 次）。
        """
        step = self.current_adaptive_step
        for selected_region in self.selected_regions:
            selected_region = int(selected_region)
            self.ta[selected_region] += step
            for region in range(self.h):
                if region != selected_region:
                    self.tb[region] += step

        history_end = min(int(self.evatime), len(self.history))
        if history_end > evaluation_start:
            self.history[evaluation_start:history_end] = self.fitness


__all__ = ["SETS"]
