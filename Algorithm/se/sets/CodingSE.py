"""CodingSE：原版 SE 市場流程套在 SensorEncoding 上的基準版本。

流程和 :class:`SETS` 幾乎一樣（identity sensor 分區、每回合跟所有區域投資、
錦標賽選區、searcher 換成所選區最好的 good），差別在三處：

* 區域吸引力用原版 SE 的 ``(tb / ta) × 投資平均 × 市占``，沒有 Beta CDF。
* 區域記憶：被選到的區域 ta 加 1、tb 歸 1；沒被選的 tb 加 1（SETS 是加小步長）。
* 突變：1–3 個「單一基因」（不是一對），直接重抽 0 到 max(LEVEL, 10) − 1；
  level 基因超過該 sensor 的選項數時，解碼會先取餘數。

identity sensor 取編號最小的 log2(h) 顆活著的 sensor（同 SETS）。

函式一覽（依檔案順序）：

* ``CodingSE``（繼承 BaseSE）：原版 SE 流程、SensorEncoding 染色體
  * ``__init__``：存參數，設定 identity sensor 數 log2(h) 與 ta／tb 記憶，準備評估器
  * ``select_identity_sensors``：取編號最小的 log2(h) 顆活著（電量 ≥ liveJ）的 sensor 當 identity sensor
  * ``initialize_market``：建立市場：選 identity sensor、重設 ta／tb、產生 searcher，再產生每區 w 個 goods
  * ``create_candidate``：產生一條新解：隨機解加 CCS，再對齊到 region（有給時）
  * ``align_region``：把解改成屬於 region：區域編號的第 k 個 bit 決定第 k 顆 identity sensor 開或關
  * ``invest``：一筆投資：兩點交配後 50/50 留一個子代，再以機率 mu 突變
  * ``arrange_resources``：開啟 h 個評估子程序
  * ``close_market``：搜尋結束或發生例外時關閉評估子程序
  * ``vision_search``：CodingSE 的一回合（同 SETS，只是沒有 Beta 步長）
  * ``update_goods``：每個 good 換成這回合投資它的 n 筆結果中最好的一筆
  * ``select_regions``：錦標賽選區：每個 searcher 隨機抽 TOURNAMENT_SIZE 個區域，選潛力最高的
  * ``region_probabilities``：原版 SE 的投資潛力，回傳 h × n 矩陣：(tb / ta) × 投資平均 × 市占
  * ``update_search_memory``：更新區域記憶並記錄 history
"""

from __future__ import annotations

import math

import numpy as np

from Algorithm.se.BaseSE import BaseSE
from Algorithm.se.pooled_evaluator import PooledEvaluator
from State.Encoding import swap_segment
from State.SensorEncoding import SensorEncoding
from State.initialization import random_sensor_coding


class CodingSE(BaseSE):
    """原版 SE 流程、SensorEncoding 染色體。

    參數：n searcher 數、h 區域數（必須是 2 的次方）、w 每區 good 數、mu 突變機率。
    """

    # 每次突變改動的基因數：90% 一個、5% 兩個、5% 三個。
    MUTATION_COUNTS = [1] * 90 + [2] * 5 + [3] * 5
    # 選區錦標賽每次隨機抽幾個區域比較。
    TOURNAMENT_SIZE = 2

    def __init__(self, problem, n=5, h=4, w=2, mu=0.2, seed=None):
        """存參數，設定 identity sensor 數 log2(h) 與 ta／tb 記憶，準備評估器。"""
        code_length = problem.SENSOR_NUMBER * 2
        super().__init__(
            problem,
            n=n,
            h=h,
            w=w,
            mu=mu,
            code_length=code_length,
            seed=seed,
        )
        # h 個區域要 log2(h) 顆 identity sensor（每顆一個 bit）。
        self.identity_bit_count = int(math.log2(self.h))
        if 2**self.identity_bit_count != self.h:
            raise ValueError("CodingSE requires h to be a power of two")
        if not 1 <= self.TOURNAMENT_SIZE <= self.h:
            raise ValueError("tournament size must be between 1 and h")
        self.identity_sensors = []
        # goods[region][good_id] 與同形狀的 goods_fitness 在 initialize_market 建立。
        self.goods = []
        self.goods_fitness = np.empty((self.h, self.w), dtype=float)
        self.evaluator = PooledEvaluator()
        # 原版 SE 的區域記憶：ta 記被選次數，tb 記多久沒被選。
        self.ta = np.ones(self.h, dtype=float)
        self.tb = np.ones(self.h, dtype=float)
        # 先建好解碼要用的覆蓋候選（CCS 初始化會用到 cover_candidates）與路由優先度。
        problem.prepare_coding_cache()

    def select_identity_sensors(self, problem):
        """取編號最小的 log2(h) 顆活著（電量 ≥ liveJ）的 sensor 當 identity sensor。"""
        return [
            sensor_id
            for sensor_id in range(problem.SENSOR_NUMBER)
            if problem.energy[sensor_id] >= problem.liveJ
        ][: self.identity_bit_count]

    def initialize_market(self, problem, initial_state=None):
        """建立市場：選 identity sensor、重設 ta／tb、產生 searcher，再產生每區 w 個 goods。"""
        self.identity_sensors = self.select_identity_sensors(problem)
        if len(self.identity_sensors) != self.identity_bit_count:
            raise RuntimeError("not enough live sensors for CodingSE regions")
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

        要開而目前是關的，隨機給一個非 0 的 level；要關的 level 設 0。直接修改並回傳 ``candidate``。
        """
        bits = int(region)
        for bit_id, sensor_id in enumerate(self.identity_sensors):
            gene_id = sensor_id * 2
            must_open = (bits >> bit_id) & 1
            if must_open:
                option_count = problem.sensing_option_count(sensor_id)
                if int(candidate.code[gene_id]) % option_count == 0:
                    candidate.code[gene_id] = self.random.randrange(
                        1, option_count
                    )
            else:
                candidate.code[gene_id] = 0
        return candidate

    def invest(self, problem, searcher, good):
        """一筆投資：兩點交配後 50/50 留一個子代，再以機率 mu 突變。

        交配點：left 在中點左邊、right 在中點右邊，離中點與兩端至少 2 格，
        交換 ``code[left:right]``。
        突變：隨機挑 1–3 個基因（90/5/5），各自重抽 0 到 max(LEVEL, 10) − 1。
        """
        difference = 2
        midpoint = self.code_length // 2
        left = self.random.randint(difference, midpoint - difference)
        right = self.random.randint(
            midpoint - difference,
            self.code_length - difference,
        )
        first, second = swap_segment(searcher, good, left, right)
        investment = first if self.random.random() < 0.5 else second

        if self.random.random() < self.mutation_rate:
            mutation_count = self.random.choice(self.MUTATION_COUNTS)
            upper_bound = max(
                problem.LEVEL,
                SensorEncoding.RANK_PRECISION,
            )
            for _ in range(mutation_count):
                gene_id = self.random.randrange(self.code_length)
                investment.code[gene_id] = self.random.randrange(upper_bound)
        return investment


    def arrange_resources(self, problem):
        """開啟 h 個評估子程序。"""
        self.evaluator.start(problem, self.h, self.next_seed)

    def close_market(self):
        """搜尋結束或發生例外時關閉評估子程序。"""
        self.evaluator.close()

    def vision_search(self, problem):
        """CodingSE 的一回合（同 SETS，只是沒有 Beta 步長）。

        1. 每個 searcher 和每區每個 good 各投資一次，子代對齊到該 good 的區域。
        2. 平行評估全部 h × n × w 筆投資。
        3. 更新 goods（``update_goods``）。
        4. 用投資前的 goods 和這回合的投資結果算各區潛力，錦標賽替每個 searcher 選區。
        5. searcher 換成所選區域（投資前）最好的 good；E 時要嚴格變好才換。
        """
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
        """錦標賽選區：每個 searcher 隨機抽 TOURNAMENT_SIZE 個區域，選潛力最高的。"""
        selected = np.empty(self.n, dtype=int)
        for searcher_id in range(self.n):
            players = self.random.sample(range(self.h), self.TOURNAMENT_SIZE)
            selected[searcher_id] = max(
                players,
                key=lambda region: probabilities[region, searcher_id],
            )
        return selected

    def region_probabilities(self, goods_fitness, investment_fitness):
        """原版 SE 的投資潛力，回傳 h × n 矩陣：(tb / ta) × 投資平均 × 市占。

        投資平均＝該 searcher 在該區 w 筆投資的平均 fitness；
        市占＝該區 goods 平均 ÷ 全部區域 goods 平均的總和（總和為 0 時各區均分）；
        tb / ta：越久沒被選（tb 大）、被選越少（ta 小）的區域越吸引人。
        """
        investment_quality = np.mean(investment_fitness, axis=2)
        market_quality = np.mean(goods_fitness, axis=1)
        total_quality = float(np.sum(market_quality))
        if abs(total_quality) <= np.finfo(float).eps:
            market_share = np.full(self.h, 1.0 / self.h)
        else:
            market_share = market_quality / total_quality
        history_weight = self.tb / self.ta
        return (
            history_weight[:, None]
            * investment_quality
            * market_share[:, None]
        )

    def update_search_memory(self, problem, evaluation_start):
        """更新區域記憶並記錄 history。

        被選到的區域 ta 加 1（被 k 個 searcher 選到就加 k）、tb 歸 1；其他區域 tb 加 1。
        """
        for region in self.selected_regions:
            self.ta[int(region)] += 1.0
        self.tb += 1.0
        for region in self.selected_regions:
            self.tb[int(region)] = 1.0
        super().update_search_memory(problem, evaluation_start)


__all__ = ["CodingSE"]
