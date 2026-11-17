"""Search Economics（SE）的流程骨架。

所有 SE 演算法共用的只有這個主迴圈：

    initialize_market → arrange_resources →
    重複 { vision_search → update_search_memory } 直到預算用完 → close_market

每回合怎麼投資、怎麼選區、怎麼更新，都寫在各演算法自己的類別裡。

SE 用語（各子類別共用）：

* searcher（搜尋者）：``n`` 個，每個是一條目前正在走的解（染色體）。
* region（區域）：``h`` 個。各家族意義不同——SETS／SI_SETS 是 identity sensor
  的開關組合；Ring_SE 是 sensor 環狀順序上的一段範圍。
* good（商品）：每區 ``w`` 個（Ring_SE 是全部共用 ``w`` 個），給 searcher
  交配用的參考解。
* 投資（invest）：searcher 和 good 交配（＋以機率 ``mu`` 突變）產生新解並評估，
  每評估一個新解用掉一次預算。
* ``evatime``：已用掉的評估次數；``history[k]``：第 k 次評估時的歷史最佳 fitness。
* ``self.fitness``／``best_state``：目前為止最好的 fitness 與解碼後的解，
  由 ``Algorithm.update_best`` 在每次評估時自動更新，所以搜尋中途不會遺失最好解。

函式一覽（依檔案順序）：

* ``BaseSE``（繼承 Algorithm）：SE 主迴圈，加上每個 SE 演算法都要有的狀態
  * ``__init__``：存參數、亂數產生器與空的市場狀態（searcher、history 等）
  * ``create_candidate``：產生一條新的候選解
  * ``initialize_market``：建立 n 個 searcher 並各評估一次
  * ``arrange_resources``：搜尋開始前的資源準備（例如開評估子程序）
  * ``vision_search``：市場的一個回合：投資、選區、更新 searcher 與 goods
  * ``update_search_memory``：把這回合用掉的每次評估，都記成目前的歷史最佳 fitness
  * ``close_market``：搜尋結束的收尾（例如關評估子程序）
  * ``search``：用 budget 次評估跑完一次 SE 搜尋，回傳最好的解（解碼後的 WSN 狀態）
"""

from __future__ import annotations

import numpy as np

from Algorithm.core.Algorithm import Algorithm


class BaseSE(Algorithm):
    """SE 主迴圈，加上每個 SE 演算法都要有的狀態。

    參數：
        problem：WSN 問題（目前這一段的網路與電量）。
        n：searcher 數。
        h：區域數。
        w：每區 good 數（Ring_SE 是共用 good 數）。
        mu：每個子代的突變機率（0–1）。
        code_length：染色體長度；SensorEncoding 是 sensor 數 × 2。
        seed：亂數種子；同 seed 結果可重現。
    """

    # 更新規則的菁英設定（各演算法自己的更新都讀這兩個；改這裡全部演算法一起改）。
    # True＝E：嚴格變好才換；False＝N：一律換成最好的候選。
    # 預設 EN：searcher 菁英、good 不菁英。
    SEARCHER_ELITIST = True
    GOOD_ELITIST = False

    def __init__(
        self,
        problem,
        n=5,
        h=4,
        w=2,
        mu=0.2,
        code_length=None,
        seed=None,
    ):
        """存參數、亂數產生器與空的市場狀態（searcher、history 等）；市場在 initialize_market 才建立。"""
        super().__init__(seed=seed)
        self.n = int(n)
        self.h = int(h)
        self.w = int(w)
        self.mutation_rate = float(mu)
        self.code_length = (
            None if code_length is None else int(code_length)
        )
        # ``length`` 是其他演算法家族與實驗診斷慣用的染色體長度名稱，保留同義別名。
        self.length = self.code_length

        if self.n <= 0 or self.h <= 0 or self.w <= 0:
            raise ValueError("n, h, and w must be positive")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mu must be between 0 and 1")

        # 結果資料夾用的名稱，例如 "SA_SETS_8_4_2_0.4"。
        self.name = (
            f"{self.__class__.__name__}_{self.n}_{self.h}_{self.w}_"
            f"{self.mutation_rate}"
        )
        self.searchers = []                                # n 條 searcher 染色體
        self.searcher_fitness = np.array([], dtype=float)  # 各 searcher 的 fitness
        self.selected_regions = np.array([], dtype=int)    # 各 searcher 目前所在／選到的區域
        self.iterations_completed = 0                      # 已完成的回合數
        self.evaluation_limit = 0                          # 本次搜尋的評估預算

    def create_candidate(self, problem, region=None):
        """產生一條新的候選解；給 ``region`` 時要符合該區的限制。子類別必須實作。"""
        raise NotImplementedError

    def initialize_market(self, problem, initial_state=None):
        """建立 n 個 searcher 並各評估一次；searcher i 一開始放在區域 i mod h。

        ``initial_state`` 有給時，第 0 個 searcher 直接用它（預設流程不會給）。
        子類別通常先做自己的準備（選 identity sensor 等），呼叫這裡建 searcher，
        再接著建立 goods。
        """
        self.selected_regions = np.arange(self.n, dtype=int) % self.h
        self.searchers = [
            self.create_candidate(problem, region=int(region))
            for region in self.selected_regions
        ]
        if initial_state is not None and self.searchers:
            self.searchers[0] = initial_state.copy()

        self.searcher_fitness = self.evaluate_many(problem, self.searchers)

    def arrange_resources(self, problem):
        """搜尋開始前的資源準備（例如開評估子程序）；預設什麼都不做。"""

    def vision_search(self, problem):
        """市場的一個回合：投資、選區、更新 searcher 與 goods。子類別必須實作。"""
        raise NotImplementedError

    def update_search_memory(self, problem, evaluation_start):
        """把這回合用掉的每次評估，都記成目前的歷史最佳 fitness。

        ``evaluation_start`` 是這回合開始時的 ``evatime``；有區域記憶（Beta 的
        ta／tb）的演算法會覆寫這個函式，先更新記憶再記歷史。
        """
        history_end = min(int(self.evatime), len(self.history))
        if history_end > evaluation_start:
            self.history[evaluation_start:history_end] = self.fitness

    def close_market(self):
        """搜尋結束的收尾（例如關評估子程序）；就算中途發生例外也會執行。預設什麼都不做。"""

    def search(self, problem, budget, state=None):
        """用 ``budget`` 次評估跑完一次 SE 搜尋，回傳最好的解（解碼後的 WSN 狀態）。

        停止條件（任一成立就停）：
        * 評估次數用完；
        * 回合數達 ``max_iterations``；
        * ``early_stopped`` 被設成 True；
        * 一整回合沒有用掉任何評估（避免無窮迴圈）。

        ``state`` 是共同介面保留的參數，SE 沒有用到。
        結束後 ``final_coding`` 是最好解的染色體，``history`` 補滿到預算長度。
        """
        self.evaluation_limit = max(1, int(budget))
        self.history = np.zeros(self.evaluation_limit, dtype=float)
        self.evatime = 0
        self.iterations_completed = 0
        self.reset_best()

        # 初始 searcher／goods 的評估也算在預算裡，history 同樣記到最佳值。
        self.initialize_market(problem)
        initial_end = min(int(self.evatime), len(self.history))
        self.history[:initial_end] = self.fitness
        self.arrange_resources(problem)
        try:
            while (
                self.evatime < self.evaluation_limit
                and self.iterations_completed < self.max_iterations
                and not bool(getattr(self, "early_stopped", False))
            ):
                evaluation_start = int(self.evatime)
                self.vision_search(problem)
                self.update_search_memory(problem, evaluation_start)

                # 通知外部監聽者（進度輸出、實驗記錄）這回合結束了。
                self.on_iteration_finish(
                    problem=problem,
                    state=self.best_state,
                    iteration=self.iterations_completed,
                    run=0,
                    best_value=self.best_objectives,
                    fitness=self.fitness,
                )
                self.iterations_completed += 1
                if self.evatime <= evaluation_start:
                    break
        finally:
            self.close_market()

        # 提早停下時，剩下的 history 用最後的最佳值補滿。
        if self.evatime < len(self.history):
            self.history[self.evatime :] = self.fitness
        if self.best_state is None:
            self.final_coding = None
            return None

        candidate_code = getattr(self.best_candidate, "code", None)
        self.final_coding = (
            self.best_candidate.copy()
            if candidate_code is not None
            else None
        )
        return self.best_state.copy()


__all__ = ["BaseSE"]
