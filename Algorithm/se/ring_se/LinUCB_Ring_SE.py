"""LinUCB-Ring-SE：Ring_SE（SensorEncoding），每組 searcher-good 用 LinUCB 選區段。

區段內範圍仍用 Ring_SE 原本的 80/20 規則；逐組選區段的流程見
:mod:`ring_segment_policy`。

LinUCB（線性上信賴界）：每個候選區段算一個特徵向量 x，分數 = x·θ（預估回饋）
+ α × √(xᵀ A⁻¹ x)（不確定度獎勵，沒怎麼選過的情況分數會加高），選分數最高的。
所有交易共用同一組 (A, b)，θ = A⁻¹ b。

函式一覽（依檔案順序）：

* ``LinUCB_Ring_SE``（繼承 PairSegmentMarket）：每組交易在 h 個候選範圍中，用共用參數的 LinUCB 選一個
  * ``__init__``：Ring_SE 的初始化，再建立 LinUCB 模型 A＝RIDGE·I、b＝0
  * ``_linucb_features``：把一個候選範圍的統計（_pair_segments 的 stat）轉成 9 維特徵，順序同 FEATURE_NAMES
  * ``_choose_segments``：替每組交易選分數最高的區段（同分隨機挑一個），回傳區段編號串列
  * ``_observe_round``：用這回合每組交易的 (選到的特徵 x, 回饋 r) 更新模型：A += x xᵀ、b += r x
"""

from __future__ import annotations

import numpy as np

from Algorithm.se.ring_se.ring_segment_policy import PairSegmentMarket


class LinUCB_Ring_SE(PairSegmentMarket):
    """每組交易在 h 個候選範圍中，用共用參數的 LinUCB 選一個。

    特徵（每個候選區段一列）：常數、有效差異數分組 {1–2, 3–4, ≥5}（0 是基準，
    三欄都是 0）、無效差異數 ÷ 5（最多 1）、範圍長度、searcher 開啟比例、
    搜尋進度、進度 × [有效差異 1–2]。
    模型 (A, b) 在 ``__init__`` 建立，同一個物件跑 lifetime 的各段時會一直延續。
    """

    # 不確定度獎勵的權重 α。
    ALPHA = 0.3
    # A 的初始值 = RIDGE × 單位矩陣（ridge regression 的正則化）。
    RIDGE = 1.0
    FEATURE_NAMES = (
        "constant", "effective_1_2", "effective_3_4", "effective_5_plus",
        "inactive_differences", "span_length", "searcher_active_ratio",
        "progress", "progress_x_effective_1_2",
    )

    def __init__(self, problem, n=8, h=4, w=8, mu=0.4, seed=None):
        """Ring_SE 的初始化，再建立 LinUCB 模型 A＝RIDGE·I、b＝0。"""
        super().__init__(problem, n=n, h=h, w=w, mu=mu, seed=seed)
        size = len(self.FEATURE_NAMES)
        self.linucb_A = self.RIDGE * np.eye(size)
        self.linucb_b = np.zeros(size)

    def _linucb_features(self, stat, progress):
        """把一個候選範圍的統計（``_pair_segments`` 的 stat）轉成 9 維特徵，順序同 FEATURE_NAMES。"""
        e = stat["effective"]
        small = 1.0 if 1 <= e <= 2 else 0.0
        return np.array([
            1.0, small, 1.0 if 3 <= e <= 4 else 0.0, 1.0 if e >= 5 else 0.0,
            min(stat["inactive"], 5) / 5.0, stat["length"], stat["active_ratio"],
            progress, progress * small,
        ])

    def _choose_segments(self, context, pairs):
        """替每組交易選分數最高的區段（同分隨機挑一個），回傳區段編號串列。

        選到的特徵存在 ``_chosen_features``，給 ``_observe_round`` 更新模型。
        這回合所有交易用同一個 θ，回合結束才更新。
        """
        A_inv = np.linalg.inv(self.linucb_A)
        theta = A_inv @ self.linucb_b
        self._chosen_features = []
        choices = []
        for _, _, _, stats in pairs:
            X = np.array([self._linucb_features(s, context["progress"]) for s in stats])
            # 每列 x 的分數 = x·θ + α √(xᵀ A⁻¹ x)；einsum 一次算完 h 列的 xᵀ A⁻¹ x。
            scores = X @ theta + self.ALPHA * np.sqrt(
                np.einsum("ij,jk,ik->i", X, A_inv, X)
            )
            best = np.flatnonzero(scores >= scores.max() - 1e-12)
            pick = int(best[self.random.randrange(len(best))])
            choices.append(pick)
            self._chosen_features.append(X[pick])
        return choices

    def _observe_round(self, context, pairs, choices, rewards, done):
        """用這回合每組交易的 (選到的特徵 x, 回饋 r) 更新模型：A += x xᵀ、b += r x。"""
        for x, reward in zip(self._chosen_features, rewards):
            self.linucb_A += np.outer(x, x)
            self.linucb_b += reward * x


__all__ = ["LinUCB_Ring_SE"]
