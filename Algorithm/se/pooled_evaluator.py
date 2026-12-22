"""SE 演算法共用的投資表評估：用 h 個常駐子程序，或直接在主程序算。

投資、對齊、更新 goods 都在主程序做；這裡只把一張投資表分給子程序評估，
再照原本的順序收回。演算法以 ``self.evaluator = PooledEvaluator()`` 持有它。

使用順序：``start``（arrange_resources 時）→ 每回合 ``evaluate`` →
``close``（close_market 時）。

投資表的形狀是「列的串列」：``investments[row][col]`` 是一條候選解。
一列整批送給同一個子程序；SETS 一列＝一個區域，SI_SETS／Ring_SE 一列＝一個 searcher。

要不要開子程序（結果相同，只差時間）：單獨跑時開，等待最短；自己就是平行工作的
子程序時不開，把核心留給其他工作。環境變數 ``WSN_SE_PROCESSES=1``／``0`` 可強制開／不開。
不能用快速評估的組合一律開。

函式一覽（依檔案順序）：

* ``use_processes``：可以用快速評估時，要不要開子程序
* ``evaluate_row``：評估一批候選解；能用快速評估就不建 State
* ``_worker_loop``：子程序主迴圈：每收到一批候選解就評估並回傳，收到 None 就結束
* ``PooledEvaluator``：評估投資表，結果依原本的列順序合併
  * ``__init__``：只建立空的子程序池
  * ``start``：記下子程序數；第一次用到時才開（``_open_pool``）
  * ``close``：搜尋結束或發生例外時關閉評估子程序
  * ``route``：第 i 列交給子程序 i % h，再依列順序逐列回傳結果（generator）
  * ``evaluate``：評估每一列投資，回傳和投資表同形狀的 fitness 矩陣
"""

from __future__ import annotations

import os
from multiprocessing import Pipe, Process, parent_process

import numpy as np


def use_processes():
    """規則見檔案開頭。"""
    forced = os.environ.get("WSN_SE_PROCESSES")
    return parent_process() is None if forced is None else forced == "1"


def evaluate_row(problem, segment, candidates):
    """回傳 ``[(candidate, state, objectives), ...]``；用快速評估的 ``state`` 是 ``None``。

    解碼可能把 ``candidate`` 的 level 改成 0（SensorEncoding 路由失敗時），所以一起回傳。
    """
    if segment is not None and all(segment.supports(problem, c) for c in candidates):
        batch = segment.evaluate_many(candidates)
        return [(candidate, None, values) for candidate, values in zip(candidates, batch)]

    results = []
    for candidate in candidates:
        state = candidate.decode(problem)
        objectives = np.asarray(problem.evaluate_state(state), dtype=float)
        state.objectives = objectives.copy()
        results.append((candidate, state, objectives))
    return results


def _worker_loop(problem, segment, connection):
    """子程序主迴圈：每收到一批候選解就評估並回傳，收到 ``None`` 就結束。"""
    while True:
        candidates = connection.recv()
        if candidates is None:
            break
        connection.send(evaluate_row(problem, segment, candidates))
    connection.close()


class PooledEvaluator:
    """評估投資表，結果依原本的列順序合併。"""

    # 目前這段搜尋的快速評估資料；evaluate 時從演算法取得。
    _segment = None

    def __init__(self):
        """只建立空的子程序池。"""
        # 每個子程序一組 (process, connection)；沒開時是 None。
        self._pool = None

    def start(self, problem, worker_count, next_seed):
        """記下子程序數；第一次用到時才開。

        子程序不用亂數，但仍替每個子程序抽一個 ``next_seed()``（不開也要抽），
        讓主程序的亂數序列和舊版（每個子程序有自己 seed）相同。
        """
        self._problem, self._worker_count = problem, worker_count
        for _ in range(worker_count):
            next_seed()

    def _open_pool(self):
        self._pool = []
        for _ in range(self._worker_count):
            parent_connection, child_connection = Pipe()
            process = Process(
                target=_worker_loop,
                args=(self._problem, self._segment, child_connection),
            )
            process.start()
            self._pool.append((process, parent_connection))

    def close(self):
        """搜尋結束或發生例外時關閉評估子程序；沒開過就直接返回。"""
        if self._pool is None:
            return
        # 先通知全部子程序結束（子程序可能已經掛掉，送不出去就略過），再逐一等它們退出。
        for _, connection in self._pool:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process, connection in self._pool:
            process.join()
            connection.close()
        self._pool = None

    def route(self, investments):
        """第 i 列交給子程序 ``i % h``，再依列順序逐列回傳結果（generator）。

        每列結果是 ``evaluate_row`` 的回傳值。
        先把所有列都送出去讓子程序同時跑，再依序收結果。
        """
        if self._pool is None:
            if self._segment is not None and not use_processes():
                # 不開子程序：整張表一起算，再切回一列一列。
                copies = [candidate.copy() for row in investments for candidate in row]
                results = iter(evaluate_row(self._problem, self._segment, copies))
                for row in investments:
                    yield [next(results) for _ in row]
                return
            self._open_pool()
        worker_count = len(self._pool)
        assignments = [row_id % worker_count for row_id in range(len(investments))]
        for row, worker_id in zip(investments, assignments):
            self._pool[worker_id][1].send(row)
        # 同一個子程序的回應依送出順序回來，所以照分配順序逐一 recv 即可。
        for worker_id in assignments:
            yield self._pool[worker_id][1].recv()

    def evaluate(self, algorithm, problem, investments):
        """評估每一列投資，回傳和投資表同形狀的 fitness 矩陣。

        副作用（都寫回 ``algorithm``）：
        * 投資表裡的候選解換成子程序傳回來的版本；
        * 每評估一條 ``evatime`` 加 1；
        * 刷新最佳的解一定會呼叫 ``update_best``；沒有 State 的先用原流程建出來。
        fitness 是各目標值相加。
        """
        self._segment = getattr(algorithm, "_segment", None)
        scores = []
        for row, results in enumerate(self.route(investments)):
            row_scores = []
            for col, (candidate, state, objectives) in enumerate(results):
                original = investments[row][col]
                investments[row][col] = candidate
                fitness = float(np.add.reduce(objectives))
                algorithm.evatime += 1
                if state is None and algorithm.is_new_best(fitness):
                    state = self._segment.build_state(original.copy(), objectives)
                if state is not None:
                    algorithm.update_best(problem, state, objectives, fitness,
                                          candidate=candidate)
                row_scores.append(fitness)
            scores.append(row_scores)
        return np.asarray(scores, dtype=float)


__all__ = ["PooledEvaluator", "evaluate_row", "use_processes"]
