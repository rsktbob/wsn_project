# 2027WSN

結構、入口程式與參數見 `README.md`。

## 環境
- Python 一律用 `~/miniconda3/envs/wsnenv/bin/python`；預設 `python` 沒有 numpy。
- `data`、`experiment_results`、`tmp` 是刻意的 symlink，不要刪；`rm -rf data/`（帶斜線）會刪到真正的地圖。

## git
- repo 在這個資料夾（`wsn_project` 根目錄不是 repo）。直接 commit 在 `main`，不開 branch；commit 前一句話說明範圍。
- push 要先問；改完程式提醒使用者該 push。合併、清理類操作給指令讓他自己跑。

## 實驗
- 實驗變體寫在 `tmp/<實驗名>/`（子類別、registry 註冊、記憶體內 monkeypatch），不為實驗在正式程式加參數或重構；正式程式只在使用者明確要求採用時才改。
- 預算沒指定一律只跑、只回報 10000。
- 演算法超過約 8 個或名稱很長時一定加 `--experiment-name <短名>`（資料夾名超過 255 字元，整批結果寫不出來）。
- 看演算法表現直接讀結果資料夾的 `lifetime_tables.md`，不要自己從 summary.csv 重算；舊資料夾沒有表就用 `python -m experiments.lifetime_tables <資料夾>` 補產生。
- 新變體預設用 SensorEncoding；PriorityEncoding（`*_pri`）版只在使用者要求時做。

## 程式設計
- 解碼後不修改：最終解完全由染色體＋確定性解碼器決定；不做解碼後的修補、局部搜尋或寫回染色體。要改善只能改解碼規則本身或重新設計編碼。
- 不要多重繼承：每個類別只繼承一層；父類別（如 `BaseSE`）只放流程骨架。短功能直接寫在用它的類別裡，重複也沒關係；流程不同的演算法不要為了共用零件互相繼承。要往父類別加東西前先問。
- numba njit 不檢查越界，排程等級的邊界驗證（`validate_schedule_bounds` 等）不要刪。
- njit kernel 是 `Problem/services/evaluation_kernels.py` 裡收 ndarray 的自由函式，不要改用 jitclass。
- 驗證效能改動不要用整場總時間（同程式相隔一小時差到 18%）：用單一行程內交錯的微基準；驗證結果沒變用 trace.csv／summary.csv 逐位元比對（排除 elapsed）。
- 只剩一種實作時，類別名、preset 標籤、設定屬性不標版本代號（C5、EF）；docstring 可以記歷史版本。
- 測試：`validation_test.py -j 4 --compare tests/baseline.json`。
