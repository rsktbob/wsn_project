# 2027WSN

WSN 感測範圍排程與路由同時最佳化的實驗程式：各種元啟發式演算法（GA、PSO、GWO、SE 系列、量子啟發式）在同一個問題環境下比較網路壽命。
這份只寫結構與怎麼跑；實驗結果看各結果資料夾的 `lifetime_tables.md`。

## 資料夾

| 路徑 | 內容 |
| --- | --- |
| `experiment_algorithms.py` | **主入口**：跑實驗、寫結果（實作在 `experiments/`） |
| `experiments/` | 實驗流程：`cli.py` 參數、`registry.py` 演算法名稱表、`presets.py`／`param_sets.py` 參數組（`paper2023`、`tpe`）、`runner.py` 逐段執行、`reporting.py`／`lifetime_tables.py` 寫結果 |
| `Problem/` | 問題環境：`Problem.py` 地圖、BS、感測等級、能量參數；`services/` 覆蓋、路由、能量、fitness（`fitness_servicev2.py` 為預設，2026-12-22 前叫 v4，`fitness_service.py` 是學長版 v1；舊的 v2／v3／v5 在 `legacy/fitness/`），`evaluation_kernels.py` 是 numba 熱路徑 |
| `State/` | 編碼與解碼：`SensorEncoding.py`（學長的編碼）、`PriorityEncoding.py`（優先權編碼）、量子版編碼、`State.py` 解出來的排程與路由 |
| `Algorithm/` | 演算法，一個 class 一個演算法。`ga/`、`pso/`、`gwo/`、`sno/`、`quantum/`（QEA、QTS、Qdit-TS）、`se/`（`sets/` SA-SETS、`si_sets/`、`ring_se/`、`quantum_region_se/` 碩論方法 Q-Region-SE、`rl/`）、`core/` 共用契約。`*pri` 結尾＝用 PriorityEncoding 的版本。架構說明見 `Algorithm/ARCHITECTURE.md` 與各子資料夾 README |
| `Models/` | RL 模型權重（只有 `*.training.json` 進版控） |
| `CreateMapData.py` | 產生地圖資料夾（`--boundary --sensors --targets --count --seed --prefix --output`） |
| `validation_test.py` | 跑 `tests/` 全部測試（`-j 4` 平行；`--compare tests/baseline.json` 只看新壞掉的） |
| `tests/` | smoke／單元測試與 `baseline.json` |
| `plotting/`、`Draw/` | 畫圖腳本（部分還指向舊地圖路徑） |
| `docs/` | 流程圖、論文圖、計畫書草稿（`proposal/`）、題目提案（`topics/`）、編碼教學網頁（`encoding_tutorial/`）、筆記 |
| `wsn問題研究/` | 量子演算法、SNO 的研究筆記與論文 |
| `legacy/` | 淘汰的演算法、RL 線、舊地圖與舊實驗；不在 registry 與測試內，見 `legacy/README.md` |

## symlink（刻意的，不要刪）

| 名稱 | 指向 | 說明 |
| --- | --- | --- |
| `data` | `../../datasets/2027WSN` | 地圖，無法重新產生 |
| `experiment_results` | `../../runs/2027WSN/experiment_results` | 正式實驗結果 |
| `tmp` | `../../runs/2027WSN/tmp` | 一次性實驗腳本與結果（`tmp/<實驗名>/`） |

- `rm data` 只刪捷徑；`rm -rf data/`（帶斜線）會刪掉真正的地圖。
- `tmp` 是 symlink，裡面的腳本要 `sys.path.insert(0, <2027WSN>)` 或設 `PYTHONPATH`。

## Python 環境

- 用 conda 環境 `wsnenv`：`~/miniconda3/envs/wsnenv/bin/python`（有 numpy、numba、scipy、torch、optuna、ortools、DEAP）。
- shell 預設的 `python`（conda base）沒有 numpy；python-pptx 只裝在 base。

## 怎麼跑

```bash
~/miniconda3/envs/wsnenv/bin/python experiment_algorithms.py \
    --algorithm quantum_region_se ga --maps data/MAP_TEST/100100100_RAND \
    --runs 5 --evaluate 10000 --experiment-name qrse_vs_ga
```

- `--algorithm`：名稱見 `experiments/registry.py`（例：`ga`、`pso`、`gwo`、`sa_sets`、`quantum_region_se`，加 `_pri` 為 PriorityEncoding 版）。
- `--maps`：給地圖資料夾，跑底下所有含 `sensor.csv` 的子資料夾；預設 `data/100100100_QUICK_MAP_TEST`。
- `--param-set`：`paper2023`（預設，學長論文參數）或 `tpe`（TPE 調參結果）。
- `--evaluate`：每段評估次數（預算）。
- `--experiment-name`：結果資料夾名；演算法多時一定要給，否則資料夾名超過 255 字元，結果寫不出來。
- 評估方式：SensorEncoding v1／PriorityEncoding v2 搭配 fitness v1 或 v2 時自動走快速評估（`Algorithm/core/fast_evaluation.py`），只有刷新最佳解時才建 `State`；`evaluate_many`／`evaluate_batch` 會整群一次算，`evaluate` 一條一條算；其他組合或被 monkeypatch 的變體自動走原流程，結果都逐位元相同。
- SE 系列的子程序：單獨跑時開，平行工作裡不開。量執行時間時用環境變數 `WSN_SE_PROCESSES=1`／`0` 固定。2026-12-22 加入快速評估，之後的搜尋時間不能和更早的結果比。
- 續跑：每跑完一場就存進結果資料夾的 `cases.jsonl`。中斷後用**同一條指令加 `--resume <結果資料夾>`**，只跑缺的場次；設定不同會直接報錯，程式碼改過會提醒。正在跑到一半的那幾場要從頭來。`tmp/` 變體的程式碼不在檢查範圍，自己確認沒改過。
- 結果寫在 `experiment_results/<名稱>/`，表格與 CSV 全部跑完才寫；`lifetime_tables.md` 是每張圖的平均、標準差與配對 t 檢定。
- 舊結果資料夾沒有表時：`~/miniconda3/envs/wsnenv/bin/python -m experiments.lifetime_tables <結果資料夾>`。
