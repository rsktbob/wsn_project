# 地圖資料夾說明

地圖本體在 `data/`（symlink 到 `../../datasets/2027WSN`，不進 git），這份說明記錄每個資料夾的設定，地圖遺失時可照這裡重新產生。

用法：`--maps data/<資料夾>` 跑底下所有地圖（依名稱、數字照數值排序），`--maps data/<資料夾>/<地圖>` 只跑一張。每張圖的資料夾內有 `sensor.csv`（座標）、`metadata.json`（規格、map seed、座標雜湊）、`sensor.svg`（示意圖），程式從 `metadata.json` 讀 boundary／sensors／targets。

## 共同設定

- 部署區域為 B×B 正方形，BS 在 (3, 3)。
- target 為固定格點：每邊 ⌈√T⌉ 個，間距 B/(⌈√T⌉+1)，不受 map seed 影響。
- sensor 座標為整數，範圍 3 到 B−4。
- 可行條件：最大感測半徑 15 下，每個 target 至少有 3 顆 sensor 能覆蓋。
- 初始能量 10（`experiments/config.py`，metadata 未記錄）。
- `metadata.json` 的 `geometry_sha256` 是座標雜湊（與 sensor 順序無關），可用來確認重新產生的地圖是否相同。

## 100100100_QUICK_MAP_TEST

- 用途：快速測驗與主表（舊稱 MAP01–06）。
- 規格：B 100，sensor 100，target 100。
- 地圖：MAP01–MAP06，map seed 1001–1006。
- sensor 分布：均勻隨機、座標不重複（`uniform_random_unique`），numpy `RandomState`（MT19937）。
- 產生方式：`CreateMapData.py`（2026-09-19）。重新產生：
  `python CreateMapData.py --count 6 --seed 1001 --prefix MAP --output data/100100100_QUICK_MAP_TEST`

## 100100100_MF_PILOT

- 用途：MeanFlow／flow matching 前導（SensorEncoding 第一段）的訓練、驗證、測試。
- 規格與分布同 100100100_QUICK_MAP_TEST：B 100，sensor 100，target 100，均勻隨機、座標不重複。
- 三個子資料夾，各自當 `--maps` 使用：

| 子資料夾 | 地圖 | map seed |
|---|---|---|
| TRAIN | TRAIN001–140 | 100001–100140 |
| VAL | VAL01–30 | 110001–110030 |
| TEST | TEST01–30 | 120001–120030 |

- 比例 70／15／15（共 200 張）。2026-12-14 由原本的 160／10／30 改成這樣：map seed 不變，TRAIN001–140、VAL01–10、TEST01–30 與舊版座標雜湊完全相同；拿掉 TRAIN141–160，新增 VAL11–30。舊版放在 `tmp/mfpilot_regen_1214/old_160_10_30`。
- 產生方式：`CreateMapData.py`（2026-12-10 初版、2026-12-14 重新產生），例如
  `python CreateMapData.py --count 140 --seed 100001 --prefix TRAIN --output data/100100100_MF_PILOT/TRAIN`
- 與 data/ 其他所有地圖比對座標雜湊，沒有重複。

## MAP_TEST：正式測試圖（規模 × 分布六格）

`MAP_TEST/` 底下六個資料夾：`{806464,100100100,120144144}_{RAND,UNEV}`，各 10 張，共 60 張。`--maps` 只往下找一層，要對每個子資料夾各跑一次（例如 `--maps data/MAP_TEST/806464_RAND`）。2026-12-19 由 `data/` 頂層搬進來，之前的實驗腳本與結果記的是舊路徑 `data/<規模>_<分布>`。

### 均勻隨機分布（RAND，取代 12/01 的 AVG）

三個資料夾同一批產生（2026-12-10），產生程式為 `CreateMapData.py`（均勻隨機、座標不重複、每個 target 至少 3 顆能覆蓋，不合格整張重抽），與 UNEV 配成「均勻／不均勻 × 小中大」。

| 資料夾 | B | sensor | target | 地圖 | map seed | 20 m 格 VMR |
|---|---|---|---|---|---|---|
| 806464_RAND | 80 | 64 | 64 | RAND01–10 | 71001–71010 | 0.78 |
| 100100100_RAND | 100 | 100 | 100 | RAND01–10 | 73001–73010 | 0.79 |
| 120144144_RAND | 120 | 144 | 144 | RAND01–10 | 75001–75010 | 0.79 |

- 重新產生，例如：
  `python CreateMapData.py --boundary 80 --sensors 64 --targets 64 --count 10 --seed 71001 --prefix RAND --output data/MAP_TEST/806464_RAND`
- 每個 target 的覆蓋候選數最少 3、平均約 7.15；與 data/、legacy/data 所有地圖比對座標雜湊，沒有重複。

### 不均勻分布（UNEV，12/01 實驗）

三個資料夾同一批產生（2026-11-30），產生程式為 `tmp/map_uneven/make_maps.py`，numpy `default_rng`（PCG64）。規模取 B = 80／100／120，sensor 數 = target 數 = (B/10)²。

| 資料夾 | B | sensor | target | 地圖 | map seed |
|---|---|---|---|---|---|
| 806464_UNEV | 80 | 64 | 64 | UNEV01–10 | 62001–62010 |
| 100100100_UNEV | 100 | 100 | 100 | UNEV01–10 | 64001–64010 |
| 120144144_UNEV | 120 | 144 | 144 | UNEV01–10 | 66001–66010 |

- 叢集（`cluster_floor_cluster`）：一半 sensor 撒成 3 群（常態分布，σ = 0.12B）；再貪婪補 sensor 直到每個 target 至少 3 顆能覆蓋（補了幾顆記在 `floor_sensors`）；剩下的 sensor 丟回叢集。只收 20 m 格子計數的 VMR（變異數／平均）介於 2 和 5 之間的圖（`vmr_cell_20m`）。
- 注意：`make_maps.py` 仍照舊規則輸出到 `data/<B><S><T>_<ID>/`，重新產生後要手動搬進對應資料夾。
- 同批的均勻版（AVG）是分層抖動（每格一顆），不是均勻隨機，12/10 移到 legacy。

## MF_MAIN（MeanFlow／flow matching 正式訓練用）

2026-12-11 產生，只給訓練與驗證用；測試用上面的 `MAP_TEST/*_RAND`、`MAP_TEST/*_UNEV`（各 10 張），最後才跑一次。均勻／不均勻 × 小中大共 6 格，每格 `TRAIN/TRAIN0001–1000`、`VAL/VAL001–100`，共 6600 張（207 MB）。產生方式與 `*_RAND`、`*_UNEV` 相同。

| 資料夾 | TRAIN map seed | VAL map seed | 產生程式 |
|---|---|---|---|
| MF_MAIN/806464_RAND | 210001–211000 | 215001–215100 | CreateMapData.py |
| MF_MAIN/806464_UNEV | 220001–221000 | 225001–225100 | tmp/meanflow_main/make_unev.py |
| MF_MAIN/100100100_RAND | 230001–231000 | 235001–235100 | CreateMapData.py |
| MF_MAIN/100100100_UNEV | 240001–241000 | 245001–245100 | tmp/meanflow_main/make_unev.py |
| MF_MAIN/120144144_RAND | 250001–251000 | 255001–255100 | CreateMapData.py |
| MF_MAIN/120144144_UNEV | 260001–261000 | 265001–265100 | tmp/meanflow_main/make_unev.py |

- 重新產生（專案根目錄）：`bash tmp/meanflow_main/make_rand.sh`、`python tmp/meanflow_main/make_unev.py`。
- 每個 target 的覆蓋候選數最少 3；平均：RAND 約 7.2，UNEV 約 8.0。20 m 格 VMR：RAND 約 0.78，UNEV 約 3.1（限制在 2–5）。
- 與 data/、legacy/data 所有地圖（共 7182 張）比對座標雜湊，沒有重複。

## 已移到 legacy 的地圖

`legacy/data/` 平放、沒有分資料夾，不能直接當 `--maps` 使用；舊清單在 `legacy/maps/`，路徑已失效。

- RL 線（2026-09～10）：100100100_RLTRAIN01–200（map seed 20001–）、RLTRAINVAL01–40（40001–）、RLTEST01–30（60001–60030）。
- 學長的地圖：A1–A3（含 uneven 版）、DS1–DS5（avg／uneven），沒有 `metadata.json`。
- 12/01 的 AVG（12/10 移入，有分資料夾，可直接 `--maps legacy/data/<資料夾>`）：806464_AVG（seed 61001–61010）、100100100_AVG（63001–63010）、120144144_AVG（65001–65010）。分層抖動：區域切成 √S×√S 格（每格寬 (B−7)/√S），每格隨機放一顆；比均勻隨機整齊太多（20 m 格 VMR 0.24，均勻隨機約 0.75），不符合一般隨機佈置假設，不再使用。

## 新增地圖資料夾

用 `CreateMapData.py --output data/<資料夾>` 產生，然後在這份說明加一段：用途、規格、地圖名稱與 map seed 範圍、分布、產生指令與日期。map seed 範圍不要和上面已用過的重疊。
