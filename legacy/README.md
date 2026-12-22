# legacy

不再使用、但保留原始碼與紀錄的實作。這裡的檔案**不在 registry、不在測試套件內**，
也不保證能直接執行（import 路徑仍指向原本的位置）。

## 目錄總覽

| 資料夾 | 內容 | 詳細說明 |
| --- | --- | --- |
| `algorithms/` | 淘汰的演算法：misc、nsga、Routing、Scheduling、map_elites、gomea、BaseGA、SA-SETS 選區變體、QEA3、Q-Ring-SE、Q-SI-SETS、Qdit-TS smooth、CodingSEv2 | 下面各節 |
| `core/` | 只被淘汰演算法用到的 `evaluation.py`、`initialization.py`、`budget.py` | Retired core helpers、Evaluation budget helper |
| `plotting/` | 選區策略第一段的繪圖 | SA-SETS 選區變體 |
| `tests/` | 上述淘汰程式的測試，不在現行測試套件 | 下面各節 |
| `rl_sets/` | RL-SETS v1–v5 | RL-SETS v1–v5 |
| `rl_ring/` | RL-Ring-SETS 系列、LinUCB v2、D3QN | RL-Ring-SETS 系列 |
| `priority_encoding/` | PriorityEncoding 只留 EF 前的完整版本（C4 等） | PriorityEncoding 其他版本 |
| `sa_sets2023/` | 學長 SA-SETS 原始程式重現，**可直接執行** | SA-SETS 2023 原始程式重現 |
| `rl_experiments/` | E01–E06 RL 實驗 | rl_experiments |
| `fitness/` | 舊的 fitness v2、v3、v5（現行只留 v1 學長版、v2 預設；現行 v2 是原本的 v4） | 最後一節 |
| `artifacts/` | 9/19–10/10 原本在 `wsn_project/artifacts/` 的一次性腳本、報告與舊實驗結果 | artifacts |
| `experiment/` | 原 `Algorithm/experiment/`：分散式路由、保留路由、局部排程、量子局部 v2、mealpy GA、TN-GEO 等獨立原型與結果 | experiment |

## RL-SETS v1–v5（2026-10-04 移入，檔案在 `rl_sets/`）

SI_SETS 上的 D3QN 超啟發式：每個 searcher 每回合選一個運算子，事先在訓練地圖上訓練、
正式實驗凍結使用。被 Ring 家族的逐組區段選擇（`LinUCB_Ring_SETS`、`RL_Ring_SETS`）取代。

| 檔案 | 原位置 | 內容 |
| --- | --- | --- |
| `RL_SETS.py` | `Algorithm/se/` | 基底：每個 searcher 從 4 個運算子（區段交換、level＋priority 突變、只改 level、只改 priority）選一個 |
| `RL_SETSv2.py` | `Algorithm/se/` | 角色分離子代（child1／child2）＋能量限制回饋 |
| `RL_SETSv3.py` | `Algorithm/se/` | 一般突變 vs Lévy 重尾突變 |
| `RL_SETSv4.py` | `Algorithm/se/` | 小／中／大三種擾動尺度，回饋含預估壽命 |
| `RL_SETSv5.py` | `Algorithm/se/` | 交配強度 × 突變強度分開選（以 SA 為中心），回饋含 fitness 與壽命 |
| `rl_sets_components.py` | `Algorithm/se/` | v2–v5 共用的 mixin（能量／壽命摘要、環境觀察、隨機策略基準等） |
| `train_rl_sets.py` | 專案根目錄 | v1–v5 的訓練腳本 |
| `smoke_rl_sets.py`、`smoke_rl_setsv5.py`、`smoke_train_rl_sets.py` | `tests/` | 對應的 smoke 測試 |
| `RL_SETS_reward_20260909.md`、`RL_SETSv2_training.md`、`RL_SETSv61.md` | `docs/` | 回饋設計、訓練紀錄與 v61（現 v5）設計文件 |

**結果摘要：** 完整 lifetime 比較（單一訓練 seed）最好約 1031，仍低於同設定 SA-SETS 的 1046；
沒有在多個訓練 seed 下證明勝過 SA-SETS（見 `RL_SETS_reward_20260909.md`）。

**仍留在原處的：**
- 訓練好的模型 `Models/rl_setsv6_60maps_1pass.npz`（現 v4）、`Models/rl_setsv61_*.npz`（現 v5）及其 `.training.json`。
- 歷史實驗結果在 `experiment_results/`。
- `Algorithm/se/d3qn.py`（NumPy D3QN）仍由 `RL_Ring_SETS` 使用。
- `environment_contract()` 已搬到 `Algorithm/se/ring_segment_policy.py`，內容不變。

**若要恢復：** 把檔案移回原位置，並在 `experiments/registry.py`（`ALGORITHM_IMPORTS`、
`RL_SETS_ALGORITHMS`）、`experiments/presets.py`、`experiments/parameter_basis.json`、
`experiments/builder.py`（`rl_sets` 的特殊建構、v4/v5 的隨機策略基準）、
`experiments/config.py`（v4/v5 預設 5000 次評估）、`tests/baseline.json`、
`tests/smoke_selected_algorithms.py`、`tests/smoke_experiment_algorithms.py` 加回對應項目；
`RL_SETS.py` 需要改回自己定義或 import `environment_contract`。

## Retired algorithm families (2026-10-08)

Moved `Algorithm/misc`, `Algorithm/nsga`, `Algorithm/Routing`, and
`Algorithm/Scheduling` into `legacy/algorithms/`. Their former registry entries,
presets and parameter notes were removed, so they no longer appear in
`--algorithm all`. Tests that directly imported these families are retained
in `legacy/tests/` and are not part of the active test suite. They still use
the old import paths and are kept as historical references.

`Algorithm/map_elites` was already empty when this cleanup began: its two
tracked files were deleted in the working tree. The last committed versions
were copied from Git into `legacy/algorithms/map_elites/` without changing
those existing deletions. Its stale registry and preset entries were removed
and its tests archived.

## GOMEA family (2026-10-08)

`Algorithm/gomea` was moved to `legacy/algorithms/gomea/`. The GI-GOMEA,
GPU-GOMEA, and target-coded GI-GOMEA registry entries, presets and parameter
notes were removed. Their dedicated tests and parameter benchmark are in
`legacy/tests/`; the active sensing-mode test no longer imports them.

## SA-SETS 選區變體與 QEA3／QEA 對照組（2026-10-08）

| 檔案 | 原位置 | 內容 |
| --- | --- | --- |
| `algorithms/se/RegionSelectionSA_SETS.py` | `Algorithm/se/` | SA-SETS 加上可替換選區策略的基底 |
| `algorithms/se/EXP3_SA_SETS.py`、`LinUCB_SA_SETS.py`、`Thompson_SA_SETS.py`、`ContextualThompsonIG_SA_SETS.py` | `Algorithm/se/` | 以 bandit 選學長分區的 SA-SETS（`exp3_sa_sets` 等） |
| `algorithms/quantum/QEA3.py`、`qea3_wsn.md` | `Algorithm/quantum/`、`docs/` | QEA3 遷移變體與說明 |
| `tests/smoke_qea3.py` | `tests/` | QEA3 smoke 測試 |
| `plotting/plot_region_policy_first_segments.py` | `plotting/` | 選區策略第一段的繪圖 |

registry、presets、parameter_basis 已移除 `exp3_sa_sets`、`linucb_sa_sets`、`thompson_sa_sets`、
`contextual_thompson_ig_sa_sets`、`qea3`、`qea_random`、`qea_classical`。
`qea_random`／`qea_classical` 只是 `QEA` 的 `update_rule='none'`／`'classical'` 設定，
`Algorithm/quantum/QEA.py` 仍保留這兩種規則；`tests/smoke_qea.py` 與 `experiments/benchmark_qea.py`
已改成只用 `qea`。選區變體被淘汰的原因：學長分區已證明無效，主線改用 Ring。

## Retired core helpers (2026-10-08)

`Algorithm/core/evaluation.py` and `Algorithm/core/initialization.py` were
moved to `legacy/core/`. They are referenced only by archived algorithm families.
The active `Algorithm.core` package no longer exports `BatchEvaluator`.
Restore these files to their former paths along with the retired algorithms
if those implementations are brought back.

## Evaluation budget helper (2026-10-08)

`Algorithm/core/budget.py` was moved to `legacy/core/budget.py`. The active GA
now checks `self.evatime < evaluate` directly before each generation. This
preserves its whole-generation behavior, including a slight budget overshoot.
The removed `iterations_to_reach_budget` helper had no active callers.

## GA 基底封存（2026-10-09）

現行 GA 已合併為 `Algorithm/ga/GA.py`，直接繼承 `Algorithm`。
原 `BaseGA` 保留於 `algorithms/ga/BaseGA.py`，SGA、RGA 的引用已指向此處。
其餘 legacy 執行限制仍如上述，不屬於現行測試套件。

## SA-SETS 2023 原始程式重現（2026-10-13，檔案在 `sa_sets2023/`）

照學長 `codes/2023以恩MWSN/Algorithm/Combine/SA_SETS.py`、`SETSM.py`、`State/CodingState.py` 的**原始程式**
（包含已知錯誤）重寫，只用來重現原版、說明修正前後差多少，不進正式比較。正式比較用 `Algorithm/se/SA_SETS.py`。
這個資料夾**可以直接執行**（`run.py` 在執行時註冊，不改 registry）：

```
python legacy/sa_sets2023/run.py --algorithm sa_sets2023 --fitness-service v1 --maps maps/maps_100100100_a2.json ...
```

| 檔案 | 內容 |
| --- | --- |
| `SA_SETS2023.py` | 繼承正式 SA_SETS，改：軟分區（只強制開、只看原值 == 0）、基因 0–9（FMAX=10，含感測等級）、回傳最好的 searcher |
| `SensorEncoding2023.py` | 原版解碼：v1（無冗餘移除）、原版選父節點打分 `min(⌊連線⌋+路徑/最大路徑, ⌊路徑⌋+連線/最大連線) − 封包量`（BS 路徑容量 0x3F3F3F3F）、容量不足寫回染色體 |
| `verify_decode.py` | 和學長 `CodingState.Decode` 逐顆比對（先跑 `tmp/sa_sets_2023/orig_side.py` 產生 npz） |
| `run.py` | 註冊 `sa_sets2023`（參數同 sa_sets：n8 h4 w2 mu0.4）後呼叫 experiment_algorithms |

**和正式 SA_SETS 的差異：** 分區（軟／強制）、解碼（v1／v3）、選父節點打分、容量不足寫回、基因值域（0–9 mod 6／均勻）、
回傳（最好 searcher／全程最佳）、fitness（v1／v3，用 CLI 指定）。路由優先值兩邊都沒有 0.5（10/13 正式版已拿掉）。
市場流程、identity sensor、CCS、交配、突變組數、goods 更新、選區、期望值、Beta、步長兩邊相同。

**驗證（10/13）：** A2 滿電 200 組學長 CreateCode 染色體，`RING=0`（距離排序，同學長）時開關／等級／下一跳／耗能 200/200 逐顆相同。

**未照抄：** 亂數產生方式（原版子程序的 `random` 沒設種子、無法重現）；原版不算 goods 初始評估、每回合多算 1 次 best_w、迴圈條件 `<=`。

**論文 vs 原始程式：** 論文（第 35–43 頁）寫強制分區、式 44 電量＋距離選 identity、Cr、交配點避開識別位元、goods 菁英、
searcher 直接被較好的投資取代、B_j 用歷史最佳、IBeta(t_b, t_a, e)；原始程式都沒照做，本實作以原始程式為準。

## RL-Ring-SETS 系列（2026-10-13 移入，檔案在 `rl_ring/`）

使用者決定 RL 部分重新設計，整批移出正式程式。**不在 registry、不在測試套件內**；import 路徑仍指向 `Algorithm.se.*`，不能直接執行。

| 檔案 | 原位置 | 內容 |
| --- | --- | --- |
| `RL_Ring_SETS.py`、`RL_Ring_SETSv2.py`、`RL_Ring_SETSpriority.py`、`RL_Ring_SETSpriorityv2.py` | `Algorithm/se/` | 每組 searcher-good 用 D3QN 選區段（v2：v2 特徵＋分級回饋、γ=0；priority 版用 C4） |
| `LinUCB_Ring_SETSv2.py`、`LinUCB_Ring_SETSpriorityv2.py` | `Algorithm/se/` | v2 特徵的 LinUCB 版 |
| `ring_segment_policy.py` | `Algorithm/se/` | **搬移前的完整版本**（PairSegmentMarket、LinUCB、D3QN、v2、`environment_contract`）；正式版只留 PairSegmentMarket＋LinUCB |
| `d3qn.py` | `Algorithm/se/` | NumPy D3QN |
| `train_rl_ring_sets.py` | 專案根目錄 | 訓練腳本 |
| `smoke_ring_segment_policy.py`、`smoke_rl_training_maps.py` | `tests/` | 搬移前完整的測試（正式版 `tests/smoke_ring_segment_policy.py` 只測 LinUCB） |
| `parameter_basis_removed.json` | — | 從 `experiments/parameter_basis.json` 移除的 8 筆說明（含下面兩支） |

**仍留在原處：** `Models/` 的 checkpoint（`rl_ring_sets*`、`rl_ring_setspriority*`、`v2design_*`、`validation_snapshots.pkl.gz`）不動；
`--rl-model` 參數與 `RL_SETS_ALGORITHMS`（現為空集合）保留給下一版 RL。`tmp/` 裡 import `ring_segment_policy` 的 D3QN 部分或 `d3qn` 的舊實驗腳本不能再直接執行。
注意：這些 checkpoint 也因 2026-10-13 SensorEncoding 拿掉 0.5 而不再相容（environment_contract 雜湊）。

**正式程式留下的 LinUCB：** `LinUCB_Ring_SETS`（registry 名 `linucb_ring_se`）、`LinUCB_Ring_SETSpriority`（`linucb_ring_sepri`，C4），good 更新仍是 EE。

**同日移入 `algorithms/se/`、`tests/`：** `CodingSEv2.py`（2021 target 編碼 SE）＋`smoke_codingsev2.py`。`SA_SETS_Target` 同日又依使用者要求搬回正式程式 `Algorithm/se/sets/`。

## PriorityEncoding 其他版本（2026-10-13 移入，檔案在 `priority_encoding/`）

使用者決定 PriorityEncoding 只留 EF（C5：開啟看電量 E/E_max、路由 E/E_max + d/d_max）。這裡是**搬移前的完整檔案**：

| 檔案 | 原位置 | 內容 |
| --- | --- | --- |
| `PriorityEncoding.py` | `State/` | 可切換的 base：開啟 sum／cost（C4）／energy、路由 sum／linear／energy（C4）／far（EF）；level 規則 gain／efficiency／total；單基因版（split_priority=False） |
| `Ring_SETSpriority.py` | `Algorithm/se/` | 定義 `PriorityEncodingC4`、`PriorityEncodingEF` 子類別的版本 |
| `LinUCB_Ring_SETSpriority.py` | `Algorithm/se/` | C4 版 LinUCB（正式版已改 EF） |
| `smoke_priority_decode_kernel.py`、`smoke_ring_setspriority.py` | `tests/` | 含 C4／單基因的舊測試 |

正式版 `State/PriorityEncoding.py` 現在就是 EF（不再有 `PriorityEncodingEF` 類別名），對舊 EF 300 組染色體（電量不均）解碼逐欄位相同。
`_delivery_cost`（C_s，給 C4 的 cost base 與 QUBO 用）移到 `Qubo/sensor_levels.py`。PriorityEncoding 的 0.5 偏移仍保留。

## Q-Ring-SE（2026-10-18 移入）

使用者決定移出正式程式。**不在 registry、不在測試套件內**；import 路徑仍指向 `Algorithm.quantum.QRing_SE`，不能直接執行。

| 檔案 | 原位置 | 內容 |
| --- | --- | --- |
| `algorithms/quantum/QRing_SE.py` | `Algorithm/quantum/` | Ring_SE 的每個 good 加一組 Q-bit 機率 `Q_k`（QuantumSensorEncoding 溫度計閘）＋吸引子 `b_k`；child1 從 `Q_k` 觀測選到的段，child2 同 Ring_SE；旋轉只在觀測段內；接受規則 EE |
| `tests/smoke_qring_se.py` | `tests/` | smoke 測試 |

registry 名 `qring_se`；移除的 preset：n8 h4 w8 mu0.4、rotation 0.05π、probability_floor 0.01、init_confidence 0.0，
label `Q-Ring-SE (Ring-SE with Q-bit goods)`。parameter_basis 說明：exploratory defaults, not tuned。

**仍留在原處：** `State/QuantumSensorEncoding.py`（QEA 也用）；`Ring_SE.py` 註解裡提到 QRing_SE 的文字未改。
**若要恢復：** 檔案移回原位置，並在 `experiments/registry.py`、`experiments/presets.py`、`experiments/parameter_basis.json` 加回 `qring_se`。

## Q-SI-SETS（2026-10-18 移入）

使用者決定移出正式程式。**不在 registry、不在測試套件內**；import 路徑仍指向 `Algorithm.quantum.QSI_SETS`，不能直接執行。

| 檔案 | 原位置 | 內容 |
| --- | --- | --- |
| `algorithms/quantum/QSI_SETS.py` | `Algorithm/quantum/` | SI_SETS 的每個區域 good 加一組 Q-bit 機率 `Q_rk`＋吸引子 `b_rk`；child1 從 `Q_rk` 觀測交配段，child2 同 SI_SETS；旋轉比對兩解的閘目標（修正 QRing_SE 觀測解較好時不轉的問題）；good 更新 EN |
| `tests/smoke_qsi_sets.py` | `tests/` | smoke 測試 |

registry 名 `qsi_sets`；移除的 preset：n8 h4 w8 mu0.4、rotation 0.05π、probability_floor 0.01、init_confidence 0.0，
label `Q-SI-SETS (SI-SETS with Q-bit goods)`。parameter_basis 說明：same defaults as qring_se, not tuned。

**結果（10/13）：** 三個版本都沒贏 si_sets，最好的 guided 只追平。
**若要恢復：** 檔案移回原位置，並在 `experiments/registry.py`、`experiments/presets.py`、`experiments/parameter_basis.json` 加回 `qsi_sets`。


## Qdit-TS smooth（2026-11-03 移入）

使用者決定移出正式程式。**不在 registry、不在測試套件內**；import 路徑仍指向 `Algorithm.quantum.QditTS_Smooth`，不能直接執行。
平滑在所有測試都沒贏 Qdit-TS（10/18：kernel (1, 0.25) 1068.5 對 kernel (1,)＝Qdit-TS 1079.7）。

| 檔案 | 原位置 | 內容 |
| --- | --- | --- |
| `algorithms/quantum/QditTS_Smooth.py` | `Algorithm/quantum/` | Qdit-TS 的更新改成把旋轉角分攤到最好／最差選項附近（kernel），等級與優先順序都平滑 |
| `tests/smoke_qdit_ts_smooth.py` | `tests/` | smoke 測試 |

registry 名 `qdit_ts_smooth`；移除的 preset：n30、rotation 0.2π、kernel (1.0, 0.25)、probability_floor 0.01，label `Qdit-TS smooth`。

**若要恢復：** 檔案移回原位置，並在 `experiments/registry.py`、`experiments/presets.py`、`experiments/parameter_basis.json` 加回 `qdit_ts_smooth`。

## rl_experiments（10/22）

`Algorithm/se/rl/experiments/` 的 E01–E06 整批移來（程式、README、設計圖）；資料、checkpoint、log 在 `runs/2027WSN/rl/legacy/E0?/`，
各資料夾的 `data`、`results` 捷徑已重新指到那裡（E04、E05 原本直接放在程式資料夾的 7.6 GB 資料也搬去了）。
E01–E06 的 `common.py` 用 `HERE.parents[4]` 找專案根目錄，移到這裡後路徑層數不同，要重跑需先修這點。
E07 用到的 E03／E06 環境程式已複製進 E07（`base_e03.py`、`base_e06.py`），不再引用這裡。

## artifacts（2026-10-25 移入，原 `wsn_project/artifacts/`）

9/19–10/10 的一次性腳本、報告和實驗結果。**全部早於 GA 重寫（10/09）和拿掉 0.5（10/13），數字已過時，不能拿來和現在的結果比較。**
腳本裡的 `Path(__file__).resolve().parents[1]` 原本指向 `wsn_project/`，搬到這裡後路徑錯了，要重跑需先修。

**論文規劃文件**

| 檔案 | 內容 |
| --- | --- |
| `RL導引超啟發式WSN研究與論文時程規劃.docx`、`build_rl_thesis_plan.py`、`rendered_rl_thesis_plan/` | 9/19 的 RL 論文時程規劃，產生腳本與渲染頁面 |
| `WSN研究與論文時程規劃_日期週次修正.docx`、`fix_schedule_dates.py`、`rendered_schedule_date_fix/` | 上面那份的日期週次修正版 |
| `revise_wsn_ad_slides_20261002.py`、`wsn_ad_pptx_validation_20261002.json` | 10/02 報告投影片 A–D 頁修改與檢查 |

**稽核、基準（每支 `.py` 配一份同名 `.json` 結果）**

| 檔案 | 內容 |
| --- | --- |
| `benchmark_fitness_20261001`、`benchmark_fitness_fullradius_20261001` | fitness 評估計時（不含 import、JIT 暖機） |
| `quantum_encoding_audit_20261001` | 量子編碼的有限代數檢查，不是量子基準 |
| `ring_sets_evidence_audit_20261002`、`ring_setsv2_evidence_audit_20261002` | Ring_SETS／v2 初始狀態小診斷 |
| `sa_ring_results_review_20261002.json` | sa_sets vs ring_sets、不分區消融的統計檢查 |

**舊實驗結果（各資料夾有 README）**

| 資料夾 | 內容 |
| --- | --- |
| `qea_global_20261004/` | 全局 QEA 初步比較（MAP01–03、3006 次評估、單次最佳化） |
| `qea_maps_100100100_budget10000_20261004/` | QEA／GA／qea_classical／qea_random 單次最佳化，預算 10000 |
| `qea_full_lifetime_budget10000_20261004/` | 同上四種方法的完整 lifetime |
| `sets_vs_qea_full_lifetime_budget10000_20261004/` | QEA 對 sa／si／ring_sets／ring_setspriority 的 lifetime |
| `qea3_map01_lifetime_20261005/`、`qea3_full_lifetime_budget10000_20261005/` | QEA3 MAP01 試跑、六圖 lifetime |
| `distributed_routing_v1_20261005/` | 分散式路由原型（等級固定 5、三種路由策略），不能和壽命直接比 |
| `ga_variants_six_maps_20261010/` | GA／菁英 GA／自適應 GA 六圖比較（預算 1000，舊 GA） |
| `summarize_*.py`、`finish_*_report.py`、`*_report_status.log` | 上面幾批的彙整腳本和自動彙整紀錄 |

**SE 流程重構紀錄**

| 資料夾 | 內容 |
| --- | --- |
| `se_flow_refactor_20261002/`、`se_flow_refactor_20261003/` | 10/02–10/03 SE 流程重構前後的結果比對 |
| `se_common_flow_20261003/` | SE 共用流程重構後的驗證，含重構前原始碼 `source_before.tar.gz` |

**備份**

| 檔案 | 內容 |
| --- | --- |
| `wsn_research_before_cleanup_20261002.tar.gz` | 10/02 整理前 `wsn問題研究` 的 markdown 文件（量子編碼、代理模型、CP-SAT 文獻調查、2023 計劃書等） |

## experiment（2026-11-03 移入，原 `Algorithm/experiment/`）

整個資料夾原封不動搬來（程式、設計文件、log、`results/`、`.numba_cache`），各子專案說明見資料夾內 README。
程式裡的 `from Algorithm.experiment...` 仍指向原位置，要重跑需先把 import 改成 `legacy.experiment...` 或移回原位。

## fitness 舊 v2、v3、v5，以及 v4 改名 v2（2026-12-22，檔案在 `fitness/`）

`--fitness-service` 現在只剩 `v1`（學長版）和 `v2`（預設）。**現在的 v2 就是原本的 v4，公式沒變，只改名字。**

| 看到的名字 | 2026-12-22 之前指的是 | 現在的檔案 |
| --- | --- | --- |
| v1 | 學長版 | `Problem/services/fitness_service.py`（沒變） |
| **v4** | 11/06 起的預設 | `Problem/services/fitness_servicev2.py`（**改叫 v2**） |
| **v2** | 10 月的舊版，公式不同 | `legacy/fitness/fitness_servicev2.py` |
| v3、v5 | 同名 | `legacy/fitness/fitness_servicev3.py`、`fitness_servicev5.py` |

**同名檔案：** `Problem/services/fitness_servicev2.py`（現行，原本的 v4）和 `legacy/fitness/fitness_servicev2.py`（10 月的舊 v2）檔名、類別名都一樣，但**公式不同**，看資料夾分辨。

**看舊結果：** `summary.csv`、`config.json`、週報、文件裡 12/22 之前的 fitness `v4`＝現在的 v2；12/22 之前的 `v2`＝舊 v2，**不能和現在的 v2 比**。
更早的舊名：10/12 前後的「V5」是舊 v2 或 v3（例如 `plotting/fitness_curve_experiment.py` 的 V5 是舊 v2）。

共同的品質 Q ＝ 0.3 ×（1 − 全網耗電比）＋ 0.7 ×（1 − 最差 target 耗電比），耗電比＝這個排程的耗電／目前電量。
可行解的 fitness 都是 Q；c＝未覆蓋 target 比例，T＝target 數。

| 版本 | 沒蓋滿（沒有斷線、缺電） | 斷線或電量變負 | 和現行 v2 的差別 |
| --- | --- | --- | --- |
| 舊 v2 | −c − (0.5/T)(1 − Q) | −2 − c − 斷線比例 − 缺電比例 | 沒蓋滿時品質只用來分平手；不可行分兩級 |
| v3 | 0.5Q − 0.5 − c | 同舊 v2 | 不可行分兩級 |
| v5 | 0.5Q − 0.5 − c | 0.5Q − 0.5 − c | Q 的最差 target 只算還付得起感測成本的 sensor |
| 現行 v2（原 v4） | 0.5Q − 0.5 − c | 0.5Q − 0.5 − c | |

**搬走的原因：** 現行 v2 把 v3 的兩級不可行合併成一級，取代舊 v2、v3（11/06 起為預設）；
v5 對現行 v2 的 lifetime 是 GA −1.0%、Q-Region-SE −0.9%，都不顯著，沒採用（11/23）。

**重跑舊腳本要注意：**
- 寫 `v4` 的（`tmp/` 裡 11 月以後的多數腳本，例如 `tpe_1215/scale_run.py`）：會報錯，把 `v4` 改成 `v2` 就好；import `FitnessServiceV4` 的改成 `FitnessServiceV2`。
- 寫 `v2` 的（`legacy/experiment/`、10 月的 `tmp/` 腳本）：**不會報錯，但會用到現在的 v2**，要重現舊結果得照下面註冊舊 v2。
- 寫 `v3` 的（`Algorithm/se/rl/experiments/` 的 E07–E13）：會報錯，要先註冊 v3。

**要再用舊版：** 在自己的腳本裡註冊，不用搬回去（正式程式不改）：

```python
from experiments.config import FITNESS_SERVICES
from legacy.fitness.fitness_servicev3 import FitnessServiceV3
FITNESS_SERVICES["v3"] = FitnessServiceV3   # 要在 build_problem／experiment_algorithms.main() 之前
```

舊 v2 用 `from legacy.fitness.fitness_servicev2 import FitnessServiceV2`，註冊名用 `"v2_old"`，不要蓋掉 `"v2"`。
這三版不支援快速評估，會自動走原流程（編碼 → `State` → fitness），結果正確但較慢。
舊 v2、v3 的測試在 `legacy/tests/smoke_fitness_service.py`，可直接執行。
