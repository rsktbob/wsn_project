# 碩論題目總覽（整理於 2026-11-30）

所有提過的題目都在這個資料夾。○＝可行、△＝有條件、✗＝不建議。除了電價排程，其他題目都還沒跑先導。

## 推薦順序

1. [提案六 GOMEA 連鎖學習](proposal_1116_6_linkage_learning.md)：直接接上「固定分區沒用」的實驗證據；先導門檻是對 ring_se ≥5%。
2. [提案一 移動基地台](proposal_1116_1_mobile_sink.md)：瓶頸 75% 在 BS 附近；先導門檻是隨機換位置 ≥10%。
3. [提案五 含路由＋LP](proposal_1116_5_connected_lmras.md) 合併 [外部文件藍圖五 Benders](external_1130_hierarchical_routing_review.md)。

## 全部題目

| 日期 | 題目 | 判斷 | 文件 |
|---|---|---|---|
| 10/08 | 電價排程 | ✗（用到不行才換時 807 < SE 1116；Kasbekar 2009 已做） | [早期題目](topics_1008_1115_early.md) |
| 10/09 | 可微分壽命規劃 | △ | [早期題目](topics_1008_1115_early.md) |
| 10/09 | Conformal 風險可控換解 | △ | [早期題目](topics_1008_1115_early.md) |
| 10/09 | 換解成本＋預測 | ✗ | [早期題目](topics_1008_1115_early.md) |
| 11/15 | LLM 演化排程公式 | ✗（不做 LLM） | [早期題目](topics_1008_1115_early.md) |
| 11/15 | 能量回報偽造攻擊 | △ | [早期題目](topics_1008_1115_early.md) |
| 11/15 | RL 紅隊耗電攻擊 | ✗ | [早期題目](topics_1008_1115_early.md) |
| 11/15 | 2021–2026 文獻缺口調查 | 背景資料 | [literature_gap_2021_2026](literature_gap_2021_2026.md) |
| 11/16 | 報告一 太陽能充電型 | △（Ren 2015 已做能量收集＋連通） | [topic_report_1](topic_report_1_solar_harvesting.md) |
| 11/16 | 報告二 耗電不確定穩健排程 | ✗（無近年基礎論文） | [topic_report_2](topic_report_2_robust_energy.md) |
| 11/16 | 報告三 k 覆蓋容錯 | ✗（無近年基礎論文） | [topic_report_3](topic_report_3_fault_tolerant_kcoverage.md) |
| 11/16 | 提案一 移動基地台 | ○ | [proposal_1116_1](proposal_1116_1_mobile_sink.md) |
| 11/16 | 提案二 機率協同覆蓋 | △（最好做，但改了覆蓋模型） | [proposal_1116_2](proposal_1116_2_probabilistic_sensing.md) |
| 11/16 | 提案三 α 覆蓋 | ✗（基礎論文 2013） | [proposal_1116_3](proposal_1116_3_partial_coverage.md) |
| 11/16 | 提案四 充電車 | △（工作量最大） | [proposal_1116_4](proposal_1116_4_charger_coverage.md) |
| 11/16 | 提案五 含路由＋LP | △（可併 Benders；勿做成 CG 翻版） | [proposal_1116_5](proposal_1116_5_connected_lmras.md) |
| 11/16 | 提案六 GOMEA 連鎖學習 | ○ | [proposal_1116_6](proposal_1116_6_linkage_learning.md) |
| 11/16 | 提案七 BRKGA 路徑重連 | △（新意小） | [proposal_1116_7](proposal_1116_7_random_key_ipr.md) |
| 11/16 | 七提案＋三報告總評 | — | [proposal_1116_review](proposal_1116_review.md) |
| 11/17 | 基礎論文缺陷查證 | — | [proposal_1116_verification](proposal_1116_verification.md) |
| 11/30 | 外部文件：分層路由五藍圖 | 只有藍圖五 Benders △～○ | [external_1130](external_1130_hierarchical_routing_review.md) |
| 12/22 | 「排程＋路由都有」的論文整理（11 篇：方法、編碼、漏洞） | 背景資料 | [joint_scheduling_routing_papers_1222](joint_scheduling_routing_papers_1222.md) |
