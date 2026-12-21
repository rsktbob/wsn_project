# 報告三：節點故障下的選擇性備援排程

> **11/16 評斷：勉強符合。**近年的基礎只有 DkCEFS（2022）和一篇 2023 的 k 覆蓋 memetic 搜尋（未讀）；C 的「選擇性備援」是我自己想的做法，沒有文獻依據。建議不採用。
> A–D 依 A2Z SOP（Abstract 段）。判斷標準：lifetime。文獻多數只讀到摘要，引用前要確認。

## A. Attention（動機及引題）

可調感測範圍的無線感測網路已能透過排程感測範圍與路由大幅延長 lifetime。但實際部署的 sensor 除了沒電，也會因為硬體損壞、天候、動物破壞而故障。只要一顆關鍵 sensor 或中繼故障，覆蓋或連通就會中斷。如何在節點會故障的環境下維持覆蓋，同時不犧牲太多 lifetime，是值得研究的問題。

## B. But（挑戰）

1. **單點故障：**目前的排程是單覆蓋（每個目標至少一顆 sensor）加上單一路由樹。只蓋得到某個目標的那顆 sensor，或基地台附近的瓶頸中繼，一故障就中斷。
2. **容錯和 lifetime 互相衝突：**標準做法是 k 覆蓋（每個目標至少 k 顆），但全部 k=2 會讓開啟的 sensor 大增，lifetime 明顯下降。
3. **現有方法不處理這個取捨：**k 覆蓋壽命排程多在 2015 年以前（Willson 2015 等），2021–2026 只有分散式協定（DkCEFS 2022），都是固定範圍、沒有多跳路由，也沒有在故障模擬中驗證實際 lifetime。

## C. Cure（我們提出的方法）

我們提出**選擇性備援排程**：不要求所有目標都 k 覆蓋，只針對故障影響最大的地方準備備援。具體做法是：在 fitness 中加入「單點故障損失」，也就是任一顆開啟的 sensor 故障時會斷掉多少目標或多少路由。讓搜尋自己決定哪些脆弱目標和瓶頸中繼值得多開一顆，用少量耗電換大部分的容錯，提高故障環境下的實際 lifetime。

## D. Development（方法設計）

本方法建立在現有的逐段排程框架上（SensorEncoding／PriorityEncoding 解碼、Q-Region-SE 等搜尋演算法、fitness v4），設計如下：

1. **單點故障損失：**候選解解碼後，對每顆開啟的 sensor 計算它故障時失去覆蓋的目標數，以及失去連到基地台路徑的 sensor 數。
2. **脆弱度加權：**目標的權重和能蓋到它的 sensor 數成反比；只蓋得到少數 sensor 的目標權重較高。
3. **fitness：**原 fitness 減去 β × 加權後的最大單點故障損失。
4. **故障處理：**故障發生後，覆蓋還成立就繼續使用；不成立就立刻重新最佳化一段。
5. **路由備援：**解碼時保留每顆 sensor 的第二候選父節點；主父節點故障時改走第二候選，不必等重新最佳化。

---

## 補充一：文獻依據（對應 I／J）

| 文獻 | 做什麼 | 缺陷 |
|---|---|---|
| Willson, Zhang, Wu, Du（INFOCOM 2015） | k 覆蓋最大壽命排程近似演算法 | 固定範圍、同質 sensor；沒有路由 |
| DkCEFS（Wireless Pers. Commun., 2022） | 分散式多層 k 覆蓋＋容錯排程 | 分散式規則；固定範圍 |
| Mo, Qiao, Wang（約 2005） | ω-lifetime：連通＋k 覆蓋機率 ≥ ω 的期望時間 | 舊；理論 |
| Temple 大學 Wu 團隊 | 可調範圍＋離散目標的連通條件 | 舊；不是 k 覆蓋 |
| GRASP k 覆蓋排程 | 最大集合打包、非同步局部協定 | 年份未確認；固定範圍 |
| GA k 覆蓋＋連通佈建（Springer 2023 章節） | 決定 sensor 位置 | 佈建，不是排程 |
| Shuffled ARSH-FATI（IEEE TGCN, 2023） | 可調範圍壽命最大化 | 單覆蓋；沒有故障；沒有路由 |

## 補充二：先導實驗與判斷門檻（對應 E／S）

- **故障模型：**每段每顆開啟中的 sensor 以機率 p 永久故障，p = 0.1%、0.5%、1%。
- **lifetime 定義：**第一次「重新最佳化也無法恢復覆蓋」的時間；另外記錄覆蓋空窗次數。
- **P1 問題存在嗎：**ring_se、Q-Region-SE 照現在的方式排程，故障後立刻重算，p = 0.5%。
  - lifetime 損失 **≥ 5%** 或空窗頻繁 → 值得做；**< 2%** 而且空窗很少 → 停。
- **P2 全部 k=2 的成本：**k=2 的名目 lifetime 下降多少，作為選擇性備援要節省的範圍。
- **正式實驗：**MAP01–06、預算 10000、各 30 場配對 t，各方法用同樣的故障抽樣；比較單覆蓋＋重算、全部 k=2、選擇性備援（不同 β）。
- **風險：**集中式每段重算的恢復能力可能很強，讓 P1 很小；sensor 密度高時替代多，問題不明顯，可加做低密度地圖。

## 來源

- k 覆蓋容錯壽命（Willson et al.）：https://core.ac.uk/download/322417058.pdf
- DkCEFS 2022：https://link.springer.com/article/10.1007/s11277-022-09495-3
- k 連通 m 覆蓋（Li et al. NPC 2007）：https://dl.ifip.org/index.html/db/conf/npc/npc2007/LiCLYS07.pdf
- 連通目標覆蓋壽命最大化：https://ersearch2.cvtisr.sk/vufind/SummonRecord/FETCH-LOGICAL-c461t-69a38a4640a554c8ad2d28b77087f73bc0cdb889365ac173cdae3d5d3c86f49e3
- 異質連通 k 覆蓋（Sensors 16(1):104）：https://www2.mdpi.com/1424-8220/16/1/104
- 連通＋k 覆蓋壽命（ω-lifetime）：https://bohrium.dp.tech/paper/arxiv/5390b2d620f70186a0eebc3c 、https://www.engineering.iastate.edu/~daji/papers/allerton2005.pdf
- 可調範圍連通條件（Temple）：https://cis.temple.edu/~wu/research/publications/Publication_files/JConnCover.pdf
- GA k 覆蓋＋連通佈建：https://springerlink.bibliotecabuap.elogim.com/10.1007/978-3-031-49611-0_17
- Shuffled ARSH-FATI：https://figshare.le.ac.uk/articles/journal_contribution/Shuffled_ARSH-FATI_A_Novel_Meta-Heuristic_for_Lifetime_Maximization_of_Range-Adjustable_Wireless_Sensor_Networks/25609989
