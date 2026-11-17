# 提案查證：別人到底缺什麼（2026-11-17）

> 做法：能下載全文的就讀全文（NEDA、PBTCS、BCRAS、Kim & Yoo）；被擋的（MDPI、IEEE、Leicester figshare）讀完整摘要，再用搜尋確認「有沒有人做過」。
> 全文暫存在 scratchpad，沒有放進專案。

## 總結

| 提案 | 原本寫的「別人缺什麼」 | 查證結果 | 怎麼讀到的 |
|---|---|---|---|
| 提案五 補上資料轉送 | NEDA 沒算轉送 | **確認**。只算感測的電，沒有基地台、沒有轉送 | NEDA 全文 |
| 提案五／二 | Shuffled ARSH-FATI 沒算轉送 | **確認**。限制只有「目標都要蓋到」和「電池」兩條 | 完整摘要 |
| 提案二 小範圍合作 | 可調範圍的研究用「範圍內一定偵測到」 | **確認**（NEDA） | NEDA 全文 |
| 提案二 | Kim & Yoo 範圍固定 | **確認**。範圍參數固定；作者自己寫「未來要考慮路由協定」 | 全文 |
| 提案二 | 沒有人做「機率＋合作＋可調範圍＋電池（非太陽能）」 | **確認沒找到**。找到的都是太陽能或充電型 | 搜尋 |
| 報告一 太陽能 | PBTCS／BCRAS 沒算轉送、用簡單規則 | **確認**，而且多發現一件事（見下） | 兩篇全文 |
| 提案一 基地台換位置 | Al-Mamari 不排 sensor 範圍 | **大致確認**，但要改寫（見下） | 完整摘要 |
| 提案一 | 沒有人做「移動基地台＋可調範圍排程」 | **確認沒找到 2021 後的**；但有更早的相近研究 | 搜尋 |
| 提案六 自己學分組 | GOMEA 沒人用在 WSN | **確認沒找到** | 搜尋 |
| 提案七 分數＋翻譯器 | BRKGA 沒人用在 WSN 壽命 | **確認沒找到**；最接近的是無線骨幹網路設計 | 搜尋、兩篇綜述 |
| 提案四 充電車 | MaxCov 不排 sensor | **無法確認**。全文在 IEEE，摘要沒寫 sensor 的模型 | 摘要 |

## 逐篇細節

### NEDA（Chen 等人，IEEE TCYB 51(11)，2021）— 全文

- 問題只有兩個限制：「所有目標同時被蓋到」和「sensor 開的時間受電池限制」。
- 耗電公式：e_i ＝ e_K ×（r_i ／ r_K）²，**只有感測的電**。
- 全文沒有出現 sink、base station、routing、relay、connectivity。
- 實驗：200～1000 顆 sensor、10～100 個目標、10 種範圍、電池 1。比較對象：CGGA、AR-Iterative、Greedy。
- 未來工作只寫「把 NEDA 推廣到同結構的 LP 問題」，沒提路由。

→ **提案五、提案二的缺陷成立。**

### Shuffled ARSH-FATI（Tariq 等人，IEEE TGCN 7(3)，2023）— 完整摘要

- 限制和 NEDA 一模一樣：所有目標被蓋到、開的時間受電池限制。
- 一樣拆成「產生覆蓋方案」＋「LP 排時間」。

→ **缺陷成立**（全文被 Cloudflare 擋，耗電公式沒看到，但限制條件寫得很明確）。

### Kim & Yoo（Sensors 20(13)，2020）— 全文

- 機率感測模型，但參數固定（r_s＝10 m、r_u＝16.5 m），**範圍不能調**。
- 有算轉送（多開中繼），但作者在未來工作寫：「目前只考慮從開啟的 sensor 到 sink 的連通，未來要同時考慮路由協定」。

→ **提案二要引它當「機率模型＋轉送，但範圍固定」的例子。**

### PBTCS（Keh 等人，J. Internet Technol. 27(2)，2026）— 全文

- 有 sink，也用合作偵測機率 1 − ∏(1 − p)。
- 耗電模型**只有感測**：e_i(r) 與半徑平方成正比；通訊耗電只出現在事後的評估指標，不在排程模型裡。
- **目標不是 lifetime**：它在「每天收集的電 ≥ 每天用的電」（能量中性）的限制下，最大化監測品質。
- 它的相關研究段有引 NEDA，表示太陽能團隊知道可調範圍的 lifetime 研究。
- 未來工作：異質 sensor、不同的覆蓋需求。

### BCRAS（同團隊，J. Internet Technol.，2025）— 全文

- 屏障覆蓋（不是目標覆蓋）。
- 直接假設「通訊半徑至少是最大感測半徑的兩倍」，所以**不處理轉送**。
- 分散式，每顆 sensor 自己決定。
- 作者寫的限制：同質 sensor、依賴準確的氣象資料。

→ **報告一要修正：**這兩篇的目標是「能量中性下的品質」，不是 lifetime。我們如果用 lifetime 當目標，要說清楚是不同的設定；或者改成「品質不低於門檻時，撐多久」。

### Al-Mamari 等人（IoT 6(3):54，2025）— 完整摘要

- 決定基地台停在哪些點、各停多久，用 LP 和布穀鳥搜尋；停留點之間的路線用 TSP。
- 耗電考慮**傳送、接收，還有「偷聽」**（overhearing：旁邊的 sensor 收到不是給自己的封包也耗電）。
- **他們發現：不算偷聽，lifetime 會被高估 48%。**
- 摘要完全沒有提到 sensor 的開關、感測範圍、覆蓋目標，看起來是所有 sensor 都在送資料。

→ **提案一的缺陷成立，但要補一句：**我們的耗電模型也沒有算偷聽。如果用 Al-Mamari 當基礎，口試一定會被問。要嘛把偷聽加進模型，要嘛說明為什麼不算。

### 提案一的相近研究（要加進文件）

| 研究 | 年份 | 做了什麼 | 和我們的差別 |
|---|---|---|---|
| Wang, Basagni, Melachrinoudis, Petrioli | 2005 | LP 決定基地台停哪、停多久，lifetime 最多約 5 倍 | sensor 全開、沒有覆蓋排程 |
| Zhong 等人，IEEE/CAA JAS 7(1) | 2020 | 用遺傳規劃演化排程規則，決定基地台怎麼移動 | 沒有可調範圍、沒有覆蓋目標 |
| Liang 等人 | 2010–2012 | 有路線長度限制的基地台停留排程 | 同上 |

→ **2021 年以後沒有人把「基地台移動」和「可調範圍覆蓋排程」放在一起。**

### 提案六、提案七

- GOMEA：搜到的應用只有配電網規劃、GPU 加速、遺傳規劃、多目標，**沒有 sensor network**。
- BRKGA：兩篇綜述（2023、2024）列出的應用，網路類只有「無線骨幹網路設計」，**沒有 sensor network 壽命或覆蓋**。

→ 兩個「沒人用在 WSN」都成立。但要注意：**「沒人用過」本身不是貢獻**，口試委員會問「為什麼這個方法適合 WSN」。提案六有答案（我們證明固定分區無效）；提案七的答案比較弱。

### 提案四

- MaxCov 全文在 IEEE Xplore，學校網路才能下載。摘要只說「以目標覆蓋率當充電排程目標」，沒有寫 sensor 的範圍和開關。
- → **要請你用學校帳號下載全文**，我才能確認。

## 要修改的文件

| 文件 | 修改 |
|---|---|
| [提案一](proposal_1116_1_mobile_sink.md) | 加「偷聽耗電」的風險；加 2005、2020 的相近研究 |
| [提案二](proposal_1116_2_probabilistic_sensing.md) | 標記缺陷已確認；加 Kim & Yoo 的未來工作 |
| [提案五](proposal_1116_5_connected_lmras.md) | 標記缺陷已確認（NEDA 全文） |
| [報告一](topic_report_1_solar_harvesting.md) | 太陽能論文的目標是品質不是 lifetime，要說清楚設定不同 |
| [提案四](proposal_1116_4_charger_coverage.md) | 標記待確認 |
| [提案六](proposal_1116_6_linkage_learning.md)、[提案七](proposal_1116_7_random_key_ipr.md) | 標記「沒人用在 WSN」已查證 |

## 來源

- NEDA 全文：https://vuir.vu.edu.au/45264/
- Shuffled ARSH-FATI 摘要：https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/TGCN.2023.3278383
- Kim & Yoo 全文：https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7374488/
- PBTCS 全文：https://jit.ndhu.edu.tw/article/download/3264/3290
- BCRAS 全文：https://jit.ndhu.edu.tw/article/download/3191/3216
- Al-Mamari 摘要：https://doi.org/10.3390/iot6030054
- Wang 等人 2005：https://ece.northeastern.edu/fac-ece/basagni/papers/WangBMP05.pdf
- Zhong 等人 2020：http://gpbib.cs.ucl.ac.uk/gp-html/Zhong_2020_IJAS.html
- MaxCov：https://ieeexplore.ieee.org/document/10444025/
- GOMEA 應用：https://homepages.cwi.nl/~bosman/publications/2014_mediumvoltagedistributionnetwork.pdf 、https://arxiv.org/pdf/2203.08680
- BRKGA 綜述：https://arxiv.org/pdf/2312.00961 、https://arxiv.org/html/2405.01765v2
