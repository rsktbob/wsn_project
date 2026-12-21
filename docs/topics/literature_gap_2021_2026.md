# 2021–2026 文獻缺口調查（2026-11-15）

> 範圍：可調感測範圍 WSN 壽命、覆蓋＋路由聯合最佳化、量子啟發演算法、解碼式編碼、學習式排程、充電型 WSN、LLM 自動設計啟發式、方法論。
> 做法：網路搜尋（約 25 組關鍵字），**多數只讀到摘要或索引頁，沒有讀全文**；引用前請到出版社頁面確認年份、卷期與內容。

## 一、目前的研究在文獻中的位置

| 方向 | 2021–2026 主要文獻 | 他們做什麼 | 和本研究的差異（缺口） |
|---|---|---|---|
| 可調感測範圍壽命最大化 | Tariq et al. 2023（IEEE TGCN）Shuffled ARSH-FATI；Chen et al. 2020（IEEE TCYB）NEDA［已引 14］；Wu et al. 2018 GA［已引 13］ | 演化「覆蓋方案」＋線性規劃排程每個方案的啟用時間 | 摘要只談覆蓋方案與 LP 排程，**沒有多跳路由**；本研究同時決定感測等級與路由，且逐段依實際剩餘電量重新最佳化 |
| 覆蓋＋路由＋可調半徑聯合 | Yi & Zong 2026（MILP，DOI 10.1177/24056456261462608） | 每段一個覆蓋集，MILP 同時選群首、多跳路由、可變半徑 | 用精確解（MILP），沒有超啟發；**超啟發處理這個聯合問題的近期文獻很少** |
| Search Economics 系列 | Hsu, Tsai, Chiang 2021（IEEE SmartIoT）可調感測範圍的改良超啟發 | SE 團隊的可調範圍 WSN | 2022 之後沒找到 SE 用在 WSN 的新論文 |
| 量子啟發演算法用在 WSN | QEGJOA 2023（MBE，量子演化金豺、duty-cycle 排程）；量子 MOEA/D（NITK，Springer，2021／2024 年份待確認，壽命＋覆蓋）；混沌量子蜜獾 2025（MDPI，節點覆蓋）；GQTS-QNG 2025（CMC，基地台 3D 佈建） | 多是「量子＋隱喻演算法」混合，或用在分群、佈建 | **沒有量子啟發演算法處理可調範圍覆蓋＋路由**；也沒有和 SE 區域結構結合 → Quantum Region SE 補這個缺口 |
| 解碼式／排列編碼 | Mottaki et al. 2023（J. Supercomput.，GA＋禁忌搜尋排程定向感測器覆蓋集）；Kim & Yoo 2020（Sensors，兩群蝙蝠分別選感測與轉送節點）；Hu et al. 2010 forward encoding | 兩階段（先建覆蓋集再排程）或兩個族群分開處理 | **沒找到用貪婪解碼器在解碼時保證覆蓋、同時處理路由的近期論文** → priority 解碼器可當「針對聯合問題的解碼器設計」 |
| 學習式排程 | Gao et al. 2023（吉林大學學報，深度 Q 學習選啟用節點）；Xiong, He, Lu 2025（Mathematics 13(3):532） | DQN 決定啟用哪些節點 | 固定範圍、只有覆蓋、只和貪婪法比 |
| 充電型（太陽能）WSN＋可調範圍 | TCSAR 2022（IEEE Sensors J.）；BCRAS 2025（JIT）；PBTCS 2026（JIT 27(2)） | 機率感測模型、天氣導致的能量變化、貪婪或動態規劃排程 | **沒有超啟發、沒有路由** |
| LLM 自動設計啟發式 | FunSearch 2024（Nature）；EoH 2024（ICML）；ReEvo 2024（NeurIPS）；MeLA 2025（arXiv）；LAURA 2025（UAV 輔助 WSN 路由） | LLM 寫／演化啟發式規則 | WSN 應用幾乎沒有（只有 UAV 路由與一篇佈建） |
| 方法論 | Camacho-Villalón, Dorigo, Stützle 2023（ITOR）；同作者 2023（Intelligent Computing，手動 vs 自動設計） | 批評隱喻式新演算法沒有新意、比較不公平 | 支持本研究的 TPE 公平調參、消融與敏感度分析 |
| 綜述 | Egwuche, Singh, Ezugwu 2023（Annals of OR）；Abdullahi et al. 2025（JTEC，2015–2024 佈建系統性回顧）；Wireless Pers. Commun. 2026 綜述 | WSN 覆蓋／佈建／能量的超啟發綜述 | 可在緒論引用近況 |

## 二、口委可能問的風險

1. **為什麼不用「覆蓋方案＋LP 排程」？** 可調範圍壽命的主流（NEDA、Shuffled ARSH-FATI）都是這個架構。
   要寫清楚：本研究包含多跳路由，並採用「依實際剩餘電量逐段重新最佳化、用到不能用才換」的線上設定（沿用學長的問題模型），和事先排好整體排程的離線設定不同。
   注意：先前的 column generation 探測顯示離線排程上限（約 1272）高於逐段最佳化，所以不要宣稱逐段比較好，只說設定不同。
2. **近期量子啟發演算法很多，差別在哪？** 近期多是「量子＋隱喻」混合；本研究是機率表取代 SE 的 goods，並有消融佐證（goods→機率表 +5.7%）。

## 三、值得實作的題目（判斷）

| 題目 | 補哪個缺口 | 成本 | 價值 | 判斷 |
|---|---|---|---|---|
| A. 充電型（太陽能）WSN 延伸：電量更新加入每段收集的能量，7 種組合重跑 | 充電型＋可調範圍沒有超啟發與路由 | 中（能量模型＋日照資料；演算法不用改） | 中高：2025–2026 熱門、台灣 JIT 團隊在做；逐段重新最佳化正好適合能量隨時間變動 | **最值得做的延伸**（新章節或未來工作） |
| B. LLM 自動設計 priority 解碼規則（開啟順序、等級選法、路由規則讓 LLM 演化） | LLM 自動設計在 WSN 幾乎空白；同時回答「解碼規則是不是隨意定的」 | 中高（要 LLM API 與評估流程） | 高（新技術本身，不是重組），但結果不確定 | **使用者不採用 LLM 方向（11/15），不做** |
| C. 每段和 CP-SAT 最佳解的差距 | 回答「離最佳解多遠」 | 低中（已有 CP-SAT 單段模型，但要改成 fitness v4／新解碼） | 中：強化口試，不是新貢獻 | 有時間可做 |
| D. 覆蓋方案＋LP 排程架構的比較 | 對齊 NEDA／Shuffled ARSH-FATI | 中 | 結果可能對逐段架構不利；先前已否決 CG＋學習式 pricing（重組現有方法） | 不建議實作，改用文字說明設定差異 |
| E. DQN／GNN 學習式排程 | 學習式排程只做固定範圍 | 中高 | 低：本研究 E01–E13 已顯示學習式選擇幫助很小 | 不建議 |
| F. 量子退火／QUBO | 量子退火只做佈建 | 高（硬體與規模限制） | 低 | 不建議 |

## 四、建議補進參考文獻（需逐篇確認）

- U. U. Tariq, H. Ali, M. Hussain, L. Liu, “Shuffled ARSH-FATI: A novel meta-heuristic for lifetime maximization of range-adjustable wireless sensor networks,” IEEE Trans. Green Commun. Netw., 7(3):1217–1233, 2023. DOI 10.1109/TGCN.2023.3278383
- Hsu, Tsai, Chiang, “An improved metaheuristic algorithm for mobile and static wireless sensor network with adjustable sensing range,” IEEE SmartIoT, 2021.
- S. Yi, B. Zong, “Improving performance and lifetime in wireless sensor networks using multihop routing,” 2026. DOI 10.1177/24056456261462608（期刊名待確認）
- Mottaki, Motameni, Mohamadi, GA 與 GA–禁忌搜尋排程定向感測器覆蓋集, J. Supercomput., 2023.
- 量子演化金豺演算法（QEGJOA）用於環境監測 WSN duty-cycle 排程, Math. Biosci. Eng., 20(7), 2023.
- GQTS-QNG 用於 3D 基地台佈建, Comput. Mater. Contin., 2025.
- Gao et al., 深度 Q 學習目標覆蓋, 吉林大學學報（理學版）61(6), 2023；Xiong, He, Lu, Mathematics 13(3):532, 2025.
- TCSAR, IEEE Sensors J., 2022；PBTCS, J. Internet Technol. 27(2), 2026.
- C. L. Camacho-Villalón, M. Dorigo, T. Stützle, Int. Trans. Oper. Res., 2023（隱喻式超啟發批評）。
- F. Liu et al., Evolution of Heuristics, ICML 2024；H. Ye et al., ReEvo, NeurIPS 2024；B. Romera-Paredes et al., FunSearch, Nature 2024.
- Egwuche, Singh, Ezugwu, Annals of Operations Research, 2023（WSN 覆蓋的機器學習與超啟發綜述）。

## 來源

- Shuffled ARSH-FATI：https://www.aminer.org/pub/64e28d293fda6d7f061edd1b 、https://www.peeref.com/works/29161436
- NEDA（TCYB 2020）：https://doi.org/10.1109/tcyb.2020.2977858
- Wu et al. GA：https://dl.acm.org/doi/10.1145/3205651.3205697
- Yi & Zong 2026：https://www.citedrive.com/en/discovery/improving-performance-and-lifetime-in-wireless-sensor-networks-using-multihop-routing/
- Hsu, Tsai, Chiang 2021：https://researchr.org/publication/HsuTC21 ；SE 實驗室頁：https://ailab.cse.nsysu.edu.tw/SE.html
- QEGJOA：https://aimspress.com/aimspress-data/mbe/2023/7/PDF/mbe-20-07-547.pdf
- 量子 MOEA/D：https://idr.nitk.ac.in/items/9020f05b-9b0f-49e9-90d8-85560a1b9539/full
- 混沌量子蜜獾：https://www.mdpi.com/2313-7673/10/12/850
- GQTS-QNG：https://www.techscience.com/cmc/v87n2/66632/ris
- Mottaki et al.：https://springerlink.bibliotecabuap.elogim.com/content/pdf/10.1007/s11227-022-04710-1.pdf
- Kim & Yoo 蝙蝠：https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7374488/
- Gao et al. DQN：https://xuebao.jlu.edu.cn/lxb/CN/Y2023/V61/I6/1432 ；Xiong et al.：https://econpapers.repec.org/RePEc:gam:jmathe:v:13:y:2025:i:3:p:532-:d:1584336
- PBTCS：https://jit.ndhu.edu.tw/article/view/3264 ；BCRAS：https://jit.ndhu.edu.tw/article/view/3191 ；TCSAR：https://www.aminer.cn/pub/621f3fe35aee126c0f65f948
- LAURA／MeLA：https://arxiv.org/html/2507.20541v4 ；LLM 無線網路綜述：https://arxiv.org/pdf/2509.05946
- Camacho-Villalón et al.：https://iridia.ulb.ac.be/~mdorigo/Published_papers/All_Dorigo_papers/CamDorStu2022itor.pdf ；https://doaj.org/article/48dcd3b6aea7468ca5b238a05d9bdde9
- 綜述：https://link.springer.com/10.1007/s10479-023-05657-z 、https://jtec.utem.edu.my/jtec/article/view/6378 、https://link.springer.com/article/10.1007/s11277-026-12065-6
- 量子退火感測器佈建：https://arxiv.org/html/2507.16584v1
- GNN 集合覆蓋：https://arxiv.org/html/2310.07979v2
