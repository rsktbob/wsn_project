# SNO（Space Net Optimization）演算法：空間網格、搜尋多樣性與動態熵管理

> **文件定位**：整理 SNO 的主要機制、前述討論所提供的公式，以及以 Shannon entropy 延伸的研究假設與可證明性。原始論文尚未在此文件中逐式核對，文獻公式以「依據提供資料整理」標記；熵模型是額外提出的理論框架，**並非原文的定理**。

## 1. 研究背景與核心論點

SNO（Space Net Optimization）旨在求解單目標、邊界約束的連續最佳化問題：

$$
\min_{\mathbf{x}\in\Omega} f(\mathbf{x}),\qquad
\Omega=\prod_{j=1}^{d}[l_j,u_j].
$$

核心設計是：

1. **空間網格（Space Net）**：透過彈性點（elastic points）儲存並更新歷史搜尋所形成的資訊，而非只根據當代族群的最佳解。
2. **探索者（explorers）與礦工（miners）**：分別負責較偏全域的區域搜尋（RS）與較偏局部的點搜尋（PS）。
3. **區域預期值（expected value）**：綜合訪問頻率、改善幅度與區域解品質，引導搜尋不只聚焦單一最佳區域。
4. **空間網格調整（SNA）**：用新搜尋到的解產生候選彈性點，再依品質條件進行替換。
5. **動態族群及優秀參考點取樣**：隨進度調配探索與開發，並從排名前列的彈性點中選擇參考點。

**重要界線**：具有記憶性並不等於保留全部原始樣本；移動的彈性點是對過往經驗的**壓縮表示**。而「好解越多」不必然等於「整個目標函數地貌越準確」。

## 2. 主要公式（根據提供的 SNO 資料整理）

### 2.1 最佳目標值誤差

設 $f^*$ 為已知全域最佳目標值，$f_{\mathrm{best}}^t$ 為第 $t$ 代至今搜尋到的最佳目標值，則對最小化問題：

$$
E_{\mathrm{best}}(t)=f_{\mathrm{best}}^t-f^*\ge 0.
$$

若最佳解採**精英保留**，則 $E_{\mathrm{best}}(t+1)\le E_{\mathrm{best}}(t)$。這是「歷史最佳目標值誤差」的性質，不代表每一代最新候選解都必然改善。

### 2.2 中位數距離多樣性

$$
D(t)=\frac1d\sum_{i=1}^d\left[\frac1n\sum_{j=1}^n\left|x_{i,j}^t-\operatorname{median}(x_i^t)\right|\right].
$$

其中 $d$ 為解的維度、$n$ 為族群大小、$x_{i,j}^t$ 為第 $t$ 代第 $j$ 個個體的第 $i$ 維座標。依前述整理，探索/開發的描述性比例為：

$$
D_g(t)=\frac{D(t)}{D_{\max}}\times100\%,\qquad
D_\psi(t)=\frac{|D(t)-D_{\max}|}{D_{\max}}\times100\%.
$$

這是依多樣性正規化建構的**指標**，並非實際花費在全域/局部搜尋上的運算量；使用時需規定 $D_{\max}>0$，且 $D_{\max}$ 的觀測範圍一致。

### 2.3 區域預期值

依提供資料的記法：

$$
e_i=\mathcal N\!\left(\frac{I_b^i}{I_a^i}\right)
+\mathcal N\!\left(\sum_j\big[f(r_{i,j}^{t-1})-f(r_{i,j}^{t})\big]\right)
+\lambda(\delta)_2^1\left[1-\mathcal N(f(r_{i,b}^{t}))\right].
$$

- $I_a^i$：區域 $i$ 連續被訪問的次數。
- $I_b^i$：區域 $i$ 連續未被訪問的次數。
- $\mathcal N$：正規化運算。
- $r_{i,b}^t$：區域 $i$ 的代表性優良彈性點（按前述記法）。
- $\lambda(\delta)_2^1$：沿用所提供文獻摘要的插值符號；具體定義需要對照論文原式確認。

通常將非負預期值正規化後用於區域抽樣，例如 $P_t(i)=e_i/\sum_k e_k$（前提是所有 $e_i\ge0$ 且總和為正）。**訪問懲罰只能提供分散探索的傾向，不能單靠這個公式保證熵逐代不減。**

### 2.4 空間網格調整（SNA）

受新解影響的彈性點數目：

$$
n_a=\left\lceil n_{a,\max}\delta\right\rceil.
$$

對每一個受影響的彈性點 $\mathbf p_i$，根據新找到的優良解 $\boldsymbol\phi$ 形成兩個候選方向：

$$
\mathbf p_i^a=\boldsymbol\phi+\beta_i(\boldsymbol\phi_{r1}-\boldsymbol\phi_{r2}),
$$

$$
\mathbf p_i^b=\mathbf p_i+\beta_i(\boldsymbol\phi-\mathbf p_i)
+\beta_i(\boldsymbol\phi_{r1}-\boldsymbol\phi_{r2}).
$$

在每一維 $j$ 上，候選點可採類似 binomial crossover 的方式：

$$
q_{i,j}^{a/b}=\begin{cases}
p_{i,j}^{a/b},&\rho_c<\omega_i\ \text{或}\ j=j_{\mathrm{rand}},\\
p_{i,j},&\text{其他情況}.
\end{cases}
$$

以距離選擇函數 $\psi(\mathbf z_1,\mathbf z_2,\mathbf z_3)$ 表示選取與 $\mathbf z_3$ 距離較近的候選點，則根據前述摘要：

$$
\mathbf q_i=\begin{cases}
\boldsymbol\phi,&i=1,\\
\psi(\mathbf q_i^a,\mathbf q_i^b,\boldsymbol\phi),&i\ne1,\ \vartheta<\epsilon,\\
\psi(\mathbf q_i^a,\mathbf q_i^b,\mathbf p_i),&\text{其他情況}.
\end{cases}
$$

最後使用貪婪替換：

$$
\mathbf p_i^{t+1}=\begin{cases}
\mathbf q_i^t,&f(\mathbf q_i^t)<f(\mathbf p_i^t),\\
\mathbf p_i^t,&\text{其他情況}.
\end{cases}
$$

這個規則假定最小化、比較使用同一個固定目標函數、沒有額外強制重置或重新編號等操作。它保證個別保留彈性點的**目標值不惡化**，不保證空間覆蓋更均勻。

### 2.5 族群調整與 Top-$\varsigma$ 參考點

前述提供的族群數量式為：

$$
n=\left\lceil\lambda(\delta^{1-\vartheta})_{n_{\mathrm{init}}}^{n_{\mathrm{end}}}\right\rceil,
$$

並有取樣範圍參數：

$$
\varsigma=\max\left(0.1,\varsigma_{\max}(1-\vartheta)\right).
$$

這些符號的插值細節、$\varsigma$ 如何換算成實際 Top-$k$ 數量，均需按論文正文核對，不能直接將 $\varsigma$ 當整數個數。

## 3. 熵模型：必須先區分兩種完全不同的量

### 3.1 搜尋分布熵（Search Entropy）

把解空間固定劃分為 $K$ 個可比較的區域 $A_1,\ldots,A_K$。令 $p_i(t)$ 為第 $t$ 代新產生的候選解落在 $A_i$ 的機率（可用多次重複實驗估計）：

$$
H_{\mathrm{search}}(t)=-\sum_{i=1}^{K}p_i(t)\log p_i(t),
\quad 0\log0:=0.
$$

其範圍為 $0\le H_{\mathrm{search}}\le\log K$；可正規化成：

$$
h_{\mathrm{search}}(t)=H_{\mathrm{search}}(t)/\log K\quad(K>1).
$$

高熵表示區域抽樣較分散，低熵表示較集中。它不直接衡量解的好壞，而且與原始的中位數距離 $D(t)$ **不是同一個指標**。

**注意**：若拿「從第 0 代到現在」的累積樣本比例算熵，即使新一代變得集中，累積熵也可能仍然很高；因此要先決定研究對象是單代分布、滑動視窗分布或歷史累積分布。

### 3.2 地貌未知性／資訊不確定性（Landscape Uncertainty）

Shannon 熵需要明確的機率分布。若要真正描述「對未知函數地貌的資訊熵」，可引入隨機代理模型 $F$：

$$
\mathcal D_t=\{(\mathbf x_k,f(\mathbf x_k)):k\le N_t\},\qquad
H_{\mathrm{land}}(t)=h(F(\mathcal Q)\mid\mathcal D_t),
$$

其中 $\mathcal Q$ 是固定評估位置集合，$h$ 可為**微分熵**（連續變數）；模型和機率假設必須明確，例如高斯過程（GP）後驗。若以 GP、固定核與固定超參數、無雜訊觀測為例，後驗共變異數隨資料增多在正半定序意義下不增，對固定測試位置集合及適當非退化設定，其 Gaussian 後驗熵不增：

$$
h(F(\mathcal Q)\mid\mathcal D_t)
=\tfrac12\log\big[(2\pi e)^m\det\Sigma_t(\mathcal Q)\big].
$$

但這是**加入代理模型後的延伸定理**，不是 SNO 原本只移動彈性點便能保證的事情。對有限集合或零雜訊，若後驗共變異數變奇異，須改用有雜訊的觀測/預測熵或其他良定義的資訊量。

### 3.3 目標值差距（Optimality Gap）不是熵

前面曾提議：

$$
L(t)=\sum_{i=1}^{n_p}\left[f(\mathbf p_i^t)-f^*\right].
$$

在固定 $n_p$、固定 $f^*$ 並且每點都只接受更優替換的情況下，確實有：

$$
\boxed{L(t+1)\le L(t)}.
$$

**證明**：對每個 $i$，貪婪替換使 $f(\mathbf p_i^{t+1})\le f(\mathbf p_i^t)$。兩側減去相同常數 $f^*$，再逐項求和即可。若有任何點接受嚴格改善，且其他點不惡化，則 $L(t+1)<L(t)$。

但 $L(t)$ 是**彈性點目標值總差距**，不是 Shannon entropy，也不是網格對整個 $f(\mathbf x)$ 的重建誤差。將它命名為「地貌資訊熵」會造成概念混淆；建議稱為 `Elastic-point Optimality Gap`。

## 4. 為什麼最佳值誤差下降，不能證明地貌描述更準確？

考慮 $f(x)=x^2$，定義域 $[-1,1]$，最佳值 $f^*=0$。若彈性點全由 $x=-1$ 移動至 $x=0$，則每點的 $f(p_i)-f^*$ 由 $1$ 降到 $0$；但全部點集中在 $0$，便無法從這些點區分區域邊緣附近的函數形狀，對**整個**區間的地貌取樣覆蓋反而惡化。

若真正要檢驗「地貌越來越準確」，需構建 $\hat f_t(\mathbf x)$，定義例如：

$$
E_{\mathrm{land}}(t)
=\int_{\Omega}\big|\hat f_t(\mathbf x)-f(\mathbf x)\big|^2w(\mathbf x)\,d\mathbf x.
$$

對黑盒測試函數可用固定、獨立於訓練資料的稠密測試集 $\mathcal Q$ 估計：

$$
\widehat E_{\mathrm{land}}(t)
=\frac1{|\mathcal Q|}\sum_{\mathbf z\in\mathcal Q}
\big(\hat f_t(\mathbf z)-f(\mathbf z)\big)^2.
$$

除非對 $\hat f_t$ 的更新與樣本分布施加額外假設，SNO 的貪婪替換**不能保證** $E_{\mathrm{land}}(t+1)\le E_{\mathrm{land}}(t)$。

## 5. 動態熵管理：可以提出的數學設計

研究目標可以分成三個可檢驗命題：

1. **前期探索不坍縮**：控制 $H_{\mathrm{search}}$ 至指定下界，而不是聲稱原版 SNO 保證逐代增加。
2. **歷史資訊增加**：保留新函數評估及其位置，讓代理模型後驗不確定性在明確條件下下降。
3. **最佳值誤差不增加**：持續保存歷史最佳解，得到 $E_{\mathrm{best}}(t+1)\le E_{\mathrm{best}}(t)$。

### 5.1 具熵下界的區域取樣機制（建議改良）

將 SNO 原始預期值轉為分布 $q_i(t)$ 後，設置均勻探索的混合比例 $\varepsilon_t\in[0,1]$：

$$
\pi_i(t)=(1-\varepsilon_t)q_i(t)+\frac{\varepsilon_t}{K}.
$$

由 Shannon 熵的凹性：

$$
\boxed{H(\boldsymbol\pi_t)\ge
(1-\varepsilon_t)H(\mathbf q_t)+\varepsilon_t\log K
\ge\varepsilon_t\log K}.
$$

因此只要 $\varepsilon_t\ge\varepsilon_{\min}>0$，就能**保證策略分布的熵有正下界**。但這**仍不能保證** $H(t+1)\ge H(t)$；要保證每代不減，必須明確使用根據目前/上一代熵調整的控制器，並確認可行。

### 5.2 用熵作為目標的受限最佳化（建議改良）

例如定義一個區域抽樣分布 $\boldsymbol\pi_t$，並在每代解：

$$
\max_{\boldsymbol\pi\in\Delta_K}
\sum_i \pi_i \mu_i(t)+\tau_t H(\boldsymbol\pi),
$$

其中 $\mu_i(t)$ 為估計改善價值、$\tau_t\ge0$ 控制多樣性權重，$\Delta_K$ 是機率單純形。當 $\tau_t>0$，拉格朗日一階條件給出：

$$
\boxed{\pi_i^*(t)=\frac{\exp(\mu_i(t)/\tau_t)}
{\sum_j\exp(\mu_j(t)/\tau_t)}}.
$$

- $\tau_t$ 大：分布趨向平均，熵較高。
- $\tau_t$ 小：更重視當前高價值區域，熵通常降低。

這提供**可推導、可實作**的探索/開發切換，但 $\mu_i$ 的估計品質，以及熵的升降，都不直接保證找到全域最佳值的機率提高。

### 5.3 尋優成功率需要另外的條件

若在有限可測空間中存在非零測度的 $\epsilon$-最優區域 $A_\epsilon=\{\mathbf x:f(\mathbf x)\le f^*+\epsilon\}$，且每次候選搜尋在給定歷史條件下落入此區域的機率至少 $\alpha>0$，則在 $T$ 次嘗試後：

$$
\Pr(\text{至少一次命中 }A_\epsilon)
\ge 1-(1-\alpha)^T.
$$

**證明概念**：每回合在尚未命中的條件下，未命中機率至多 $1-\alpha$；連乘 $T$ 次得全部未命中機率至多 $(1-\alpha)^T$。因此，只要存在持續探索及有界的命中機率下界，成功機率的下界會隨評估次數提高。

此結論**不代表**「只要熵高就保證找到好解」：高熵分布可能把機率分配到大量低價值區域，也不能光靠貪婪替換推出 $\alpha>0$。

## 6. 研究假設與建議的驗證實驗

**H1：** 原始 SNO 相較移除訪問頻率項的版本，在前段搜尋有更高的單代區域 Shannon 熵。

**H2：** 以熵正則化選擇區域的 SNO，比原始 SNO 更能維持指定的搜尋熵下界，同時不會顯著損失最佳解品質。

**H3：** 加入歷史樣本代理模型後，固定測試集的地貌預測誤差會隨評估數增多而呈現**統計下降趨勢**（不主張逐代必定下降）。

**H4：** 在固定 FES 下，與不帶資訊模型的版本相比，帶有資訊引導的版本可提高 $\epsilon$-最優區域的命中比例；需多個隨機種子及函數類型驗證。

每代紀錄：`FES`、`best fitness`、`median-distance diversity`、`per-generation region entropy`、`cumulative visitation entropy`、`elastic-point optimality gap`、`landscape surrogate test MSE`、`number of regions visited`。所有比較固定目標函數評估預算，並呈現多次運行的平均、信賴區間及成功率。

## 7. 可用於報告的主論點

> SNO 透過空間網格整合過往搜尋經驗，區域預期值與雙族群機制則讓探索不致過早集中。若以資訊理論延伸，可以將搜尋區域分布的 Shannon 熵作為多樣性的觀測與控制量，將累積函數評估形成的代理模型後驗不確定性作為地貌認知的衡量量。另一方面，在固定彈性點集合且貪婪替換成立的條件下，可以嚴格證明彈性點的目標值總差距不增加；若保存歷史最佳解，最佳目標值誤差亦不增加。然而，這兩個單調性結果**不能直接證明整體地貌重建誤差單調下降或全域尋優機率提高**。後兩者需要明確的代理模型、抽樣假設與實驗驗證。

## 8. 結論

- **可嚴格證明**：在限定條件下，彈性點目標值不惡化；其總 optimality gap 不增加；精英保留的歷史最佳目標值誤差不增加。
- **可設計保證**：引入均勻混合後，區域選擇分布的 Shannon 熵具有正下界。
- **尚不能由原版 SNO 直接證明**：搜尋熵每代不減、真實地貌擬合誤差逐代遞減、找到全域最佳解的機率必然增加。
- **下一步**：核對 SNO 原文完整定義、實作熵正則化與歷史資訊模型、進行相同 FES 的消融及統計比較。

---

*註：原始段落中的引用數字（如 1、2、3）沒有對應的完整書目來源，故本文件沒有將它們偽裝成可查核引文。若提供 SNO 原始 PDF，可進一步逐項補上正確的章節、式號與圖號。*
