# SNO（Space Net Optimization）

依據 Tsai, Yang, Tang, Hsu, "Space Net Optimization for Single Objective Bound Constrained Problems," *IEEE TEVC* 30(5), 2026（Algorithm 1、式 2–12）。

## 檔案

- `space_net.py`：`SpaceNetOptimizer`，通用版。只需要 `f(x)` 和範圍 `[lower, upper]`，做最小化，和 WSN 無關。
- `SNO.py`：`SNO(Algorithm)`，WSN 版。在 [0, 1]^(2N) 搜尋，每一維照 PSO 的方式取整成 SensorEncoding 的基因（sensing option／路由 rank），再解碼評估；最小化的是 −fitness。

registry 名稱：`sno`。

```sh
python experiment_algorithms.py --algorithm sno --runs 1
```

```python
from Algorithm.sno import SpaceNetOptimizer
res = SpaceNetOptimizer(rng=0).minimize(f, lower, upper, max_evals=200000)
res.x, res.f, res.history
```

## 每一輪（Algorithm 1）

ExpectedValue（式 2）→ RS 產生全部 explorer（式 3–5）→ 逐一 SNA（式 7–10）→ 逐一 PS（式 6），每個產生完立刻 SNA → PA（式 11–12）→ s = u、x = v。

預設參數是論文 TPE 的結果：n_s 190 → 19、n_x 19 → 38、n_p = 9²、ρmax 0.7、α 0.5、β 0.1、cs 2.0、cx 2.5、n_a,max 5。

## 論文沒寫清楚、這裡的做法

- n_p 必須是平方數。k × k 網格產生 (k−1)² 個 region，每個 region 由相鄰 4 點組成。非平方數時的 h_a 組法論文沒寫清楚，所以不支援
- 錦標賽 T(r)：從 4 個角隨機抽 2 個，取較好的
- top-ρ：ρ = λ(φ)^ρmax_0.1 視為比例，取 ⌈ρ·n_p⌉ 個最好的彈性點
- 式 5／式 6 兩個公式之間的選擇：每個新解抽一次，不是每一維各抽一次
- r1、r2 互不相同，也不等於正在更新的解；族群太小時才放寬
- 超出範圍的維度：在範圍內重新均勻抽（同官方 C++）
- 式 11 的族群目標數：四捨五入成整數
- **α、β 自適應**（`adapt=True`）：論文只說每個 region 有 historical memory。這裡照 SHADE 補上：
  - 每個 region 有一格記憶
  - α ~ N(M_α, 0.1)，夾在 [0, 1]
  - β ~ Cauchy(M_β, 0.1)，≤ 0 就重抽，超過 1 就截成 1
  - 比父代好的設定在每輪結束時更新記憶：α 用改善量加權平均，β 用加權 Lehmer 平均
  - RS 用被選中 region 的記憶，PS 用另外一格共用記憶，SNA 沿用觸發它的那個新解的 α、β
  - `adapt=False` 時固定用 α = 0.5、β = 0.1
