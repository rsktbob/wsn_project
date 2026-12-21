# GWO

`GWO` directly extends `Algorithm` and can be selected with `--algorithm gwo`.
The experiment preset uses 60 wolves, matching the 2023 `JGWO` runs.

The search keeps three independently initialized and evaluated leaders, then
evaluates the wolf population each round. A strictly better wolf promotes to
alpha, beta, or delta; the three leaders guide every wolf's next position.
Each leader/wolf pair draws two scalar random values, shared across all genes,
as in the 2023 update formula. The parameter `a = 2 * (1 - evaluations / budget)`
shrinks with evaluation progress. Positions are clipped to `[0, 1]` before
evaluation, and the three proposed positions are averaged without clipping.

Initial chromosomes use 2027's CCS-assisted sensor initialization. Search
positions stay continuous; evaluation maps each coordinate to its own
`SensorEncoding` gene domain, then uses the shared decoder and fitness service.
All evaluations, including the three initial leaders, count toward `budget`.
`run()` returns a decoded `State` with the standard result and history.

`gwo_pri`（`GWOpri.py`）：同一個 GWO 流程與參數（60 隻狼），初始位置改用均勻隨機 priority 染色體，評估時離散化成 PriorityEncoding v2（每個基因 0–9）。
