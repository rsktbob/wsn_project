# Quantum Region SE

This is the 2026-11-10 final `QRegionE_Swap2_SASelect_A` experiment, moved from
`tmp/qregion_swap2/swap2.py`. The formal names omit the old `ESA` variant label:

| Registry name | Class | Encoding |
| --- | --- | --- |
| `quantum_region_se` | `QuantumRegionSE` | SensorEncoding v4 |
| `quantum_region_se_pri` | `QuantumRegionSEPri`（`QuantumRegionSEPri.py`，2026-11-30 拆出） | PriorityEncoding v2 |

Each searcher observes every Q-dit region once per round. One observation gives
both complementary segment-swap children, so the round evaluates `2 × n × h`
children. Each region remembers its best child and rotates its amplitudes from
the worst child toward that best code. The SA-SETS expected value multiplies
region best fitness, the searcher's mean investment fitness in that region,
and the region's market share. A Beta CDF and a random two-region tournament
choose the region **after** all investments. A searcher only accepts the best
child from its selected region when its fitness strictly improves.

The final preset uses `n=8`, `h=4`, `w=4`, rotation `0.20π`, and probability
floor `0.01`. `w` is kept to match the recorded preset, although this variant
always observes each region once; each full round costs 64 evaluations. The
encoding classes pin the final decoder versions independently of the project
wide defaults. To reproduce the recorded setup, also select fitness v2
(named v4 before 2026-12-22):

```bash
python experiment_algorithms.py --algorithm quantum_region_se quantum_region_se_pri \
  --mode lifetime --maps data/100100100_QUICK_MAP_TEST --runs 5 --seed 7 \
  --evaluate 10000 --fitness-service v2
```

The recorded experimental results are under
`experiment_results/qregion_swap2/lifetime_r20` and
`experiment_results/qregion_swap2/lifetime_r20_pri`; the formal registry names
produce new result folders. The older temporary implementations are kept as
historical records.
