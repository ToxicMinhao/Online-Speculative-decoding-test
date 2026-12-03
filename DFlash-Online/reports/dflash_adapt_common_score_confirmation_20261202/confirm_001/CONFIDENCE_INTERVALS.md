# COMMON_SCORE: matched endpoint confidence intervals

Native execution: `d5f30ef8397ce4a05c03a8c9001977a665ccbde5`.

Fresh 1,024-request OpenCode panel, three timing repeats per endpoint. Positive reductions favor COMMON_SCORE. All intervals are paired whole-request percentile 95% intervals from the fixed 10,000 PCG64 seed-20261202 draws; secondary contrasts are unadjusted and conditional on these fixed trained checkpoints.

| Comparator | Call reduction, % [95% CI] | Complete-request time reduction, % [95% CI] | Call wins / regressions / ties |
|---|---:|---:|---:|
| CURRENT | -0.087094 [-0.301368, +0.126157] | -0.089278 [-0.297742, +0.118955] | 384 / 395 / 245 |
| OSD | +2.751153 [+2.431682, +3.067323] | +2.649663 [+2.341827, +2.957047] | 629 / 234 / 161 |
| AREPO | +0.982961 [+0.655323, +1.306992] | +0.917052 [+0.598704, +1.230413] | 508 / 359 / 157 |
| F | +13.576647 [+12.951528, +14.219901] | +13.129073 [+12.512040, +13.756446] | 961 / 46 / 17 |

CURRENT: neither interval excludes zero; no demonstrated incremental improvement and no equivalence claim. OSD and AREPO: both reduction intervals are above zero on this panel. AREPO denotes the official-repository AdaFlash loss under the common framework, not the full AdaFlash serving system.

The primary protocol uses the opposite time sign: COMMON_SCORE latency degradation +0.089278% [−0.118955%, +0.297742%]. The point estimate passes the +0.1% practical retention rule. The upper confidence limit exceeds +0.1%, so the bound itself remains unestablished.

See [CONTRASTS.csv](CONTRASTS.csv) for native-generation/cache/residual timing and acceptance metrics, and [AUDIT.md](AUDIT.md) for independent arithmetic checks. These intervals do not include training-seed or domain uncertainty.
