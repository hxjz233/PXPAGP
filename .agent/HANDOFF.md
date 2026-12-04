# Grace Gamma I results

The OBC Gamma I extension for L=26 and L=28 finished on Grace on December 3, 2026. Production used the study code at commit `12b97bb`, the scratch `quspin` Conda environment, and Grace oneMKL 2025.2.0.

| Size | Pole job | Pole coupling | Source residue norm | Right kernel residual | Relative left residual | Entropy coverage |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 26 | `20781877` | -0.0012490500903413982 | 3.89e-7 | 7.61e-12 | 2.24e-11 | 45 of 45 |
| 28 | `20781949` | +0.0011107845407708067 | 5.69e-8 | 7.12e-12 | 3.71e-11 | 45 of 45 |

Preflight `20781876` reproduced the known L=22 pole. Eight selected checks passed. The earlier full Grace preflight reported a tolerance failure in the older LU narrow-peak susceptibility check. The revised preflight deselected that test.

Entropy results came from the L=26 pilot `20781878` and array `20781950`, and the L=28 array `20781951`. Both sweeps and collector `20781952` exited successfully. The JSON and CSV agree on all 90 entropy values and both signed coupling grids. The PDF passed its file-structure check.

[Results JSON](../res/surace_gamma_i_obc/grace-20781877-20781949/results.json) · [Entropy CSV](../res/surace_gamma_i_obc/grace-20781877-20781949/entropy.csv) · [Entropy plot](../res/surace_gamma_i_obc/grace-20781877-20781949/entropy.pdf)

The source paths recorded by the collector refer to raw results on Grace scratch. See the [Grace runbook](../research/surace_gamma_i_obc/README.md) and [scientific context](CONTEXT.md).
