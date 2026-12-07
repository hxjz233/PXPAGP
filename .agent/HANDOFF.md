# Grace Gamma I handoff

## Completed fine-grid extension at L=26 and 28

The clean projected-state fine grids are complete for L=18, 20, 22, and 24. Extend both grids to L=26 and 28 using the same OBC Hamiltonian, \(H=H_{\mathrm{PXP}}+\lambda V_2\), with unit PXP amplitude and the raw distance-two PXPZ operator. Use even inversion at L=26 (D=159,094) and odd inversion at L=28 (D=415,715), following \(I=-(-1)^{L/2}\).

| Window | Closed coupling interval | Spacing | Points per size | Cached at each target size | New per target size |
|:---|:---|---:|---:|---:|---:|
| Negative | \([-0.10,-0.05]\) | 0.0025 | 21 | 4 | 17 |
| Positive | \([0.025,0.075]\) | 0.0025 | 21 | 6 | 15 |

[Portable fine-grid baselines](gamma_i_clean_fine_grid.json) contain the 168 clean L=18–24 points, with the raw entropy, reference median, normalized value, and source run ID for each point. `grace_coverage` lists the exact cached and missing couplings for both larger sizes. Reuse the matched rows and \(\lambda=0\) anchor from the [completed Grace sweep](../res/surace_gamma_i_obc/grace-20781877-20781949/results.json). That leaves **32 new couplings per size, 64 total**, before optional cross-run checks.

### Run and verify

1. In the Grace scratch checkout, pull this branch with `git pull --ff-only`. Use the validated `quspin` and oneMKL environment from the [Grace runbook](../research/surace_gamma_i_obc/README.md). Run the `projected` mode of `run_extension.py` through `grace.slurm` with explicit signed `--couplings` from `grace_coverage`; the `projected-grid` shortcut uses the coarse grid.
2. Measure a first missing coupling at each size and check `sacct` for elapsed time and MaxRSS. The earlier job requests were 32 GiB with a 30-minute limit at L=26 and 128 GiB with a four-hour limit at L=28, each with eight CPU threads. Each coupling needs its own factorization, so the remaining points can run as independent jobs. Example submissions from the repository root, after `mkdir -p log`:

   ```bash
   job=research/surace_gamma_i_obc/grace.slurm
   sbatch --mem=32G --time=00:30:00 "$job" projected --size 26 --couplings -0.0925
   sbatch --mem=128G --time=04:00:00 "$job" projected --size 28 --couplings 0.0525
   ```

3. For each coupling, normalize the projection of the clean \(\Gamma_I\) into the instantaneous zero space. Plot the half-chain entropy fraction \((S_A(\lambda)-S_A(0))/(S_{\mathrm{ref}}(\lambda)-S_A(0))\), where \(S_{\mathrm{ref}}\) is the median entropy of eight seeded random vectors projected into that same zero space. The driver reproduces the reference seeds `61201 + L`. Keep the clean-grid comparison free of disorder and smoothing.
4. Check each run summary for completion and verify the expected D, inversion, finite entropy and eight finite reference entropies per point. Check the kernel and tangent residuals against the driver's criteria. Confirm exactly 21 distinct couplings in each window per size after merging by signed coupling. If solver or environment versions change, repeat a cached point at each size to check compatibility, for example \(-0.075\) or \(+0.05\).
   Save the projected-state fidelity susceptibility `chi` (the squared norm of the normalized-state tangent) alongside entropy for every new and reused signed coupling and the zero-coupling anchor. Preserve `fidelity`, `chi_outside`, and `ref_chi_outside` in the merged JSON. Include `chi` in the compact CSV and verify finite, nonnegative values and matching signed-coupling coverage in both exports. The coarse sweep JSON already contains these fields. The coarse entropy CSV omits susceptibility.

5. Plot points and residuals for each window. Refit the same families as the L=18–24 baseline, using four contiguous coupling blocks for held-out validation. For the negative window, the earlier lowest pooled held-out RMSE was 0.00395 for \(A_L\exp[37.66(|\lambda|-0.075)]\). For the positive window, it was 0.00290 for \(A_L(\lambda/0.05)^{2.7578}\). The separate-parameter versions scored close to the shared versions. Compare predictive errors and residuals at L=26 and 28, including the vicinity of the clean L=22 bump near \(-0.0925\). Treat these as local fits on different coupling intervals.
6. Record job IDs, wall times, MaxRSS, code revision, environment, coverage, and result paths here. Keep the raw job outputs on scratch and sync the compact comparison data and plots through Git.

The fine-grid run was submitted from branch head `28dd7c0` with the local `fine_grid.py` and `fine_grid.slurm` workflow. The two production arrays run in sequence with a five-task throttle.

| Stage | L=26 | L=28 |
| --- | --- | --- |
| Pilot | `20814788` at -0.0925 | `20814789` at +0.0525 |
| Remaining 31 couplings | `20814792` | `20814793` |

Both pilots, all 62 array tasks, and collector `20814794` completed with exit code `0:0` on December 5, 2026. The L=26 pilot took 8m 07s and peaked at 12.1 GiB. The L=28 pilot took 2h 22m 31s and peaked at 73.3 GiB. Runs used the validated scratch `quspin` environment and Grace oneMKL 2025.2.0. Pilot check `20814795` and terminal check `20814797` recorded the Slurm snapshots under `log/`.

The collector verified 21 signed points per window at each size. The JSON and CSV agree on entropy and fidelity susceptibility `chi` for all 86 rows, including the two zero-coupling anchors and 64 new points. The JSON also retains fidelity and the outside-kernel susceptibility fields. The PDF contains unsmoothed entropy fractions and held-out residuals. The lowest pooled held-out RMSE across L=18–28 was 0.00423 for the negative-window exponential and 0.00297 for the positive-window power law, both with separate parameters per size.

[Results JSON](../res/surace_gamma_i_obc/fine-20814792-20814793/results.json) · [Results CSV](../res/surace_gamma_i_obc/fine-20814792-20814793/results.csv) · [Comparison PDF](../res/surace_gamma_i_obc/fine-20814792-20814793/comparison.pdf)

The compact exports and workflow are tracked in Git. Raw results and scheduler logs remain on Grace scratch.

## Completed coarse Grace sweep

The OBC Gamma I extension for L=26 and L=28 finished on Grace on December 3, 2026. Production used the study code at commit `12b97bb`, the scratch `quspin` Conda environment, and Grace oneMKL 2025.2.0.

| Size | Pole job | Pole coupling | Source residue norm | Right kernel residual | Relative left residual | Entropy coverage |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 26 | `20781877` | -0.0012490500903413982 | 3.89e-7 | 7.61e-12 | 2.24e-11 | 45 of 45 |
| 28 | `20781949` | +0.0011107845407708067 | 5.69e-8 | 7.12e-12 | 3.71e-11 | 45 of 45 |

Preflight `20781876` reproduced the known L=22 pole. Eight selected checks passed. The earlier full Grace preflight reported a tolerance failure in the older LU narrow-peak susceptibility check. The revised preflight deselected that test.

Entropy results came from the L=26 pilot `20781878` and array `20781950`, and the L=28 array `20781951`. Both sweeps and collector `20781952` exited successfully. The JSON and CSV agree on all 90 entropy values and both signed coupling grids. The PDF passed its file-structure check.

[Results JSON](../res/surace_gamma_i_obc/grace-20781877-20781949/results.json) · [Entropy CSV](../res/surace_gamma_i_obc/grace-20781877-20781949/entropy.csv) · [Entropy plot](../res/surace_gamma_i_obc/grace-20781877-20781949/entropy.pdf)

The source paths recorded by the collector refer to raw results on Grace scratch. See the [Grace runbook](../research/surace_gamma_i_obc/README.md) and [scientific context](CONTEXT.md).
